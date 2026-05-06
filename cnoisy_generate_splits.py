"""Partitions the final labelled CNoiSY dataset into train, validation, and test splits."""
from logger import Logger
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import argparse
import random
from pathlib import Path
import dask.dataframe as dd
from dask.diagnostics import ProgressBar
import matplotlib.pyplot as plt
import os

import config

SMALL_CHUNK_SIZE = 250
BIG_CHUNK_SIZE = 1000


def generate_splits(cnoisy_df, output_dir, log):

    num_partitions = cnoisy_df.npartitions
    log.debug(f'Total partitions: {num_partitions}')

    val_partition_idx = 0
    test_partition_idx = 1

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    train_parts = []
    val_part = None
    test_part = None

    for i in range(num_partitions):
        partition = cnoisy_df.get_partition(i)

        if i == val_partition_idx:
            val_part = partition
            log.debug(f'Validation partition {i}')
        elif i == test_partition_idx:
            test_part = partition
            log.debug(f'Test partition {i}')
        else:
            train_parts.append(partition)
            log.debug(f'Train partition {i}')

    if len(train_parts) > 0:
        train_df = dd.concat(train_parts).repartition(npartitions=num_partitions)
    else:
        raise Exception('No training partitions found')

    train_path = os.path.join(output_dir, "train.parquet")
    val_path = os.path.join(output_dir, "validation.parquet")
    test_path = os.path.join(output_dir, "test.parquet")

    with ProgressBar():
        train_df.to_parquet(train_path, write_index=False, overwrite=True)
        val_part.to_parquet(val_path, write_index=False, overwrite=True)
        test_part.to_parquet(test_path, write_index=False, overwrite=True)

    log.debug(f'Saved splits to {output_dir}')

    return train_df, val_part, test_part


def analyze_splits(train_df, val_df, test_df, model_id, output_dir, log):

    wer_column = f'asr_cnoisy_fg_wer_{model_id}'
    yoda_wer_column = f'asr_yodas_fg_wer_{model_id}'
    length_column = 'cnoisy_length'

    train_wer = train_df[wer_column].clip(0, 1).compute()
    val_wer = val_df[wer_column].clip(0, 1).compute()
    test_wer = test_df[wer_column].clip(0, 1).compute()

    train_yoda_wer = train_df[yoda_wer_column].clip(0, 1).compute()
    val_yoda_wer = val_df[yoda_wer_column].clip(0, 1).compute()
    test_yoda_wer = test_df[yoda_wer_column].clip(0, 1).compute()

    train_dur = train_df[length_column].compute()
    val_dur = val_df[length_column].compute()
    test_dur = test_df[length_column].compute()

    train_count = len(train_df)
    val_count = len(val_df)
    test_count = len(test_df)

    fig, axs = plt.subplots(3, 1, figsize=(10, 12))

    axs[0].hist(train_wer, bins=50, range=(0, 1), alpha=0.7, color='blue')
    axs[0].set_title('Train WER Distribution')
    axs[0].set_xlabel('WER')
    axs[0].set_ylabel('Frequency')

    axs[1].hist(val_wer, bins=50, range=(0, 1), alpha=0.7, color='green')
    axs[1].set_title('Validation WER Distribution')
    axs[1].set_xlabel('WER')
    axs[1].set_ylabel('Frequency')

    axs[2].hist(test_wer, bins=50, range=(0, 1), alpha=0.7, color='red')
    axs[2].set_title('Test WER Distribution')
    axs[2].set_xlabel('WER')
    axs[2].set_ylabel('Frequency')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'wer_histograms.png'))
    plt.close()

    train_stats = {
        'mean_wer': train_wer.mean(),
        'std_wer': train_wer.std(),
        'mean_yoda_wer': train_yoda_wer.mean(),
        'std_yoda_wer': train_yoda_wer.std(),
        'mean_duration': train_dur.mean(),
        'std_duration': train_dur.std(),
        'total_duration_hours': train_dur.sum() / 3600.0,
        'total_utterances': train_count
    }

    val_stats = {
        'mean_wer': val_wer.mean(),
        'std_wer': val_wer.std(),
        'mean_yoda_wer': val_yoda_wer.mean(),
        'std_yoda_wer': val_yoda_wer.std(),
        'mean_duration': val_dur.mean(),
        'std_duration': val_dur.std(),
        'total_duration_hours': val_dur.sum() / 3600.0,
        'total_utterances': val_count
    }

    test_stats = {
        'mean_wer': test_wer.mean(),
        'std_wer': test_wer.std(),
        'mean_yoda_wer': test_yoda_wer.mean(),
        'std_yoda_wer': test_yoda_wer.std(),
        'mean_duration': test_dur.mean(),
        'std_duration': test_dur.std(),
        'total_duration_hours': test_dur.sum() / 3600.0,
        'total_utterances': test_count
    }

    log.debug(f'Train - WER: {train_stats["mean_wer"]:.4f}±{train_stats["std_wer"]:.4f}, yodas WER: {train_stats["mean_yoda_wer"]:.4f}±{train_stats["std_yoda_wer"]:.4f}, Duration: {train_stats["mean_duration"]:.4f}±{train_stats["std_duration"]:.4f}, Total hours: {train_stats["total_duration_hours"]:.2f}, Utterances: {train_stats["total_utterances"]}')
    log.debug(f'Val - WER: {val_stats["mean_wer"]:.4f}±{val_stats["std_wer"]:.4f}, yodas WER: {val_stats["mean_yoda_wer"]:.4f}±{val_stats["std_yoda_wer"]:.4f}, Duration: {val_stats["mean_duration"]:.4f}±{val_stats["std_duration"]:.4f}, Total hours: {val_stats["total_duration_hours"]:.2f}, Utterances: {val_stats["total_utterances"]}')
    log.debug(f'Test - WER: {test_stats["mean_wer"]:.4f}±{test_stats["std_wer"]:.4f}, yodas WER: {test_stats["mean_yoda_wer"]:.4f}±{test_stats["std_yoda_wer"]:.4f}, Duration: {test_stats["mean_duration"]:.4f}±{test_stats["std_duration"]:.4f}, Total hours: {test_stats["total_duration_hours"]:.2f}, Utterances: {test_stats["total_utterances"]}')

    return train_stats, val_stats, test_stats


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=str, default="harvey")
    parser.add_argument('--asr_file', type=str, default=config.CNOISY_ASR_PATH,
                        help='Where to load cnoisy asr df')
    parser.add_argument('--output_dir', type=str, default=config.SPLITS_PATH,
                        help='Where to save split datasets')
    parser.add_argument('--asr_model_id', type=str, default=config.ASR_MODEL_ID)

    opt = parser.parse_args()

    log = Logger(script_name="CNoiSY Split Generation")
    log.welcome()

    random.seed(opt.seed)

    if not Path(opt.asr_file).exists():
        raise Exception(f'CNoiSY ASR DataFrame ({opt.asr_file}) not found.')

    log.debug(f'Loading dataset from {opt.asr_file}')
    cnoisy_df = dd.read_parquet(opt.asr_file)

    log.debug('Generating train/validation/test splits')
    train_df, val_df, test_df = generate_splits(cnoisy_df, opt.output_dir, log)

    log.debug('Analyzing WER distributions and statistics')
    train_stats, val_stats, test_stats = analyze_splits(
        train_df, val_df, test_df, opt.asr_model_id, opt.output_dir, log
    )

    print(f'Train: {train_stats["total_utterances"]} utterances, {train_stats["total_duration_hours"]:.2f} hours')
    print(f'Validation: {val_stats["total_utterances"]} utterances, {val_stats["total_duration_hours"]:.2f} hours')
    print(f'Test: {test_stats["total_utterances"]} utterances, {test_stats["total_duration_hours"]:.2f} hours')
    print(f'Train WER: {train_stats["mean_wer"]:.4f} ± {train_stats["std_wer"]:.4f}')
    print(f'Val WER: {val_stats["mean_wer"]:.4f} ± {val_stats["std_wer"]:.4f}')
    print(f'Test WER: {test_stats["mean_wer"]:.4f} ± {test_stats["std_wer"]:.4f}')
    print(f'Train yodas WER: {train_stats["mean_yoda_wer"]:.4f} ± {train_stats["std_yoda_wer"]:.4f}')
    print(f'Val yodas WER: {val_stats["mean_yoda_wer"]:.4f} ± {val_stats["std_yoda_wer"]:.4f}')
    print(f'Test yodas WER: {test_stats["mean_yoda_wer"]:.4f} ± {test_stats["std_yoda_wer"]:.4f}')
    print(f'Train Duration: {train_stats["mean_duration"]:.4f} ± {train_stats["std_duration"]:.4f}')
    print(f'Val Duration: {val_stats["mean_duration"]:.4f} ± {val_stats["std_duration"]:.4f}')
    print(f'Test Duration: {test_stats["mean_duration"]:.4f} ± {test_stats["std_duration"]:.4f}')

    log.complete()
