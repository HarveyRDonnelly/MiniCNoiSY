"""Generates noisy speech audio, runs ASR, and computes Levenshtein edit paths against clean transcripts."""
from logger import Logger
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import pandas as pd
import argparse
import random
import numpy as np
from jiwer import wer, wil
from scipy.io import wavfile
import whisper
from transformers import WhisperTokenizer
from tqdm import tqdm
import os, shutil
from utils.audio_retrieval import generate_cnoisy_audio
from utils.lev_handler import logistic_lev_path, multiclass_lev_path
from pathlib import Path
import dask.dataframe as dd
from nemo_text_processing.text_normalization import Normalizer as NeMoNormalizer
from utils.text_normalisation import CustomNormaliser
import torch
from dask.diagnostics import ProgressBar

import config

CHUNK_SIZE = 1000


def process_partition(cnoisy_df,
                      batch_size,
                      model,
                      normalizer,
                      pbar,
                      to_do_mask,
                      model_id,
                      log,
                      storage_path,
                      sample_rate,
                      archive_size,
                      tokenizer):

    start_idx = cnoisy_df[f'asr_cnoisy_fg_wer_{model_id}'].last_valid_index()

    if start_idx is None:
        start_idx = 0
    else:
        pbar.update(start_idx + 1)
        start_idx += 1

    for i in range(start_idx, len(cnoisy_df), batch_size):
        batch = cnoisy_df.iloc[i:i+batch_size]
        cnoisy_audios = []
        cnoisy_paths = []
        cnoisy_fs = []

        for idx, row in batch.iterrows():
            cnoisy_audio = generate_cnoisy_audio(row)
            cnoisy_audios.append(cnoisy_audio)
            cnoisy_fs.append(row['fs'])

            cnoisy_id = row['cnoisy_id']
            archive_idx = (cnoisy_id // archive_size) + 1
            cnoisy_filename = f'cnoisy_{str(cnoisy_id).zfill(8)}.wav'
            cnoisy_dir = storage_path + f'{str(archive_idx).zfill(3)}/'
            Path(cnoisy_dir).mkdir(parents=True, exist_ok=True)
            cnoisy_path = cnoisy_dir + cnoisy_filename

            if cnoisy_audio.dtype != np.int16:
                if cnoisy_audio.dtype == np.float32 or cnoisy_audio.dtype == np.float64:
                    cnoisy_audio_int16 = (cnoisy_audio * 32767).astype(np.int16)
                else:
                    cnoisy_audio_int16 = cnoisy_audio.astype(np.int16)
            else:
                cnoisy_audio_int16 = cnoisy_audio

            wavfile.write(cnoisy_path, sample_rate, cnoisy_audio_int16)
            cnoisy_paths.append(cnoisy_path)

        cnoisy_texts = []
        cnoisy_languages = []
        cnoisy_fg_logistic_levs = []
        cnoisy_fg_multiclass_levs = []
        cnoisy_fg_wers = []
        cnoisy_fg_wils = []
        cnoisy_lengths = []
        cnoisy_segments = []

        model_device = model.device
        model_dtype = next(model.parameters()).dtype

        audio_tensors = []
        fg_texts = []
        fs_list = []

        for cnoisy_audio, fg_text, fs in zip(
            cnoisy_audios, batch[f'asr_fg_text_{model_id}'], cnoisy_fs):
            audio_tensors.append(torch.tensor(cnoisy_audio, dtype=model_dtype))
            fg_texts.append(fg_text)
            fs_list.append(fs)

        padded_audios = [whisper.pad_or_trim(audio) for audio in audio_tensors]
        batch_audio = torch.stack(padded_audios)

        mel = whisper.log_mel_spectrogram(batch_audio, n_mels=128).to(model_device)

        options = whisper.DecodingOptions()
        results = whisper.decode(model, mel, options)

        for i, (result, fg_text, fs, cnoisy_audio) in enumerate(zip(results, fg_texts, fs_list, cnoisy_audios)):
            cnoisy_text = normalizer(result.text)
            cnoisy_texts.append(cnoisy_text)

            cnoisy_segments.append(str([]))

            cnoisy_language = result.language
            cnoisy_languages.append(cnoisy_language)

            cnoisy_length = len(cnoisy_audio) / fs
            cnoisy_lengths.append(cnoisy_length)

            cnoisy_fg_wer = wer(fg_text, cnoisy_text)
            cnoisy_fg_wil = wil(fg_text, cnoisy_text)
            cnoisy_fg_wers.append(cnoisy_fg_wer)
            cnoisy_fg_wils.append(cnoisy_fg_wil)

            cnoisy_fg_logistic_lev = str(logistic_lev_path(fg_text.split(' '), cnoisy_text.split(' ')))
            cnoisy_fg_multiclass_lev = str(multiclass_lev_path(fg_text.split(' '), cnoisy_text.split(' ')))
            cnoisy_fg_logistic_levs.append(cnoisy_fg_logistic_lev)
            cnoisy_fg_multiclass_levs.append(cnoisy_fg_multiclass_lev)

        cnoisy_df.loc[batch.index, f'asr_cnoisy_text_{model_id}'] = cnoisy_texts
        cnoisy_df.loc[batch.index, f'asr_cnoisy_language_{model_id}'] = cnoisy_languages
        cnoisy_df.loc[batch.index, f'asr_cnoisy_segments_{model_id}'] = cnoisy_segments
        cnoisy_df.loc[batch.index, f'asr_cnoisy_fg_wer_{model_id}'] = cnoisy_fg_wers
        cnoisy_df.loc[batch.index, f'asr_cnoisy_fg_wil_{model_id}'] = cnoisy_fg_wils
        cnoisy_df.loc[batch.index, f'asr_cnoisy_fg_logistic_lev_{model_id}'] = cnoisy_fg_logistic_levs
        cnoisy_df.loc[batch.index, f'asr_cnoisy_fg_multiclass_lev_{model_id}'] = cnoisy_fg_multiclass_levs
        cnoisy_df.loc[batch.index, f'cnoisy_wav_path'] = cnoisy_paths
        cnoisy_df.loc[batch.index, f'cnoisy_length'] = cnoisy_lengths

        pbar.update(len(batch))

    return cnoisy_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=str, default="harvey")
    parser.add_argument('--sample_rate', type=int, default=config.SAMPLE_RATE)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--file', type=str, default=config.CNOISY_REGISTRATION_PATH,
                        help='Where to load cnoisy registration df')
    parser.add_argument('--asr_file', type=str, default=config.CNOISY_ASR_PATH,
                        help='Where to save cnoisy ASR df')
    parser.add_argument('--storage_path', type=str, default=config.CNOISY_STORAGE_PATH,
                        help='Where to save cnoisy audio clips')
    parser.add_argument('--archive_size', type=int, default=1000)
    parser.add_argument('--min_gwn_variance', type=float, default=0)
    parser.add_argument('--max_gwn_variance', type=float, default=0.5)
    parser.add_argument('--min_lambda', type=float, default=0.2)
    parser.add_argument('--max_lambda', type=float, default=1)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--save_interval', type=int, default=1)
    parser.add_argument('--overwrite', action='store_true', default=False)
    parser.add_argument('--vd', action='store_true', default=False)
    parser.add_argument('--asr_model_id', type=str, default=config.ASR_MODEL_ID)

    opt = parser.parse_args()

    log = Logger(script_name="CNoiSY ASR Processing")
    log.welcome()

    random.seed(opt.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if torch.cuda.is_available() else "float32"

    model_id = opt.asr_model_id
    model_name = "large-v3"
    model = whisper.load_model(model_name)

    asr_keys = [
        f'asr_cnoisy_text_{model_id}',
        f'asr_cnoisy_language_{model_id}',
        f'asr_cnoisy_fg_logistic_lev_{model_id}',
        f'asr_cnoisy_fg_wer_{model_id}',
        f'asr_cnoisy_fg_wil_{model_id}',
        f'asr_cnoisy_fg_multiclass_lev_{model_id}',
        f'cnoisy_wav_path',
        f'cnoisy_length',
        f'asr_cnoisy_segments_{model_id}',
    ]

    if Path(opt.asr_file).exists():
        cnoisy_df = dd.read_parquet(opt.asr_file)
    elif Path(opt.file).exists() and Path(opt.file).exists():
        cnoisy_df = dd.read_parquet(opt.file)
        cnoisy_df[asr_keys[0]] = ""
        cnoisy_df[asr_keys[1]] = ""
        cnoisy_df[asr_keys[-3]] = ""
        cnoisy_df[asr_keys[-4]] = ""
        cnoisy_df[asr_keys[-1]] = ""
        cnoisy_df[asr_keys[2]] = ""
        for asr_key in [asr_keys[3], asr_keys[4], asr_keys[-2]]:
            cnoisy_df[asr_key] = np.nan
    else:
        raise Exception(f'CNoiSY DataFrame ({opt.asr_file} nor {opt.file}) not found.')

    npartitions = len(cnoisy_df['cnoisy_id']) // CHUNK_SIZE
    temp_npartitions = npartitions * 10
    cnoisy_df = cnoisy_df.repartition(npartitions=temp_npartitions)
    to_do_mask = cnoisy_df[asr_keys[3]].isna()
    start_idx = 1

    nemo_norm = NeMoNormalizer(lang="en", input_case="lower_cased",
                    deterministic=True, cache_dir=".tn_cache")
    normalizer = CustomNormaliser(nemo_norm)
    tokenizer = WhisperTokenizer.from_pretrained(model_id)

    num_examples = len(cnoisy_df)
    temp_path = opt.asr_file + "_temp"

    tqdm._instances.clear()
    processed_partitions = []

    with tqdm(total=num_examples, initial=start_idx,
              desc=f'CNoiSY ASR Processing ({model_id})',
              position=0,
              leave=True) as pbar:

        for idx in range(cnoisy_df.npartitions):

            cnoisy_partition = cnoisy_df.get_partition(idx).compute()
            to_do_partition = to_do_mask.get_partition(idx).compute()

            processed_partition = process_partition(
                cnoisy_partition,
                opt.batch_size,
                model,
                normalizer,
                pbar,
                to_do_partition,
                model_id,
                log,
                opt.storage_path,
                opt.sample_rate,
                opt.archive_size,
                tokenizer
            )

            log.debug(f'Processed Partition:\n{processed_partition.head()}')

            processed_partitions.append(processed_partition)

            if (idx + 1) % opt.save_interval == 0:
                print(f'\nSaving at partition #{idx + 1}:')
                combined_df = dd.from_pandas(
                    pd.concat(processed_partitions, axis=0).sort_index(),
                    npartitions=len(processed_partitions)
                )
                with ProgressBar():
                    combined_df.to_parquet(temp_path, write_index=False, overwrite=True)
                    if os.path.exists(opt.asr_file):
                        shutil.rmtree(opt.asr_file)
                    os.rename(temp_path, opt.asr_file)

    print(f'\nSaving final DataFrame:')
    final_df = dd.from_pandas(pd.concat(processed_partitions), npartitions=npartitions)
    with ProgressBar():
        final_df.to_parquet(temp_path, write_index=False, overwrite=True)
        if os.path.exists(opt.asr_file):
            shutil.rmtree(opt.asr_file)
        os.rename(temp_path, opt.asr_file)

    log.complete()
