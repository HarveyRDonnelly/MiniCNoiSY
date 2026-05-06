"""Samples noise augmentation parameters for each FG/BG pair and writes the CNoiSY registration manifest."""
from logger import Logger
import argparse
import random
import numpy as np
from tqdm import tqdm
from pathlib import Path
import dask.dataframe as dd
from dask.diagnostics import ProgressBar
import os

import config

CHUNK_SIZE = 10000
WER_THRESHOLD = 0.1
SPEECH_PROPORTION_THRESHOLD = 0.0

SAMPLE_RATES = [8000, 16000]
RESAMPLE_METHODS = ["kaiser_best",
                    "kaiser_fast",
                    "scipy",
                    "polyphase"]


def collect_rir_files(rir_root):
    rir_files = []
    rir_path = Path(rir_root)
    for slr_dir in ['SLR26', 'SLR28']:
        slr_path = rir_path / slr_dir
        if slr_path.exists():
            for root, dirs, files in os.walk(slr_path):
                for file in files:
                    if file.endswith('.wav'):
                        rir_files.append(str(Path(root) / file))
    return rir_files


def get_valid_codec_combination(formats, encoders, rng):
    format_choice = rng.choice(formats)

    if format_choice == 'mp3':
        return format_choice, None
    elif format_choice == 'ogg':
        valid_encoders = [enc for enc in encoders if enc in ['none', 'vorbis', 'opus']]
        encoder_choice = rng.choice(valid_encoders) if valid_encoders else 'vorbis'
        return format_choice, None if encoder_choice == 'none' else encoder_choice
    else:
        return format_choice, None


def bandwidth_limitation(fs: int = 16000):
    fs_opts = [fs_new for fs_new in SAMPLE_RATES if fs_new < fs]
    if fs_opts:
        fs_new = np.random.choice(fs_opts)
    else:
        fs_new = fs
    return fs_new


def packet_loss(speech_length,
                fs,
                packet_duration_ms,
                packet_loss_rate,
                max_continuous_packet_loss):

    speech_duration_ms = speech_length / fs * 1000
    num_packets = int(speech_duration_ms // packet_duration_ms)

    packet_loss_rate = np.random.uniform(*packet_loss_rate)
    packet_loss_duration_ms = packet_loss_rate * speech_duration_ms
    num_packet_loss = int(round(packet_loss_duration_ms / packet_duration_ms, 0))

    if num_packet_loss == 0:
        return []

    packet_loss_lengths = []
    remaining = num_packet_loss

    while remaining > 0:
        num_continuous_packet_loss = min(
            np.random.randint(1, max_continuous_packet_loss + 1),
            remaining
        )
        packet_loss_lengths.append(num_continuous_packet_loss)
        remaining -= num_continuous_packet_loss

    if len(packet_loss_lengths) > num_packets:
        return []

    packet_loss_start_indices = np.random.choice(
        range(num_packets), len(packet_loss_lengths), replace=False
    )
    packet_loss_indices = []
    for idx, length in zip(packet_loss_start_indices, packet_loss_lengths):
        packet_loss_indices += list(range(idx, min(idx + length, num_packets)))

    return list(set(packet_loss_indices))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=str, default="harvey")
    parser.add_argument('--sample_rate', type=int, default=config.SAMPLE_RATE)
    parser.add_argument('--file', type=str, default=config.CNOISY_REGISTRATION_PATH)
    parser.add_argument('--min_gwn_variance', type=float, default=0)
    parser.add_argument('--max_gwn_variance', type=float, default=0.5)
    parser.add_argument('--min_lambda', type=float, default=0.2)
    parser.add_argument('--max_lambda', type=float, default=1)
    parser.add_argument('--branch_factor', type=int, default=1)
    parser.add_argument('--shard_idx', type=int, default=0)
    parser.add_argument('--bg_file', type=str, default=config.BG_REGISTRATION_PATH)
    parser.add_argument('--fg_file', type=str, default=config.FG_ASR_PATH)
    parser.add_argument('--vd', action='store_true', default=False)
    parser.add_argument('--snr_low_bound', type=float, default=-5.0)
    parser.add_argument('--snr_high_bound', type=float, default=40.0)
    parser.add_argument('--clip_min_quantile_range', type=float, nargs=2, default=[0.0, 0.1])
    parser.add_argument('--clip_max_quantile_range', type=float, nargs=2, default=[0.8, 0.95])
    parser.add_argument('--codec_formats', type=str, nargs='+', default=['mp3', 'ogg'])
    parser.add_argument('--codec_encoders', type=str, nargs='+', default=['none', 'vorbis', 'opus'])
    parser.add_argument('--codec_qscale_range', type=int, nargs=2, default=[1, 9])
    parser.add_argument('--packet_loss_rate_range', type=float, nargs=2, default=[0.001, 0.1])
    parser.add_argument('--max_continuous_packet_loss', type=int, default=5)
    parser.add_argument('--packet_duration_ms', type=int, default=20)
    parser.add_argument('--speech_length_samples', type=int, default=16000*10)
    parser.add_argument('--asr_model_id', type=str, default=config.ASR_MODEL_ID)
    parser.add_argument('--rir_root', type=str, default=config.RIR_ROOT_PATH,
                        help='Root directory containing DNS5 RIR wav files (SLR26 and SLR28 subdirs)')

    opt = parser.parse_args()

    log = Logger(script_name="CNoiSY Audio Registration")
    log.welcome()

    random.seed(opt.seed)
    np.random.seed(hash(opt.seed) % (2**32))

    rir_files = collect_rir_files(opt.rir_root)
    if not rir_files:
        raise ValueError(f"No RIR files found in {opt.rir_root}")

    cnoisy_data = {
        "cnoisy_id": [],
        "gwn_var": [],
        "lambda": [],
        "fg_id": [],
        "bg_id": [],
        "fs": [],
        "seed": [],
        "snr_db": [],
        "fs_new": [],
        "clip_min_quantile": [],
        "clip_max_quantile": [],
        "codec_format": [],
        "codec_encoder": [],
        "codec_qscale": [],
        "packet_loss_indices": [],
        "rir_sample": []
    }

    start_idx = 1

    fg_df = dd.read_parquet(opt.fg_file).compute()
    bg_df = dd.read_parquet(opt.bg_file).compute()

    log.debug(f"PREV SIZE: {len(fg_df)}")

    fg_df = fg_df[(fg_df[f'asr_yodas_fg_wer_{opt.asr_model_id}']\
        .clip(0,1) <= WER_THRESHOLD) & (fg_df[f'asr_fg_language_{opt.asr_model_id}'] == 'en')]\
        .dropna(subset=[f'asr_yodas_fg_wer_{opt.asr_model_id}'])
    bg_df = bg_df[bg_df['bg_speech_proportion'] <= SPEECH_PROPORTION_THRESHOLD]

    log.debug(f"AFTER FILTER SIZE: {len(fg_df)}")

    num_examples = opt.branch_factor * len(fg_df)
    curr_fg_idx = 1
    bg_idxs = bg_df['bg_id'].unique()

    tqdm._instances.clear()

    with tqdm(total=num_examples, initial=start_idx, desc="Registering CNoiSY Audio", position=0, leave=True) as pbar:
        for curr_cnoisy_idx in range(start_idx, num_examples):
            pbar.update(1)

            curr_bg_idx = random.choice(bg_idxs)
            lmbda = (opt.min_lambda - opt.max_lambda) * np.square(random.uniform(0, 1) - 1) + opt.max_lambda
            gwn_var = random.uniform(opt.min_gwn_variance, opt.max_gwn_variance)

            sample_seed = np.random.randint(0, 2**31)
            temp_rng = np.random.RandomState(sample_seed)

            snr_db = temp_rng.uniform(opt.snr_low_bound, opt.snr_high_bound)
            fs_new = bandwidth_limitation(opt.sample_rate)

            clip_min_quantile = temp_rng.uniform(*opt.clip_min_quantile_range)
            clip_max_quantile = temp_rng.uniform(*opt.clip_max_quantile_range)

            codec_format, codec_encoder = get_valid_codec_combination(
                opt.codec_formats, opt.codec_encoders, temp_rng
            )
            codec_qscale = temp_rng.randint(*opt.codec_qscale_range)

            packet_loss_indices = packet_loss(
                opt.speech_length_samples,
                opt.sample_rate,
                opt.packet_duration_ms,
                opt.packet_loss_rate_range,
                opt.max_continuous_packet_loss
            )

            selected_rir = temp_rng.choice(rir_files)

            cnoisy_data['cnoisy_id'].append(curr_cnoisy_idx)
            cnoisy_data['gwn_var'].append(gwn_var)
            cnoisy_data['lambda'].append(lmbda)
            cnoisy_data['fg_id'].append(curr_fg_idx)
            cnoisy_data['bg_id'].append(curr_bg_idx)
            cnoisy_data['fs'].append(opt.sample_rate)
            cnoisy_data['seed'].append(sample_seed)
            cnoisy_data['snr_db'].append(snr_db)
            cnoisy_data['fs_new'].append(fs_new)
            cnoisy_data['clip_min_quantile'].append(clip_min_quantile)
            cnoisy_data['clip_max_quantile'].append(clip_max_quantile)
            cnoisy_data['codec_format'].append(codec_format)
            cnoisy_data['codec_encoder'].append(codec_encoder)
            cnoisy_data['codec_qscale'].append(codec_qscale)
            cnoisy_data['packet_loss_indices'].append(packet_loss_indices)
            cnoisy_data['rir_sample'].append(selected_rir)

            if curr_cnoisy_idx % opt.branch_factor == 0:
                curr_fg_idx += 1

    npartitions = len(cnoisy_data['cnoisy_id']) // CHUNK_SIZE + int(len(cnoisy_data['cnoisy_id']) % CHUNK_SIZE > 0)
    cnoisy_df = dd.DataFrame.from_dict(cnoisy_data, npartitions=npartitions)

    merged_df = dd.merge(cnoisy_df, fg_df, on='fg_id', how='inner')
    merged_df = dd.merge(merged_df, bg_df, on='bg_id', how='inner')

    with ProgressBar():
        merged_df.to_parquet(opt.file, write_index=False, overwrite=True)

    log.complete()
