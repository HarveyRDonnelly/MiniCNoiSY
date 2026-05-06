"""Registers foreground (clean speech) segments from YODAS2 into the MiniCNoiSY pipeline."""
from logger import Logger
from datasets import load_dataset
import pandas as pd
import argparse
import random
import numpy as np
from scipy.io import wavfile
import bisect
import os
from scipy.signal import resample
from tqdm import tqdm
from pathlib import Path
import dask.dataframe as dd
from dask.diagnostics import ProgressBar
from nemo_text_processing.text_normalization import Normalizer as NeMoNormalizer
from utils.text_normalisation import CustomNormaliser
from huggingface_hub import login
import shutil
import json
import tempfile

import config

CHUNK_SIZE = 10000

def safe_save_parquet(df, path):
    path = str(path)
    tmp_dir = path + ".tmp"
    tmp_manifest = path + ".manifest.tmp"
    final_manifest = path + ".manifest.json"
    if Path(tmp_dir).exists():
        shutil.rmtree(tmp_dir)
    df.to_parquet(tmp_dir, write_index=False, overwrite=True) 

    with open(tmp_manifest, "w") as f:
        json.dump({"parquet_tmp_dir": tmp_dir}, f)
    os.replace(tmp_manifest, final_manifest) 

    if Path(path).exists():
        shutil.rmtree(path)
    shutil.move(tmp_dir, path)

    if Path(final_manifest).exists():
        Path(final_manifest).unlink()

def recover_incomplete_save(path):
    path = str(path)
    final_manifest = path + ".manifest.json"
    tmp_dir = path + ".tmp"

    if Path(final_manifest).exists() and Path(tmp_dir).exists():
        if Path(path).exists():
            shutil.rmtree(path)
        shutil.move(tmp_dir, path)
        Path(final_manifest).unlink(missing_ok=True)

    elif Path(tmp_dir).exists() and not Path(final_manifest).exists():
        shutil.rmtree(tmp_dir)

def process_and_iterate(dataset, max_duration=30):
    max_samples = max_duration * 16000
    for entry in dataset:
        audio = entry["audio"]
        if len(audio) <= max_samples:
            yield entry
        else:
            entry["audio"] = audio[:max_samples]
            yield entry

def find_non_overlapping_segments(utterances, start_offset, target_length, sample_ceiling, max_audio_duration):
    segments = []
    used_intervals = []
    for _ in range(sample_ceiling):
        best_segment = None
        best_score = -1
        for start_utt_idx in range(len(utterances['start'])):
            if utterances['start'][start_utt_idx] < start_offset:
                continue
            potential_start = utterances['start'][start_utt_idx]
            potential_end = potential_start + target_length
            if potential_end > max_audio_duration:
                continue
            end_utt_idx = bisect.bisect_left(utterances['end'], potential_end)
            if end_utt_idx >= len(utterances['end']):
                end_utt_idx = len(utterances['end']) - 1
            actual_end = utterances['end'][end_utt_idx]
            overlaps = False
            for used_start, used_end in used_intervals:
                if not (potential_end <= used_start or potential_start >= used_end):
                    overlaps = True
                    break
            if not overlaps:
                duration = actual_end - potential_start
                if duration >= target_length * 0.8:
                    score = duration + len(utterances['text'][start_utt_idx:end_utt_idx + 1])
                    if score > best_score:
                        best_score = score
                        best_segment = (start_utt_idx, end_utt_idx, potential_start, actual_end)
        if best_segment is None:
            break
        start_utt_idx, end_utt_idx, seg_start, seg_end = best_segment
        segments.append((start_utt_idx, end_utt_idx, seg_start, seg_end))
        used_intervals.append((seg_start, seg_end))
    return segments

def load_checkpoint(sidecar_path):
    if Path(sidecar_path).exists():
        with open(sidecar_path, "r") as f:
            return json.load(f)
    return None

def save_checkpoint(sidecar_path, state):
    tmp = sidecar_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, sidecar_path)

if __name__ == '__main__':
    login(token=config.HF_ACCESS_TOKEN)

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=str, default="harvey")
    parser.add_argument('--sample_rate', type=int, default=config.SAMPLE_RATE)
    parser.add_argument('--file', type=str, default=config.FG_REGISTRATION_PATH)
    parser.add_argument('--path', type=str, default=config.FG_STORAGE_PATH)
    parser.add_argument('--stream_dataset', action='store_true', default=False)
    parser.add_argument('--target_length', type=int, default=10)
    parser.add_argument('--save_interval', type=int, default=100)
    parser.add_argument('--start_offset', type=int, default=15)
    parser.add_argument('--overwrite', action='store_true', default=False)
    parser.add_argument('--shard_idx', type=int, default=0)
    parser.add_argument('--cache_dir', type=str, default=config.CACHE_DIR)
    parser.add_argument('--archive_size', type=int, default=1000)
    parser.add_argument('--num_examples', type=int, default=310999)
    parser.add_argument('--sample_ceiling', type=int, default=50)
    opt = parser.parse_args()

    log = Logger(script_name="FG Audio Registration")
    log.welcome()

    recover_incomplete_save(opt.file)

    ckpt_path = str(opt.file) + ".checkpoint.json"
    random.seed(opt.seed)
    checkpoint = None if opt.overwrite else load_checkpoint(ckpt_path)

    if checkpoint and not opt.overwrite:
        fg_data = checkpoint["fg_data"]
        start_idx = checkpoint["start_idx"]
        archive_idx = checkpoint["archive_idx"]
    elif Path(opt.file).exists() and not opt.overwrite:
        fg_df = dd.read_parquet(opt.file).compute()
        fg_data = fg_df.to_dict(orient='list')
        start_idx = (fg_data['fg_id'][-1] + 1) if len(fg_data['fg_id']) > 0 else 1
        archive_idx = (start_idx // opt.archive_size) + 1
    else:
        fg_data = {
            "fg_id": [],
            "fg_wav_path": [],
            "yodas_id": [],
            "yodas_text": [],
            "shard": [],
            "fg_length": [],
            "fg_clipped_proportion": []
        }
        archive_idx = 1
        start_idx = 1

    max_length = np.round(29.9 * opt.sample_rate).astype(int).item()
    max_audio_duration = 60.0 * 15

    nemo_norm = NeMoNormalizer(lang="en", input_case="lower_cased",
                               deterministic=True, cache_dir=".tn_cache")
    normalizer = CustomNormaliser(nemo_norm)

    shards = ['en000', 'en001', 'en002', 'en003', 'en004', 'en005']
    shard_idx = opt.shard_idx

    ds = load_dataset(path='espnet/yodas2', name=shards[shard_idx],
                      cache_dir=opt.cache_dir,
                      streaming=opt.stream_dataset,
                      trust_remote_code=True,
                      num_proc=4)

    itrt = process_and_iterate(ds['train'])

    curr_fg_idx = start_idx

    with tqdm(total=opt.num_examples, initial=start_idx, desc="Registering FG Audio") as pbar:
        while curr_fg_idx < opt.num_examples:
            try:
                fg_row = next(itrt)
            except Exception as e:
                log.error(f'Shard {shards[shard_idx]} (shard_idx={shard_idx}) is exhausted\nnError: {e}')
                npartitions = len(fg_data['fg_id']) // CHUNK_SIZE + int(len(fg_data['fg_id']) % CHUNK_SIZE > 0)
                fg_df = dd.DataFrame.from_dict(fg_data, npartitions=npartitions)
                safe_save_parquet(fg_df, opt.file) 
                save_checkpoint(ckpt_path, {
                    "fg_data": fg_data,
                    "start_idx": curr_fg_idx,
                    "archive_idx": archive_idx
                })
                log.complete()
                exit(0)

            if len(fg_row['utterances']['start']) == 0:
                continue
            if fg_row['duration'] <= opt.target_length + opt.start_offset + 1:
                continue
            if fg_row['utterances']['end'][-1] - fg_row['utterances']['start'][0] <= opt.target_length + opt.start_offset + 1:
                continue

            segments = find_non_overlapping_segments(
                fg_row['utterances'],
                opt.start_offset,
                opt.target_length,
                min(opt.sample_ceiling, opt.num_examples - curr_fg_idx),
                max_audio_duration
            )
            if len(segments) == 0:
                continue

            fg_audio = fg_row['audio']['array']
            for seg_idx, (start_utt_idx, end_utt_idx, seg_start, seg_end) in enumerate(segments):
                if curr_fg_idx >= opt.num_examples:
                    break

                fg_text = " ".join(fg_row['utterances']['text'][start_utt_idx:end_utt_idx + 1])
                fg_start_sample = np.round(seg_start * fg_row['audio']['sampling_rate']).astype(int)
                fg_end_sample = np.round(seg_end * fg_row['audio']['sampling_rate']).astype(int)
                if fg_end_sample >= len(fg_audio):
                    fg_end_sample = len(fg_audio) - 1
                if fg_start_sample >= fg_end_sample:
                    continue

                segment_audio = fg_audio[fg_start_sample:fg_end_sample]
                if opt.sample_rate != fg_row['audio']['sampling_rate']:
                    number_of_samples = int(len(segment_audio) * opt.sample_rate / fg_row['audio']['sampling_rate'])
                    segment_audio = resample(segment_audio, number_of_samples)

                fg_clipped_prop = 0.0
                if len(segment_audio) >= max_length:
                    fg_clipped_prop = (len(segment_audio) - max_length) / len(segment_audio)
                    segment_audio = segment_audio[:max_length]

                fg_filename = f'cnoisy_fg_{str(curr_fg_idx).zfill(8)}.wav'
                fg_path = opt.path + f'{str(archive_idx).zfill(3)}/'
                Path(fg_path).mkdir(parents=True, exist_ok=True)
                fg_path = fg_path + fg_filename
                wavfile.write(fg_path, opt.sample_rate, segment_audio)

                fg_data['fg_id'] += [curr_fg_idx]
                fg_data['fg_wav_path'] += [fg_path]
                fg_data['yodas_id'] += [fg_row['id']]
                fg_data['yodas_text'] += normalizer.normalize_batch([fg_text])
                fg_data['shard'] += [shards[shard_idx]]
                fg_data['fg_length'] += [len(segment_audio) / opt.sample_rate]
                fg_data['fg_clipped_proportion'] += [fg_clipped_prop]

                curr_fg_idx += 1
                pbar.update(1)

                if curr_fg_idx % opt.save_interval == 0:
                    npartitions = len(fg_data['fg_id']) // CHUNK_SIZE + int(len(fg_data['fg_id']) % CHUNK_SIZE > 0)
                    fg_df = dd.DataFrame.from_dict(fg_data, npartitions=npartitions)
                    safe_save_parquet(fg_df, opt.file)
                    save_checkpoint(ckpt_path, {
                        "fg_data": fg_data,
                        "start_idx": curr_fg_idx,
                        "archive_idx": archive_idx
                    })

                if curr_fg_idx % opt.archive_size == 0:
                    archive_idx += 1

    npartitions = len(fg_data['fg_id']) // CHUNK_SIZE + int(len(fg_data['fg_id']) % CHUNK_SIZE > 0)
    fg_df = dd.DataFrame.from_dict(fg_data, npartitions=npartitions)
    safe_save_parquet(fg_df, opt.file)
    save_checkpoint(ckpt_path, {
        "fg_data": fg_data,
        "start_idx": curr_fg_idx,
        "archive_idx": archive_idx
    })
    log.complete()
