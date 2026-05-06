"""Runs ASR over registered foreground segments and computes WER against YODAS2 transcripts."""
from logger import Logger
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import argparse
import random
import os, sys
import numpy as np
from jiwer import wer, wil
from scipy.io.wavfile import read
from tqdm import tqdm
from utils.audio_retrieval import get_fg_audio
from pathlib import Path
import shutil
import pandas as pd
import whisper
import dask.dataframe as dd
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import torch
from transformers import WhisperTokenizer
from dask.diagnostics import ProgressBar
from nemo_text_processing.text_normalization import Normalizer as NeMoNormalizer
from utils.text_normalisation import CustomNormaliser

import config

CHUNK_SIZE = 1000

def process_partition(fg_df,
                      batch_size,
                      model,
                      normalizer,
                      pbar,
                      to_do_mask,
                      model_id,
                      log,
                      tokenizer):
        
    start_idx = fg_df[f'asr_yodas_fg_wer_{model_id}'].last_valid_index()
    start_idx = None
    if start_idx is None:
        start_idx = 0
    else:
        pbar.update(start_idx + 1)
        start_idx += 1

    model_device = model.device
    model_dtype  = next(model.parameters()).dtype

    for i in range(start_idx, len(fg_df), batch_size):
        batch = fg_df.iloc[i:i+batch_size]
        fg_audios = [get_fg_audio(row) for _, row in batch.iterrows()]

        audio_tensors = [torch.tensor(audio, dtype=model_dtype) for audio in fg_audios]
        padded_audios = [whisper.pad_or_trim(audio) for audio in audio_tensors]
        batch_audio = torch.stack(padded_audios)

        mel = whisper.log_mel_spectrogram(batch_audio, n_mels=128).to(model_device)
        options = whisper.DecodingOptions()
        results = whisper.decode(model, mel, options)

        fg_texts = []
        fg_languages = []
        for result in results:
            fg_text = normalizer(result.text)
            fg_texts.append(fg_text)
            fg_languages.append(result.language)

        yodas_fg_wers = []
        yodas_fg_wils = []
        for fg_text, yodas_text in zip(fg_texts, batch['yodas_text']):
            yodas_fg_wer = wer(yodas_text, fg_text)
            yodas_fg_wil = wil(yodas_text, fg_text)
            yodas_fg_wers.append(yodas_fg_wer)
            yodas_fg_wils.append(yodas_fg_wil)

        fg_df.loc[batch.index, f'asr_fg_text_{model_id}'] = fg_texts
        fg_df.loc[batch.index, f'asr_fg_language_{model_id}'] = fg_languages
        fg_df.loc[batch.index, f'asr_yodas_fg_wer_{model_id}'] = yodas_fg_wers
        fg_df.loc[batch.index, f'asr_yodas_fg_wil_{model_id}'] = yodas_fg_wils

        pbar.update(len(batch))

    return fg_df

def get_fg_audio(row):
    fg_audio = read(row['fg_wav_path'])[1]
    return fg_audio

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=str, default="harvey", help='Choice of random seed')
    parser.add_argument('--sample_rate', type=int, default=16000, help='Sample rate for both bg and fg audio clips')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of dask workers')
    parser.add_argument('--file', type=str, default=config.FG_REGISTRATION_PATH, help='Where to load cnoisy df')
    parser.add_argument('--asr_file', type=str, default=config.FG_ASR_PATH, help='Where to load cnoisy df')
    parser.add_argument('--min_gwn_variance', type=float, default=0, help='Minimum variance for gaussian noise applied')
    parser.add_argument('--max_gwn_variance', type=float, default=0.5, help='Maximum variance for gaussian noise applied')
    parser.add_argument('--save_interval', type=int, default=1000, help='Save df at this interval of processing partitions')
    parser.add_argument('--min_lambda', type=float, default=0.2, help='Minimum choice of lambda for layering')
    parser.add_argument('--max_lambda', type=float, default=1, help='Maximum choice of lambda for layering')
    parser.add_argument('--batch_size', type=int, default=32, help='The number of examples in each inference batch')
    parser.add_argument('--overwrite', action='store_true', default=False, help='Whether to overwrite existing file')
    parser.add_argument('--asr_model_id', type=str, default="openai/whisper-large-v3", help='ASR model choice')

    opt = parser.parse_args()
    log = Logger(script_name="FG ASR Processing")
    log.welcome()

    random.seed(opt.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if torch.cuda.is_available() else "float32"

    model_id = opt.asr_model_id
    model_name = "large-v3"
    model = whisper.load_model(model_name)
    
    asr_keys = [
        f'asr_fg_text_{model_id}',
        f'asr_fg_language_{model_id}',
        f'asr_yodas_fg_wer_{model_id}',
        f'asr_yodas_fg_wil_{model_id}',
    ]
    
    if Path(opt.asr_file).exists():
        fg_df = dd.read_parquet(opt.asr_file)
    elif Path(opt.file).exists():
        fg_df = dd.read_parquet(opt.file)
        fg_df[asr_keys[0]] = ""
        fg_df[asr_keys[1]] = ""
        for asr_key in asr_keys[2:]:
            fg_df[asr_key] = np.nan
    else:
        raise FileNotFoundError(f'FG DataFrame ({opt.asr_file} nor {opt.file}) not found.')

    npartitions = len(fg_df.index) // CHUNK_SIZE
    fg_df = fg_df.repartition(npartitions=npartitions)
    to_do_mask = fg_df[asr_keys[2]].isna()
    
    tokenizer = WhisperTokenizer.from_pretrained(model_id)
    num_examples = len(fg_df)
    temp_path = opt.asr_file + "_temp"
    
    nemo_norm = NeMoNormalizer(lang="en", input_case="lower_cased",
                    deterministic=True, cache_dir=".tn_cache")
    normalizer = CustomNormaliser(nemo_norm)
    tokenizer = WhisperTokenizer.from_pretrained(model_id)
    
    tqdm._instances.clear()
    processed_partitions = []
    
    with tqdm(total=num_examples, desc=f'FG ASR Processing ({model_id})', position=0, leave=True) as pbar:
        for idx in range(fg_df.npartitions):
            fg_partition = fg_df.get_partition(idx).compute()
            to_do_partition = to_do_mask.get_partition(idx).compute()
            
            processed_partition = process_partition(
                fg_partition,
                opt.batch_size,
                model,
                normalizer,
                pbar,
                to_do_mask,
                model_id,
                log,
                tokenizer)
            
            processed_partitions.append(processed_partition)
            
            if (idx + 1) % opt.save_interval == 0:
                print(f'\nSaving at partition #{idx + 1}:')
                combined_df = dd.from_pandas(pd.concat(processed_partitions), npartitions=len(processed_partitions))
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
