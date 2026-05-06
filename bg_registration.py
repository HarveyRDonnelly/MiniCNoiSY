"""
Registers background (BN) audio files into the MiniCNoiSY pipeline.

To integrate your own BN audio, prepare a directory of 16-bit PCM WAV files
sampled at 16 kHz mono, with each clip no longer than ~30 seconds, and pass
the directory path to --bg_dir. Run with --vd to apply voice activity detection
(pyannote.audio) and filter out clips with significant speech content; this
requires a HuggingFace access token set via the HF_ACCESS_TOKEN environment
variable or the --hf_token argument.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyannote.audio import Pipeline
from scipy.io import wavfile
from scipy.io.wavfile import read
from tqdm import tqdm

import config
from logger import Logger


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=str, default="harvey")
    parser.add_argument('--sample_rate', type=int, default=config.SAMPLE_RATE)
    parser.add_argument('--file', type=str, default=config.BG_REGISTRATION_PATH,
                        help='Output parquet path for BG manifest')
    parser.add_argument('--path', type=str, default=config.BG_STORAGE_PATH,
                        help='Directory for processed BG audio files')
    parser.add_argument('--save_interval', type=int, default=25)
    parser.add_argument('--overwrite', action='store_true', default=False)
    parser.add_argument('--archive_size', type=int, default=1000)
    parser.add_argument('--bg_dir', type=str, required=True,
                        help='Directory containing source background audio WAV files')
    parser.add_argument('--vd', action='store_true', default=False,
                        help='Filter files with significant speech via pyannote VAD')
    parser.add_argument('--hf_token', type=str, default=config.HF_ACCESS_TOKEN,
                        help='HuggingFace access token for pyannote VAD model')

    opt = parser.parse_args()

    log = Logger(script_name="BG Audio Registration")
    log.welcome()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    random.seed(opt.seed)

    wav_files = sorted(Path(opt.bg_dir).rglob('*.wav'))
    num_examples = len(wav_files)

    if Path(opt.file).exists() and not opt.overwrite:
        bg_df = pd.read_parquet(opt.file)
        bg_data = bg_df.to_dict(orient='list')
        start_idx = bg_data['bg_id'][-1] + 1
        archive_idx = (start_idx // opt.archive_size) + 1
    else:
        bg_data = {
            "bg_id": [],
            "bg_wav_path": [],
            "bg_speech_duration": [],
            "bg_speech_proportion": [],
            "bg_length": [],
        }
        archive_idx = 1
        start_idx = 1

    if opt.vd:
        vd_pipe = Pipeline.from_pretrained("pyannote/voice-activity-detection",
                                           use_auth_token=opt.hf_token)
    else:
        vd_pipe = None

    max_length = np.round(29.9 * opt.sample_rate).astype(int).item()

    with tqdm(total=num_examples, initial=start_idx - 1, desc="Registering BG Audio") as pbar:
        for curr_bg_idx, wav_path in enumerate(wav_files[start_idx - 1:], start=start_idx):
            pbar.update(1)

            bg_audio = read(str(wav_path))
            bg_audio = np.array(bg_audio[1], dtype=float)
            if bg_audio.ndim == 2:
                bg_audio = bg_audio.sum(axis=1) / 2
            bg_audio = bg_audio / 32768
            bg_length = min(len(bg_audio), max_length)
            bg_audio = bg_audio[:bg_length]

            if opt.vd and vd_pipe is not None:
                bg_vd_out = vd_pipe({
                    "waveform": torch.tensor(bg_audio).to(device, dtype=torch.float32)[None, :],
                    "sample_rate": opt.sample_rate,
                    "channel": 0})
                bg_vd_vals = list(bg_vd_out.get_timeline().support_iter())
                speech_duration = sum([seg.duration for seg in bg_vd_vals])
                total_duration = len(bg_audio) / opt.sample_rate
                relative_speech = speech_duration / total_duration
            else:
                speech_duration = -1.0
                relative_speech = -1.0

            bg_filename = f'cnoisy_bg_{str(curr_bg_idx).zfill(8)}.wav'
            bg_path = opt.path + f'{str(archive_idx).zfill(3)}/'
            Path(bg_path).mkdir(parents=True, exist_ok=True)
            bg_path = bg_path + bg_filename
            wavfile.write(bg_path, opt.sample_rate, bg_audio)

            bg_data['bg_id']               += [curr_bg_idx]
            bg_data['bg_wav_path']          += [bg_path]
            bg_data['bg_speech_duration']   += [speech_duration]
            bg_data['bg_speech_proportion'] += [relative_speech]
            bg_data['bg_length']            += [len(bg_audio) / opt.sample_rate]

            if curr_bg_idx % opt.save_interval == 0:
                pd.DataFrame.from_dict(bg_data).to_parquet(opt.file)

            if curr_bg_idx % opt.archive_size == 0:
                archive_idx += 1

    pd.DataFrame.from_dict(bg_data).to_parquet(opt.file)
    log.complete()
