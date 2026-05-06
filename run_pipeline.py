"""Orchestrates all MiniCNoiSY pipeline stages sequentially."""
import argparse
import os
import subprocess
import sys


def run_stage(script, extra_args=None):
    cmd = [sys.executable, script] + (extra_args or [])
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the MiniCNoiSY pipeline end to end.')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Root directory for all pipeline data (sets CNOISY_DATA_DIR)')
    parser.add_argument('--rir_root', type=str, default='',
                        help='Root directory containing DNS5 RIR wav files (sets RIR_ROOT_PATH)')
    parser.add_argument('--bg_dir', type=str, default='',
                        help='Directory of user-provided background audio WAV files (Stage 1)')
    parser.add_argument('--skip_bg', action='store_true', default=False,
                        help='Skip Stage 1 (BG registration)')
    parser.add_argument('--shard_idx', type=int, default=0,
                        help='YODAS2 shard index for foreground registration (Stage 2)')
    parser.add_argument('--asr_model_id', type=str, default='openai/whisper-large-v3')
    parser.add_argument('--hf_token', type=str, default='',
                        help='HuggingFace access token (can also be set via HF_ACCESS_TOKEN)')
    opt = parser.parse_args()

    os.environ['CNOISY_DATA_DIR'] = opt.data_dir
    if opt.rir_root:
        os.environ['RIR_ROOT_PATH'] = opt.rir_root
    if opt.hf_token:
        os.environ['HF_ACCESS_TOKEN'] = opt.hf_token

    if not opt.skip_bg:
        if not opt.bg_dir:
            print('[run_pipeline] Stage 1 skipped: --bg_dir not provided. '
                  'See bg_registration.py for background audio format and integration guidance.')
        else:
            print('[run_pipeline] Stage 1: BG registration')
            run_stage('bg_registration.py', ['--bg_dir', opt.bg_dir])

    print('[run_pipeline] Stage 2a: FG registration')
    run_stage('fg_registration.py', ['--shard_idx', str(opt.shard_idx)])

    print('[run_pipeline] Stage 2b: FG ASR processing')
    run_stage('fg_asr_processing.py', ['--asr_model_id', opt.asr_model_id])

    print('[run_pipeline] Stage 3a: CNoiSY registration')
    run_stage('cnoisy_registration.py', ['--asr_model_id', opt.asr_model_id])

    print('[run_pipeline] Stage 3b: CNoiSY ASR processing')
    run_stage('cnoisy_asr_processing.py', ['--asr_model_id', opt.asr_model_id])

    print('[run_pipeline] Stage 4: Split generation')
    run_stage('cnoisy_generate_splits.py', ['--asr_model_id', opt.asr_model_id])
