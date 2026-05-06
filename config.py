"""Central configuration for the MiniCNoiSY pipeline; set CNOISY_DATA_DIR to your data root."""
import os

CNOISY_DATA_DIR = os.environ.get('CNOISY_DATA_DIR', '')

def _path(*parts):
    return os.path.join(CNOISY_DATA_DIR, *parts) if CNOISY_DATA_DIR else ''

FG_STORAGE_PATH          = _path('fg')
FG_REGISTRATION_PATH     = _path('cnoisy_fg.parquet')
FG_ASR_PATH              = _path('cnoisy_fg_asr.parquet')
BG_STORAGE_PATH          = _path('bg')
BG_REGISTRATION_PATH     = _path('cnoisy_bg.parquet')
CNOISY_STORAGE_PATH      = _path('cnoisy')
CNOISY_REGISTRATION_PATH = _path('cnoisy.parquet')
CNOISY_ASR_PATH          = _path('cnoisy_asr.parquet')
SPLITS_PATH              = _path('splits')
CACHE_DIR                = _path('cache') or '.cache'

RIR_ROOT_PATH   = os.environ.get('RIR_ROOT_PATH', '')
ASR_MODEL_ID    = 'openai/whisper-large-v3'
SAMPLE_RATE     = 16000
HF_ACCESS_TOKEN = os.environ.get('HF_ACCESS_TOKEN', '')
