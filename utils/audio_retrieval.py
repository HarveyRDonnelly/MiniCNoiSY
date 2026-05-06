"""Audio loading utilities for background, foreground, and noisy speech segments."""
from scipy.io.wavfile import read
from utils.noising import apply_noise

def get_bg_audio(row):
    bg_audio = read(row['bg_wav_path'])[1]
    return bg_audio

def get_fg_audio(row):
    fg_audio = read(row['fg_wav_path'])[1]
    return fg_audio

def generate_cnoisy_audio(row):
    
    fg_audio = get_fg_audio(row)
    bg_audio = get_bg_audio(row)
    
    cnoisy_audio = apply_noise(
        fg_audio,
        bg_audio,
        row
    )
    
    return cnoisy_audio

def get_cnoisy_audio(row):
    cnoisy_audio = read(row['cnoisy_wav_path'])[1]
    return cnoisy_audio