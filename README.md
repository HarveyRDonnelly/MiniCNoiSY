# Mini-CNoiSY Corpus

**Mini-CNoiSY** (Miniature Clean-Noisy Speech from YouTube) is a 354-hour labelled noisy speech corpus designed for the task ASR error estimation. Mini-CNoiSY was used for training and evaluating [WAV2LEV (ICASSP 2026)](https://ieeexplore.ieee.org/document/11462338/), a state-of-the-art WER estimator that predicts the underlying Levenshtein edit operation sequences for speech error.

Each corpus example pairs a clean speech segment (sourced from YODAS2) with a synthetically degraded counterpart, along with Levenshtein edit labels and WER annotations.

---

## Pipeline overview

![Pipeline Overview](img/overview.png)

The pipeline runs in four stages:

| Stage | Script(s) | Description |
|---|---|---|
| 1 | `bg_registration.py` | Registers user-provided background noise audio |
| 2 | `fg_registration.py`, `fg_asr_processing.py` | Extracts and transcribes clean speech segments from YODAS2 |
| 3 | `cnoisy_registration.py`, `cnoisy_asr_processing.py` | Generates noisy speech via staged augmentation, runs ASR, computes edit labels |
| 4 | `cnoisy_generate_splits.py` | Partitions the labelled dataset into train / validation / test splits |

All configuration is driven by the `CNOISY_DATA_DIR` environment variable (or `--data_dir` in `run_pipeline.py`). See `config.py` for all configurable defaults.

---

## Setup

**Requirements**: Python 3.9+, CUDA-capable GPU recommended for ASR inference.

```bash
pip install datasets huggingface_hub transformers torch torchaudio \
            openai-whisper jiwer librosa soundfile scipy numpy pandas \
            dask tqdm nemo_text_processing pyannote.audio matplotlib
```

**Environment variables**

| Variable | Required | Description |
|---|---|---|
| `CNOISY_DATA_DIR` | Yes | Root directory where all pipeline data is written |
| `HF_ACCESS_TOKEN` | Yes | HuggingFace token (needed to stream YODAS2) |
| `RIR_ROOT_PATH` | Stage 3 | Path to DNS5 RIR files (SLR26 and SLR28 from [OpenSLR](https://openslr.org)) |

```bash
export CNOISY_DATA_DIR=/path/to/data
export HF_ACCESS_TOKEN=hf_...
export RIR_ROOT_PATH=/path/to/rir_blob
```

**DNS5 RIR files** (required for Stage 3): download SLR26 and SLR28 from [OpenSLR](https://openslr.org) and place them under `$RIR_ROOT_PATH/SLR26/` and `$RIR_ROOT_PATH/SLR28/`.

**Background audio** (required for Stage 1): prepare a directory of 16-bit PCM WAV files at 16 kHz mono. See `bg_registration.py` for format details and integration guidance.

---

## Running the pipeline

Run all stages end to end:

```bash
python run_pipeline.py \
    --data_dir /path/to/data \
    --bg_dir /path/to/bg_audio \
    --rir_root /path/to/rir_blob \
    --shard_idx 0 \
    --asr_model_id openai/whisper-large-v3
```

Run individual stages:

```bash
# Stage 1 — BG registration
python bg_registration.py --bg_dir /path/to/bg_audio [--vd]

# Stage 2 — FG registration and ASR
python fg_registration.py --shard_idx 0
python fg_asr_processing.py

# Stage 3 — Noisy speech generation and ASR
python cnoisy_registration.py
python cnoisy_asr_processing.py

# Stage 4 — Split generation
python cnoisy_generate_splits.py
```

All scripts support `--help` for a full list of arguments.

---

## Citation

If you use MiniCNoiSY in your research, please cite:

```bibtex
@INPROCEEDINGS{11462338,
  author={Donnelly, Harvey and Shi, Ken and Penn, Gerald},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title={WAV2LEV: Predicting Levenshtein Edit Operation Sequences For Fine-Grained Estimation of Automatic Speech Recognition Error},
  year={2026},
  pages={15022-15026},
  doi={10.1109/ICASSP55912.2026.11462338}
}
```

---

## References

[1] H. Donnelly, K. Shi, and G. Penn, "WAV2LEV: Predicting Levenshtein Edit Operation Sequences For Fine-Grained Estimation of Automatic Speech Recognition Error," in *ICASSP 2026*, pp. 15022–15026. DOI: 10.1109/ICASSP55912.2026.11462338

[2] X. Li et al., "YODAS: Youtube-Oriented Dataset for Audio and Speech," in *Proc. ASRU*, 2023.

[3] K. Saijo et al., "Interspeech 2025 URGENT Speech Enhancement Challenge," in *Proc. Interspeech*, 2025.

[4] R. Cutler et al., "ICASSP 2023 Speech Signal Improvement Challenge," *IEEE Open Journal of Signal Processing*, vol. 5, 2024.

[5] H. Bredin et al., "Pyannote.audio: Neural building blocks for speaker diarization," in *ICASSP 2020*.

[6] A. Radford et al., "Robust speech recognition via large-scale weak supervision," in *Proc. ICML*, 2023.

[7] S. Watanabe et al., "ESPnet: End-to-End Speech Processing Toolkit," in *Proc. Interspeech*, 2018.

[8] L. Drude et al., "SMS-WSJ: Database, performance measures, and baseline recipe for multi-channel source separation and recognition," *arXiv:1910.13934*, 2019.
