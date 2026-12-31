---
title: WaveNet Based Low Rate Speech Coding
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
---

# WaveNet Based Low Rate Speech Coding (ICASSP 2018 Reproduction, v0.3.0)

**This is not an officially supported Google product.**

Interactive listening studio reproducing **WaveNet Based Low Rate Speech Coding** (Kleijn et al., ICASSP 2018, [arXiv:1712.01120](https://arxiv.org/abs/1712.01120)):

- **Closed-Loop WaveNet Waveform Coding (`WW`, 30-layer WaveNet)**: Bit-exact lossless arithmetic coding of 16 kHz 8-bit μ-law speech (`62.04 kb/s` raw / `63.33 kb/s` active on LibriSpeech; `52.21 kb/s` raw / `53.19 kb/s` active on VCTK; `100.0%` lossless exact match).
- **2.40 kb/s Parametric WaveNet Coding (`W_wo` and `W_w`, 30-layer WaveNet)**: Exact **48-bit / 20 ms** (`2400.0 bps`: 32 bits differential LSF, 7 bits F0, 5 bits energy, 4 bits voicing + 32-bit header) Codec 2 bitstream decoded via genuine sample-by-sample autoregressive 16 kHz WaveNet synthesis with implicit 4–8 kHz bandwidth extension (`-2.9 to -3.4 dB` MCD reduction over `libcodec2`).
- **Reference Baselines**: Real `libcodec2` (`2.40 kb/s`), `MELP` (`2.40 kb/s`), `libspeex` (`2.15 kb/s`), and `AMR-WB` (`23.05 kb/s` via `libvo-amrwbenc` + `libopencore-amrwb`).
- **Custom Audio Upload**: Run `python3 app.py` locally (bundled in this Space repository) to encode and decode arbitrary custom WAV/FLAC utterances using the pretrained Hugging Face checkpoints.
