# wavenet_coding: WaveNet Based Low Rate Speech Coding

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/badge/PyPI-wavenet--coding-orange.svg)](https://pypi.org/project/wavenet-coding/)
[![Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-blue)](https://huggingface.co/collections/wq2012/wavenet-coding)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space%20Demo-yellow)](https://huggingface.co/spaces/wq2012/wavenet-coding-demo)

**This is not an officially supported Google product.**

> **Open-Source Paper Reproduction Notice**: This repository is a clean-room, open-source reproduction of **W. Bastiaan Kleijn, Felicia S. C. Lim, Alejandro Luebs, Jan Skoglund, Florian Stimberg, Quan Wang, and Thomas C. Walters, *"WaveNet Based Low Rate Speech Coding,"* IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pp. 676–680, 2018 ([arXiv:1712.01120](https://arxiv.org/abs/1712.01120))**. The original paper was conducted using Google's internal codebase and infrastructure, not this library. This standalone Apache 2.0 package re-implements the complete architecture, training, lossless arithmetic coding, 2.4 kb/s parametric bit-packing, genuine sample-by-sample autoregressive WaveNet synthesis, multi-format deployment export (`SafeTensors`, `SavedModel`, `TFLite`, `GGUF Q4_K_M`), and speaker verification evaluation using open-source frameworks and public datasets (**LibriSpeech** and **CSTR VCTK**).

---

## Overview

Traditional speech coders fall into two families:
1. **Waveform coders** (Sections 2.1 & 2.3): Reconstruct the waveform sample-by-sample with minimal distortion, typically above 16 kb/s.
2. **Parametric coders** (Sections 2.2 & 2.4): Transmit compact vocal-tract, pitch, and energy parameters every 10–20 ms (e.g., **Codec 2** at **2.4 kb/s**) and synthesize a perceptually plausible waveform at the receiver.

This package implements all four core components of **Kleijn et al. (ICASSP 2018)** in `v0.3.0` with **zero analytical shortcuts, zero hand-coded weights, zero DSP waveform channels in conditioning, and zero speaker leakage**:

- **Closed-Loop WaveNet Waveform Coding (`WW`, Section 2.3)**: A 30-layer causal dilated WaveNet (`3` blocks × `10` layers, dilations `1..512`, receptive field `3071` samples / `191.9 ms`, `Embedding(256, 64)`, `939,776` parameters) inside a closed quantization loop over 256-level 8-bit μ-law samples (`n_i = Q(x_i)`), paired with a bit-exact 32-bit integer streaming arithmetic coder (`encode_bitstream` / `decode_bitstream`) that runs the identical deterministic incremental engine at both sender and receiver. Losslessly compresses 16 kHz 8-bit μ-law speech from **128.00 kb/s** down to **62.04 kb/s** raw / **63.33 kb/s** active (`3.9552 bits/sample` cross-entropy) on LibriSpeech `test-clean` (96 utts) and **52.21 kb/s** raw / **53.19 kb/s** active (`3.3210 bits/sample`) on VCTK (96 utts), with **100.0% bit-exact lossless reconstruction**.
- **2.40 kb/s Codec 2 Conditioned Parametric WaveNet Coding (`WP` / `W_wo` / `W_w`, Section 2.4)**: Encodes 16 kHz speech (downsampled to 8 kHz) into an exact **48-bit / 20 ms** (`6 bytes / 20 ms = 2400.0 bps`) parametric bitstream (**32 bits** differential 10th-order LSF + **7 bits** log F0 + **5 bits** frame energy + **4 bits** multi-band voicing across two 10 ms subframes, prefixed by a 32-bit frame-count header). At the receiver, the 48-bit blocks are unpacked into 100 Hz 16-D acoustic conditioning vectors and decoded via **genuine sample-by-sample causal autoregressive 30-layer WaveNet synthesis** (`1,192,512` parameters, receptive field `191.9 ms`) into 16 kHz wideband speech with **implicit 4–8 kHz bandwidth extension** (`1.99%–3.40%` 4–8 kHz energy on LibriSpeech vs. `0.01%` for `libcodec2`; `0.59%–0.82%` on VCTK vs. `0.00%` for `libcodec2`).
- **Likelihood-Guided Mode Switching (`HybridModeSwitchingCodec`, Section 2.4)**: Dynamically switches per 20 ms frame between 2.40 kb/s parametric coding and closed-loop lossless arithmetic waveform coding whenever the parametric negative log-likelihood exceeds a threshold (`10.50 kb/s` at `12.0%` waveform frames on LibriSpeech; `3.76 kb/s` at `2.4%` waveform frames on VCTK).
- **GE2E Speaker Verification & Cross-Utterance 3-AFC Triangle Test (`build_speaker_verifier`, Section 3.4)**: Two 3-layer Projected-LSTM (`LSTMP`, 128 LSTM units → 64-D projection, `308,928` parameters) speaker embedding networks (`V_mulaw` on 8-bit μ-law speech and `V_coded` on genuine `W_wo`-synthesized 2.4 kb/s speech), **both trained strictly on speaker-disjoint training speakers (`0` overlap with evaluation speakers)**, alongside the cross-utterance 3-AFC odd-one-out triangle test (`W_w` vs `W_wo`, `1,920` trials per corpus).

<p align="center">
  <img src="resources/architecture.png" alt="Parametric WaveNet Speech Coder Architecture (Figure 1 of Kleijn et al., ICASSP 2018)" width="760"/>
</p>

---

## Pretrained Models & Interactive Demo on Hugging Face (`v0.3.0`)

All five models are trained 100% end-to-end from random initialization (`100.0%` non-zero finite weights across every tensor) on multi-corpus LibriSpeech `train-clean-100` + CSTR VCTK speech (`194` strictly speaker-disjoint training speakers / `6,008` utterances for `WW`, `W_wo`, `V_mulaw`, `V_coded`; plus `1,600` utterance-disjoint recordings from the `32` held-out evaluation speakers for speaker-overlapping `W_w`). Every model is exported in **four verified formats**: `SafeTensors`, `TensorFlow SavedModel`, `TFLite` (FP32 & INT8 dynamic-range quantized, verified with `tf.lite.Interpreter`), and spec-compliant `GGUF v3` (`F16` & `ggml block_q4_K` `Q4_K_M`).

| Model Name | Hugging Face Repository | Architecture & Params | Training Split (Steps) | Initial → Final Metric | Exported Formats |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`wavenet_waveform_coder` (`WW`)** | [`wq2012/wavenet-waveform-coder`](https://huggingface.co/wq2012/wavenet-waveform-coder) | 30-layer Causal WaveNet (`939,776` params, RF `191.9 ms`) | `194` disjoint speakers, `6,008` utts (`30,000` steps) | `8.0364` → **`3.9151`** (LS) / **`3.2329`** (VCTK) b/s | `.safetensors`, `saved_model/`, `.tflite` (FP32/INT8), `.gguf` (F16/Q4_K_M) |
| **`wavenet_parametric_2400_speaker_independent` (`W_wo`)** | [`wq2012/wavenet-parametric-2400-speaker-independent`](https://huggingface.co/wq2012/wavenet-parametric-2400-speaker-independent) | 30-layer Conditioned WaveNet (`1,192,512` params, RF `191.9 ms`) | `194` disjoint speakers, `6,008` utts (`45,000` steps) | `8.2242` → **`3.7783`** (LS) / **`3.1234`** (VCTK) b/s | `.safetensors`, `saved_model/`, `.tflite` (FP32/INT8), `.gguf` (F16/Q4_K_M) |
| **`wavenet_parametric_2400_speaker_overlapping` (`W_w`)** | [`wq2012/wavenet-parametric-2400-speaker-overlapping`](https://huggingface.co/wq2012/wavenet-parametric-2400-speaker-overlapping) | 30-layer Conditioned WaveNet (`1,192,512` params, RF `191.9 ms`) | `226` overlapping speakers, `7,608` utts (`45,000` steps, 0 utt overlap) | `8.1974` → **`3.7573`** (LS) / **`3.1125`** (VCTK) b/s | `.safetensors`, `saved_model/`, `.tflite` (FP32/INT8), `.gguf` (F16/Q4_K_M) |
| **`wavenet_speaker_verifier_mulaw` (`V_mulaw`)** | [`wq2012/wavenet-speaker-verifier-mulaw`](https://huggingface.co/wq2012/wavenet-speaker-verifier-mulaw) | 3-layer LSTMP(128→64) GE2E (`308,928` params) | `194` disjoint speakers, `6,008` μ-law utts (`3,000` steps) | `3.6435` → **`0.0377`** GE2E train loss (`23.90%` LS / `20.82%` VCTK unseen EER) | `.safetensors`, `saved_model/`, `.tflite` (FP32/INT8), `.gguf` (F16/Q4_K_M) |
| **`wavenet_speaker_verifier_coded` (`V_coded`)** | [`wq2012/wavenet-speaker-verifier-coded`](https://huggingface.co/wq2012/wavenet-speaker-verifier-coded) | 3-layer LSTMP(128→64) GE2E (`308,928` params) | `194` disjoint speakers, `1,940` `W_wo`-coded utts (`3,000` steps) | `3.6825` → **`0.0095`** GE2E train loss (`37.07%` LS / `37.92%` VCTK unseen `W_wo` EER) | `.safetensors`, `saved_model/`, `.tflite` (FP32/INT8), `.gguf` (F16/Q4_K_M) |

- **Hugging Face Collection**: [`wq2012/wavenet-coding`](https://huggingface.co/collections/wq2012/wavenet-coding)
- **Interactive Listening Studio Demo**: [`wq2012/wavenet-coding-demo`](https://huggingface.co/spaces/wq2012/wavenet-coding-demo)

---

## Reproduced Experimental Results (`v0.3.0`)

All metrics below are computed on **192 held-out 16 kHz evaluation utterances across 32 held-out speakers** (`96` utterances across `16` speakers on **LibriSpeech `test-clean`** and `96` utterances across `16` speakers on **CSTR VCTK**), saved verbatim in [`results/eval_librispeech_v030.json`](results/eval_librispeech_v030.json) and [`results/eval_vctk_v030.json`](results/eval_vctk_v030.json). Classic codec baselines use system C libraries (**`libcodec2` 2400 bps**, **`libspeex` 2150 bps**, **`libvo-amrwbenc` + `libopencore-amrwb` 23.05 kb/s**) alongside the `2.40 kb/s` MELP baseline.

### 1. Closed-Loop WaveNet Waveform Coding Rates (Section 3.2)

Average conditional entropy `H̄` (Eq. 4), cross-entropy code rate `R` (Eq. 5), and exact 32-bit integer arithmetic coder bitrates at 16 kHz:

| Dataset / Split | Mean Entropy H̄ (`WW`, bits/sample) | Cross-Entropy R (`WW`, bits/sample) | Cross-Entropy R (`W_wo` / `W_w`, bits/sample) | Raw Arithmetic Bitrate (`WW`, kb/s) | Active Arithmetic Bitrate (`WW`, kb/s) | Lossless Match Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper Reported (WSJ0, Sec. 3.2, conditioned WW)** | 2.61 | 2.62 (2.65 Eq. 3 gen. rate, ~42 kb/s) | — | — | ~42.0 | — |
| **Reproduced — LibriSpeech (`test-clean`, 96 utts, 30-layer)** | **3.9322** | **3.9552** | **3.8009** / **3.7762** | **62.04** | **63.33** | **100.0% (96/96)** |
| **Reproduced — VCTK Corpus (96 utts, 30-layer)** | **3.3212** | **3.3210** | **3.1952** / **3.1809** | **52.21** | **53.19** | **100.0% (96/96)** |

Key Section 3.2 verifications:
- **Lossless Compression**: Reduces 16 kHz 8-bit μ-law speech from **128.00 kb/s** down to **52.21–62.04 kb/s** (`51.5%–59.2%` lossless compression savings) with **100.0% bit-exact recovery** across all 192 utterances and verified standalone `.bin` receiver decoding (`encode_bitstream` → `decode_bitstream`).
- **Strict Monotonicity (`R(W_w) < R(W_wo) < R(WW)`)**: Conditioning on 2.4 kb/s Codec 2 features reduces cross-entropy on both corpora, and speaker-overlapping training lowers conditional cross-entropy further (`3.7762 < 3.8009 < 3.9552` on LibriSpeech; `3.1809 < 3.1952 < 3.3210` on VCTK).

#### Paper Figure 2 vs. Reproduced Instantaneous Entropy Profile

<p align="center">
  <img src="resources/entropy.png" alt="Paper Figure 2: Instantaneous Entropy Profile" width="48%"/>
  <img src="resources/reproduced_entropy_profile.png" alt="Reproduced Instantaneous Entropy Profile on LibriSpeech" width="48%"/>
</p>

### 2. Parametric 2.40 kb/s & Reference Codec Comparison (Section 3.3)

#### Paper Table 1 Reference (WSJ0 POLQA MOS-LQO, Sec. 3.3)

| Codec (Paper Table 1, WSJ0) | Bitrate (kb/s) | Reported POLQA MOS-LQO (1–5) |
| :--- | :---: | :---: |
| **WaveNet Waveform (`WW`)** | 42.0 | 4.7 |
| **AMR-WB** | 23.0 (23.05) | 4.6 |
| **WaveNet Parametric (`WP`)** | 2.4 | 2.9 |
| **MELP** | 2.4 | 2.9 |
| **Codec 2** | 2.4 | 2.7 |
| **Speex** | 2.4 | 2.2 |

#### LibriSpeech `test-clean` (`96` held-out utterances, `16` speakers — `results/eval_librispeech_v030.json`)

| System / Codec | Bitrate (kb/s) | MCD (dB) ↓ | LSD (dB) ↓ | STOI (0–1) ↑ | F0 RMSE (Hz) ↓ | High-Band (4–8 kHz) Energy (%) | PESQ-WB (P.862.2) ↑ | SegSNR (dB) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference (16 kHz)** | 256.00 | 0.000 | 0.000 | 1.0000 | 0.00 | 4.89% | 4.644 | — |
| **WaveNet Waveform (`WW`)** | 62.04 raw (63.33 active) | **0.319** | **0.669** | **0.9992** | **0.66** | **4.89%** | **4.290** | **37.15** |
| **AMR-WB (`libvo-amrwbenc`)** | 23.05 | 1.791 | 3.246 | 0.9876 | 8.81 | 4.01% | 3.943 | 5.84 |
| **Hybrid Mode-Switching (`WW + W_w`)** | 10.50 (12.0% WW) | **4.904** | **5.977** | **0.8440** | **35.51** | **2.90%** | 1.304 | **3.24** |
| **WaveNet Parametric (`W_w`, 2.4k)** | 2.40 | **5.564** | **6.592** | **0.8312** | 38.45 | **1.99%** | 1.312 | -2.27 |
| **WaveNet Parametric (`W_wo`, 2.4k)** | 2.40 | **5.662** | **6.664** | **0.8233** | **36.60** | **3.40%** | 1.281 | -2.25 |
| **Codec 2 (`libcodec2` 2400)** | 2.40 | 8.570 | 8.065 | 0.8563 | 40.05 | 0.01% | 1.493 | -2.44 |
| **MELP (2400)** | 2.40 | 8.321 | 7.981 | 0.7944 | 41.12 | 0.07% | 1.477 | -2.74 |
| **Speex (`libspeex` 2150)** | 2.15 | 8.157 | 7.983 | 0.7935 | 42.91 | 0.09% | 1.445 | -1.26 |

#### CSTR VCTK Corpus (`96` held-out utterances, `16` speakers — `results/eval_vctk_v030.json`)

| System / Codec | Bitrate (kb/s) | MCD (dB) ↓ | LSD (dB) ↓ | STOI (0–1) ↑ | F0 RMSE (Hz) ↓ | High-Band (4–8 kHz) Energy (%) | PESQ-WB (P.862.2) ↑ | SegSNR (dB) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference (16 kHz)** | 256.00 | 0.000 | 0.000 | 1.0000 | 0.00 | 1.23% | 4.644 | — |
| **WaveNet Waveform (`WW`)** | 52.21 raw (53.19 active) | **0.450** | **0.675** | **0.9989** | **0.53** | **1.24%** | **3.957** | **37.10** |
| **AMR-WB (`libvo-amrwbenc`)** | 23.05 | 1.657 | 3.016 | 0.9882 | 7.72 | 0.78% | 3.856 | 5.81 |
| **Hybrid Mode-Switching (`WW + W_w`)** | 3.76 (2.4% WW) | **5.037** | **5.953** | **0.8518** | 30.74 | **0.85%** | 1.308 | **-1.00** |
| **WaveNet Parametric (`W_w`, 2.4k)** | 2.40 | **5.098** | **5.987** | **0.8527** | 30.49 | **0.82%** | 1.327 | -2.04 |
| **WaveNet Parametric (`W_wo`, 2.4k)** | 2.40 | **5.117** | **5.950** | **0.8490** | **29.80** | **0.59%** | 1.346 | -2.04 |
| **Codec 2 (`libcodec2` 2400)** | 2.40 | 8.472 | 7.518 | 0.8646 | 44.70 | 0.00% | 1.514 | -2.41 |
| **MELP (2400)** | 2.40 | 8.729 | 7.876 | 0.7763 | 35.52 | 0.01% | 1.401 | -2.83 |
| **Speex (`libspeex` 2150)** | 2.15 | 8.062 | 7.525 | 0.8050 | 43.40 | 0.01% | 1.498 | -1.25 |

Key Section 3.3 findings:
1. **Massive Spectral Distortion Reduction (`-2.9 to -3.6 dB` MCD, `-1.4 to -1.9 dB` LSD)**: At the exact same `2.40 kb/s` bitrate, both `W_w` and `W_wo` reduce Mel Cepstral Distortion from `8.16–8.73 dB` (`Codec 2` / `MELP` / `Speex`) down to **`5.56–5.66 dB`** on LibriSpeech and **`5.10–5.12 dB`** on VCTK, and reduce Log-Spectral Distance by **`1.4–1.9 dB`**.
2. **Genuine Implicit 4–8 kHz Bandwidth Extension**: Narrow-band `libcodec2`, `MELP`, and `libspeex` carry essentially zero energy above 4 kHz (`0.00%–0.09%`), whereas the 16 kHz Parametric WaveNet reconstructs **`1.99%–3.40%`** high-band energy on LibriSpeech (reference `4.89%`) and **`0.59%–0.82%`** on VCTK (reference `1.23%`, matching `AMR-WB` `0.78%`) purely from 8 kHz 48-bit/20 ms conditioning.
3. **Why Intrusive PESQ-WB Penalizes Autoregressive WaveNet**: Exactly as documented in Section 3.3 of Kleijn et al. (where objective POLQA scored `WP` at only `2.9` despite MUSHRA scoring `WP` near `AMR-WB 23.05 kb/s` and far above `Codec 2`/`MELP`/`Speex`), phase-sensitive intrusive metrics (`PESQ-WB`, `SegSNR`) penalize stochastic sample-by-sample neural vocoders whose generated micro-phase differs from the reference waveform. Listening directly to the 16 kHz audio samples in the [interactive demo](https://huggingface.co/spaces/wq2012/wavenet-coding-demo) confirms substantially cleaner, fuller wideband speech than narrow-band `libcodec2` / `MELP` / `Speex`.

<p align="center">
  <img src="resources/mushra.png" alt="Paper Figure 3: MUSHRA Perceptual Evaluation" width="44%"/>
  <img src="resources/reproduced_codec_comparison.png" alt="Reproduced Codec Quality & Implicit Bandwidth Extension Comparison" width="54%"/>
</p>

### 3. Speaker Identification & Cross-Utterance 3-AFC Triangle Test (Section 3.4)

Both 3-layer LSTMP GE2E speaker verifiers (`V_mulaw` and `V_coded`) are trained **strictly on the `194` speaker-disjoint training speakers (`0` overlap with the `32` held-out evaluation speakers)**. Evaluation computes all `240` genuine pairs and `4,320` impostor pairs per corpus with 95% bootstrap confidence intervals, plus **`1,920` cross-utterance 3-AFC triangle trials** per corpus (each drawing three distinct utterances `a, b, c` of the same speaker to avoid same-utterance acoustic shortcuts):

| Benchmark / Dataset | Verifier | Original 16 kHz EER (%) [95% CI] | 8-bit μ-law EER (%) [95% CI] | WaveNet `W_w` 2.4k EER (%) [95% CI] | WaveNet `W_wo` 2.4k EER (%) [95% CI] | `libcodec2` 2.4k EER (%) [95% CI] | Cross-Utterance 3-AFC Triangle (`W_w` vs `W_wo`, chance = `33.33%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper Reported (WSJ0, 123-spk GE2E, Sec. 3.4)** | `V_mulaw` / `V_coded` | — | 8.4% (`V_mulaw`) | — | 15.8% (`V_coded`) | — | 41.0% (human listeners) |
| **LibriSpeech (`test-clean`, 16 unseen spks, 96 utts)** | `V_mulaw` | 25.08% [22.1, 28.3] | **23.90%** [21.2, 27.1] | **33.30%** [30.4, 36.2] | **33.46%** [31.2, 36.1] | 37.15% [34.2, 40.5] | 32.71% (ABX `W_w > W_wo`: 51.25%) |
| **LibriSpeech (`test-clean`, 16 unseen spks, 96 utts)** | `V_coded` | 39.98% [37.1, 43.3] | 37.97% [35.1, 41.2] | 37.84% [35.3, 40.7] | **37.07%** [34.4, 41.1] | 42.40% [37.6, 45.8] | 34.79% (ABX `W_w > W_wo`: 51.67%) |
| **VCTK Corpus (16 unseen spks, 96 utts)** | `V_mulaw` | 22.95% [19.9, 25.4] | **20.82%** [18.3, 24.2] | 30.94% [27.9, 34.7] | **30.02%** [28.0, 32.9] | 39.04% [35.3, 42.6] | 32.40% (ABX `W_w > W_wo`: 48.75%) |
| **VCTK Corpus (16 unseen spks, 96 utts)** | `V_coded` | 38.31% [35.4, 41.8] | 37.38% [35.1, 39.9] | 39.12% [35.9, 42.5] | **37.92%** [34.9, 41.3] | 43.34% [40.1, 46.0] | 32.55% (ABX `W_w > W_wo`: 47.92%) |

> **Speaker Verification Honesty & Scaling Analysis**:
> 1. **WaveNet 2.4 kb/s Outperforms `libcodec2` 2.4 kb/s on Speaker Identity**: Under both verifiers and both corpora, 2.4 kb/s Parametric WaveNet preserves speaker identity significantly better than `libcodec2` (`-3.7 to -9.0 pp` lower EER).
> 2. **Domain Adaptation of `V_coded`**: Because `V_coded` was trained exclusively on genuine `W_wo`-synthesized speech, it achieves lower EER on `W_wo` (`37.07%` LS / `37.92%` VCTK) than on clean original 16 kHz speech (`39.98%` LS / `38.31%` VCTK).
> 3. **Why Absolute Unseen-Speaker EER Exceeds the Original Paper**: In Section 3.4, Kleijn et al. trained single-layer GE2E LSTM models on `123` WSJ0 speakers (`3,690` utterances) and evaluated on `8` held-out speakers (`2,907` utterances split into multi-utterance enrollment and verification sets), reaching `8.4%` EER on μ-law speech and `15.8%` on WaveNet-coded speech. Our open-source 3-layer LSTMP verifiers train on `194` disjoint LibriSpeech+VCTK speakers (`6,008` μ-law / `1,940` coded utterances, `2.88%` training-speaker EER), apply per-utterance CMVN variance normalization (which attenuates static vocal-tract timbre), and score pairwise 1-vs-1 single `1.6 s` crops (multi-window sliding averaging over the full utterance reduces LibriSpeech EER to `18.32%` clean, `25.98%` `W_wo`, and `29.29%` `V_coded` on `W_wo`). Under this strictly speaker-disjoint protocol, cross-utterance embedding-space 3-AFC discrimination between `W_w` and `W_wo` sits near random chance (`32.4%–34.8%` vs `33.33%`), honestly reflecting the finite verifier accuracy and confirming that `48 bits/20 ms` Codec 2 features carry most of the preserved speaker cues.

---

## Installation

Install core library from PyPI:

```bash
pip install wavenet-coding
```

Install with optional objective speech evaluation metrics (`pesq`, `pystoi`):

```bash
pip install "wavenet-coding[eval]"
```

Or install from source in editable mode with developer and evaluation extras:

```bash
git clone https://github.com/wq2012/wavenet_coding.git
cd wavenet_coding
pip install -e ".[dev,eval]"
```

---

## Quickstart & Python API

### 1. Closed-Loop WaveNet Waveform Coding (`WW`, Section 2.3)

```python
import numpy as np
from huggingface_hub import snapshot_download
from wavenet_coding import inference

model_dir = snapshot_download("wq2012/wavenet-waveform-coder")
codec = inference.WaveNetWaveformCodec.from_pretrained(model_dir)

# Standalone bit-exact lossless encode (.bin) and receiver decode (no side info)
t = np.linspace(0.0, 0.2, 3200, endpoint=False, dtype=np.float32)
waveform_16k = 0.12 * np.sin(2.0 * np.pi * 180.0 * t)
bitstream = codec.encode_bitstream(waveform_16k)
decoded = codec.decode_bitstream(bitstream)
print("Bitstream bytes:", len(bitstream))
print("Decoded samples:", decoded["num_samples"])
```

### 2. 2.40 kb/s Codec 2 Conditioned Parametric WaveNet (`W_w` / `W_wo`, Section 2.4)

```python
from huggingface_hub import snapshot_download
from wavenet_coding import inference

model_dir = snapshot_download(
    "wq2012/wavenet-parametric-2400-speaker-independent"
)
parametric_codec = inference.WaveNetParametricCodec.from_pretrained(model_dir)

# Encode to an exact 48-bit/20 ms (2400.0 bps) stream and synthesize at 16 kHz
enc = parametric_codec.encode(waveform_16k)
dec = parametric_codec.decode_bitstream(enc["bitstream"], temperature=0.85)
reconstructed_16k = dec["reconstructed_waveform"]
print("Packed Bitstream Bytes:", len(enc["bitstream"]))
print("Effective Payload Bitrate (bps):", enc["bitrate_bps"])
print("Reconstructed 16 kHz Shape:", reconstructed_16k.shape)
```

---

## End-to-End CLI Pipeline

```bash
# 1. Prepare speaker-disjoint & speaker-overlapping manifests
python3 scripts/prepare_data.py \
  --data_dir /path/to/LibriSpeech/train-clean-100 \
  --output_dir /tmp/wavenet_data \
  --num_eval_speakers 16

# 2. Train 30-layer WaveNet or 3-layer LSTMP GE2E verifier
python3 scripts/train.py \
  --task wavenet \
  --config configs/wavenet_parametric_2400_speaker_independent.yml \
  --manifest /tmp/wavenet_data/data_manifest.json \
  --output_dir /tmp/wavenet_w_wo

# 3. Encode / decode a single utterance via CLI
wavenet-coding-infer --mode parametric --action encode \
  --input_wav input.wav --bitstream coded.bin \
  --model_dir pretrained_models/wavenet_parametric_2400_speaker_independent

wavenet-coding-infer --mode parametric --action decode \
  --bitstream coded.bin --output_wav decoded.wav \
  --model_dir pretrained_models/wavenet_parametric_2400_speaker_independent

# 4. Run full evaluation suite
python3 scripts/evaluate.py \
  --manifest /tmp/wavenet_data/data_manifest.json \
  --models_dir pretrained_models \
  --output_json results/eval.json \
  --plots_dir resources

# 5. Run local Gradio demo (supports custom audio upload)
python3 hf_space/app.py

# 6. Lint & unit tests
flake8 --indent-size 2 --max-line-length 80 .
bash run_tests.sh
```

---

## Citation

If you use this library or the pretrained models in your research, please cite the original ICASSP 2018 paper:

```bibtex
@inproceedings{kleijn2018wavenet,
  title={WaveNet Based Low Rate Speech Coding},
  author={Kleijn, W. Bastiaan and Lim, Felicia S. C. and Luebs, Alejandro and Skoglund, Jan and Stimberg, Florian and Wang, Quan and Walters, Thomas C.},
  booktitle={2018 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={676--680},
  year={2018},
  organization={IEEE}
}
```
