---
language:
- en
license: apache-2.0
library_name: tensorflow
tags:
- audio
- speech-coding
- neural-audio-codec
- wavenet
- arithmetic-coding
- icassp2018
- safetensors
- gguf
- tflite
datasets:
- librispeech_asr
- vctk
---

# WaveNet Closed-Loop Waveform Speech Coder (`WW`, ICASSP 2018, v0.3.0)

**This is not an officially supported Google product.**

> *This model repository is an open-source reproduction of **W. Bastiaan Kleijn, Felicia S. C. Lim, Alejandro Luebs, Jan Skoglund, Florian Stimberg, Quan Wang, and Thomas C. Walters, "WaveNet Based Low Rate Speech Coding," ICASSP 2018 ([arXiv:1712.01120](https://arxiv.org/abs/1712.01120))**, created after the original publication using open-source frameworks and public datasets. The original paper was conducted using Google's internal codebase and infrastructure, not this library.*

- **GitHub Repository**: [wq2012/wavenet_coding](https://github.com/wq2012/wavenet_coding)
- **PyPI Package**: [`wavenet-coding`](https://pypi.org/project/wavenet-coding/)
- **Hugging Face Collection**: [wq2012/wavenet-coding](https://huggingface.co/collections/wq2012/wavenet-coding)
- **Interactive Demo Space**: [wq2012/wavenet-coding-demo](https://huggingface.co/spaces/wq2012/wavenet-coding-demo)

## Model Summary

Unconditioned closed-loop autoregressive WaveNet speech coder (`WW`, Sections 2.3 & 3.2) predicting 256-level 8-bit μ-law categorical posteriors at 16 kHz:
- **Architecture**: `3` blocks × `10` dilated causal gated residual layers (`30` layers total, dilations `1..512`, receptive field `3,071` samples / `191.9 ms`, `Embedding(256, 64)`, `64` residual/dilation channels, `128` skip channels, **`939,776` parameters** across `245` tensors, **`100.0%` non-zero finite weights**).
- **Lossless Coding**: Paired with a bit-exact 32-bit integer streaming arithmetic coder executing the deterministic `IncrementalWaveNetEngine` at both sender and receiver (`encode_bitstream` → `decode_bitstream`).

### Exported Files Included

1. `model.safetensors` (`3,780,288` bytes): SafeTensors FP32 weights.
2. `config.json`: Complete architecture specification (`mode="waveform"`, `use_conditioning=False`).
3. `saved_model/`: TensorFlow 2 SavedModel with serving signatures.
4. `model_fp32.tflite` (`3,962,320` bytes) & `model_int8.tflite` (`1,295,752` bytes): Verified TFLite flatbuffers.
5. `model_f16.gguf` (`1,894,208` bytes) & `model_q4_k_m.gguf` (`557,632` bytes): Verified GGUF v3 binaries (`245` tensors, spec-compliant `ggml block_q4_K`).
6. `training_metadata.json` & `evaluation_metrics.json`: Full training curve and 192-utterance LibriSpeech + VCTK evaluation metrics.

## Training Configuration

- **Training Corpus**: `194` strictly speaker-disjoint speakers (`6,008` utterances, `6.44` hours) from LibriSpeech `train-clean-100` + CSTR VCTK (`0` overlap with evaluation speakers).
- **Optimization**: `30,000` steps, batch size `32` × `4,800` samples (`300 ms`), Adam with cosine decay (`1e-3 → 5e-5`), gradient clipping `1.0`, EMA `0.999`.
- **Held-Out Cross-Entropy Progression**: Initial `8.0364` bits/sample → Final **`3.9151`** bits/sample (LibriSpeech 96 utts) / **`3.2329`** bits/sample (VCTK 96 utts).

## Evaluation Results (192 Held-Out Utterances Across 32 Speakers)

| Dataset / Split | Mean Entropy H̄ (bits/sample) | Cross-Entropy R (bits/sample) | Raw Arithmetic Bitrate (kb/s) | Active Arithmetic Bitrate (kb/s) | PESQ-WB ↑ | STOI ↑ | MCD (dB) ↓ | Lossless Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper Reported (WSJ0, Sec. 3.2, conditioned WW)** | 2.61 | 2.62 | — | ~42.0 | — | — | — | — |
| **LibriSpeech `test-clean` (96 utts, 16 spks)** | **3.9322** | **3.9552** | **62.04** | **63.33** | **4.290** | **0.9992** | **0.319** | **100.0% (96/96)** |
| **CSTR VCTK (96 utts, 16 spks)** | **3.3212** | **3.3210** | **52.21** | **53.19** | **3.957** | **0.9989** | **0.450** | **100.0% (96/96)** |

### Sibling Models in `wq2012/wavenet-coding`

| Model | Role | Held-Out LibriSpeech / VCTK Metric |
| :--- | :--- | :--- |
| **[`wq2012/wavenet-waveform-coder`](https://huggingface.co/wq2012/wavenet-waveform-coder)** (this repo) | Closed-loop lossless waveform coder (`WW`) | `62.04` / `52.21 kb/s` (`100%` lossless) |
| [`wq2012/wavenet-parametric-2400-speaker-independent`](https://huggingface.co/wq2012/wavenet-parametric-2400-speaker-independent) | 2.40 kb/s speaker-disjoint WaveNet (`W_wo`) | MCD `5.662` / `5.117 dB`, `R = 3.8009` / `3.1952` b/s |
| [`wq2012/wavenet-parametric-2400-speaker-overlapping`](https://huggingface.co/wq2012/wavenet-parametric-2400-speaker-overlapping) | 2.40 kb/s speaker-overlapping WaveNet (`W_w`) | MCD `5.564` / `5.098 dB`, `R = 3.7762` / `3.1809` b/s |
| [`wq2012/wavenet-speaker-verifier-mulaw`](https://huggingface.co/wq2012/wavenet-speaker-verifier-mulaw) | 3-layer LSTMP GE2E verifier (`V_mulaw`) | Unseen μ-law EER `23.90%` / `20.82%` |
| [`wq2012/wavenet-speaker-verifier-coded`](https://huggingface.co/wq2012/wavenet-speaker-verifier-coded) | 3-layer LSTMP GE2E verifier (`V_coded`) | Unseen `W_wo` EER `37.07%` / `37.92%` |

## Usage Example

```python
import numpy as np
from huggingface_hub import snapshot_download
from wavenet_coding import inference

model_dir = snapshot_download("wq2012/wavenet-waveform-coder")
codec = inference.WaveNetWaveformCodec.from_pretrained(model_dir)

t = np.linspace(0.0, 0.1, 1600, endpoint=False, dtype=np.float32)
waveform_16k = 0.12 * np.sin(2.0 * np.pi * 180.0 * t)
bitstream = codec.encode_bitstream(waveform_16k)
decoded = codec.decode_bitstream(bitstream)
print("Bitstream bytes:", len(bitstream))
print("Decoded samples:", decoded["num_samples"])
```

## Citation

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
