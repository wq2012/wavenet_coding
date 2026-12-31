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
- codec2
- bandwidth-extension
- icassp2018
- safetensors
- gguf
- tflite
datasets:
- librispeech_asr
- vctk
---

# WaveNet Parametric 2.4 kb/s Speech Coder — Speaker-Disjoint (`W_wo`, ICASSP 2018, v0.3.0)

**This is not an officially supported Google product.**

> *This model repository is an open-source reproduction of **W. Bastiaan Kleijn, Felicia S. C. Lim, Alejandro Luebs, Jan Skoglund, Florian Stimberg, Quan Wang, and Thomas C. Walters, "WaveNet Based Low Rate Speech Coding," ICASSP 2018 ([arXiv:1712.01120](https://arxiv.org/abs/1712.01120))**, created after the original publication using open-source frameworks and public datasets. The original paper was conducted using Google's internal codebase and infrastructure, not this library.*

- **GitHub Repository**: [wq2012/wavenet_coding](https://github.com/wq2012/wavenet_coding)
- **PyPI Package**: [`wavenet-coding`](https://pypi.org/project/wavenet-coding/)
- **Hugging Face Collection**: [wq2012/wavenet-coding](https://huggingface.co/collections/wq2012/wavenet-coding)
- **Interactive Demo Space**: [wq2012/wavenet-coding-demo](https://huggingface.co/spaces/wq2012/wavenet-coding-demo)

## Model Summary

Speaker-independent (`W_wo`) 2.40 kb/s Codec 2 conditioned Parametric WaveNet speech coder (Sections 2.4, 3.3, & 3.4):
- **Bitstream**: Exact **48 bits / 20 ms** (`6 bytes / 20 ms = 2400.0 bps`: 32 bits differential 10th-order LSF, 7 bits log F0, 5 bits frame energy, 4 bits voicing + 32-bit stream header).
- **Architecture**: `3` blocks × `10` dilated causal gated residual layers (`30` layers total, dilations `1..512`, receptive field `3,071` samples / `191.9 ms`, `Embedding(256, 64)`, 3-tap conditioning encoder `16 → 64`, `64` residual/dilation channels, `128` skip channels, **`1,192,512` parameters** across `367` tensors, **`100.0%` non-zero finite weights**).
- **Synthesis**: Genuine sample-by-sample causal autoregressive 16 kHz synthesis performing implicit 8 kHz → 16 kHz bandwidth extension purely from the 48-bit/20 ms bitstream.

### Exported Files Included

1. `model.safetensors` (`4,801,616` bytes): SafeTensors FP32 weights.
2. `config.json`: Complete architecture specification (`mode="parametric"`, `speaker_overlapping=False`).
3. `saved_model/`: TensorFlow 2 SavedModel with serving signatures.
4. `model_fp32.tflite` (`5,017,028` bytes) & `model_int8.tflite` (`1,652,192` bytes): Verified TFLite flatbuffers.
5. `model_f16.gguf` (`2,406,816` bytes) & `model_q4_k_m.gguf` (`712,544` bytes): Verified GGUF v3 binaries (`367` tensors, spec-compliant `ggml block_q4_K`).
6. `training_metadata.json` & `evaluation_metrics.json`: Full training curve and 192-utterance LibriSpeech + VCTK evaluation metrics.

## Training Configuration

- **Training Corpus**: `194` strictly speaker-disjoint speakers (`6,008` utterances, `6.44` hours) from LibriSpeech `train-clean-100` + CSTR VCTK (`0` overlap with held-out evaluation speakers).
- **Optimization**: `45,000` steps, batch size `32` × `4,800` samples (`300 ms`), Adam with cosine decay (`1e-3 → 5e-5`), gradient clipping `1.0`, EMA `0.999`.
- **Held-Out Cross-Entropy Progression**: Initial `8.2242` bits/sample → Final **`3.7783`** bits/sample (LibriSpeech 96 utts) / **`3.1234`** bits/sample (VCTK 96 utts).

## Evaluation Results (192 Held-Out Utterances Across 32 Unseen Speakers)

| Dataset | Codec | Bitrate (kb/s) | MCD (dB) ↓ | LSD (dB) ↓ | STOI ↑ | F0 RMSE (Hz) ↓ | 4–8 kHz Energy (%) | Conditional R (b/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech (96 utts)** | **WaveNet `W_wo` (this model)** | **2.40** | **5.662** | **6.664** | **0.8233** | **36.60** | **3.40%** | **3.8009** |
| **LibriSpeech (96 utts)** | WaveNet `W_w` (speaker-overlapping) | 2.40 | 5.564 | 6.592 | 0.8312 | 38.45 | 1.99% | 3.7762 |
| **LibriSpeech (96 utts)** | `libcodec2` 2400 baseline | 2.40 | 8.570 | 8.065 | 0.8563 | 40.05 | 0.01% | — |
| **LibriSpeech (96 utts)** | `MELP` 2400 baseline | 2.40 | 8.321 | 7.981 | 0.7944 | 41.12 | 0.07% | — |
| **LibriSpeech (96 utts)** | `libspeex` 2150 baseline | 2.15 | 8.157 | 7.983 | 0.7935 | 42.91 | 0.09% | — |
| **VCTK (96 utts)** | **WaveNet `W_wo` (this model)** | **2.40** | **5.117** | **5.950** | **0.8490** | **29.80** | **0.59%** | **3.1952** |
| **VCTK (96 utts)** | WaveNet `W_w` (speaker-overlapping) | 2.40 | 5.098 | 5.987 | 0.8527 | 30.49 | 0.82% | 3.1809 |
| **VCTK (96 utts)** | `libcodec2` 2400 baseline | 2.40 | 8.472 | 7.518 | 0.8646 | 44.70 | 0.00% | — |
| **VCTK (96 utts)** | `MELP` 2400 baseline | 2.40 | 8.729 | 7.876 | 0.7763 | 35.52 | 0.01% | — |
| **VCTK (96 utts)** | `libspeex` 2150 baseline | 2.15 | 8.062 | 7.525 | 0.8050 | 43.40 | 0.01% | — |

## Usage Example

```python
import soundfile as sf
from huggingface_hub import snapshot_download
from wavenet_coding import dataset, inference

model_dir = snapshot_download(
    "wq2012/wavenet-parametric-2400-speaker-independent"
)
codec = inference.WaveNetParametricCodec.from_pretrained(model_dir)

wav = dataset.load_audio_16k("input.wav")
enc = codec.encode(wav)
dec = codec.decode_bitstream(enc["bitstream"], temperature=0.85)
sf.write("decoded_w_wo_2400.wav", dec["reconstructed_waveform"], 16000)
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
