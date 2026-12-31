---
language:
- en
license: apache-2.0
library_name: tensorflow
tags:
- audio
- speaker-verification
- ge2e
- speech-coding
- wavenet
- icassp2018
- safetensors
- gguf
- tflite
datasets:
- librispeech_asr
- vctk
---

# GE2E Speaker Verifier — 2.4 kb/s Coded Speech Domain (`V_coded`, ICASSP 2018, v0.3.0)

**This is not an officially supported Google product.**

> *This model repository is an open-source reproduction of the Section 3.4 coded-speech speaker verifier from **W. Bastiaan Kleijn, Felicia S. C. Lim, Alejandro Luebs, Jan Skoglund, Florian Stimberg, Quan Wang, and Thomas C. Walters, "WaveNet Based Low Rate Speech Coding," ICASSP 2018 ([arXiv:1712.01120](https://arxiv.org/abs/1712.01120))**, trained with Generalized End-to-End (`GE2E`) loss (Wan et al., ICASSP 2018, [arXiv:1710.10467](https://arxiv.org/abs/1710.10467)). The original paper was conducted using Google's internal codebase and infrastructure, not this library.*

- **GitHub Repository**: [wq2012/wavenet_coding](https://github.com/wq2012/wavenet_coding)
- **PyPI Package**: [`wavenet-coding`](https://pypi.org/project/wavenet-coding/)
- **Hugging Face Collection**: [wq2012/wavenet-coding](https://huggingface.co/collections/wq2012/wavenet-coding)
- **Interactive Demo Space**: [wq2012/wavenet-coding-demo](https://huggingface.co/spaces/wq2012/wavenet-coding-demo)

## Model Summary

3-layer Projected-LSTM (`LSTMP`) speaker embedding model trained strictly on **speaker-disjoint** 2.40 kb/s Parametric WaveNet (`W_wo`) autoregressively synthesized speech (`0` overlap with evaluation speakers):
- **Input**: Sequential 40-channel log-Mel filterbank features (`25 ms` Hamming window, `10 ms` hop, `80–7600 Hz`, per-utterance CMVN).
- **Architecture**: `3` layers of `LSTM(128) → Dense(64)` (`tanh` projection on layers 0–1, linear on layer 2) + temporal mean pooling + L2 normalization (**`308,928` parameters** across `15` tensors, **`100.0%` non-zero finite weights**).

### Exported Files Included

1. `model.safetensors` (`1,237,024` bytes): SafeTensors FP32 weights.
2. `config.json`: Complete verifier architecture specification.
3. `saved_model/`: TensorFlow 2 SavedModel with serving signatures.
4. `model_fp32.tflite` (`1,553,392` bytes) & `model_int8.tflite` (`672,144` bytes): Verified TFLite flatbuffers.
5. `model_f16.gguf` (`618,848` bytes) & `model_q4_k_m.gguf` (`177,248` bytes): Verified GGUF v3 binaries (`15` tensors, spec-compliant `ggml block_q4_K`).
6. `training_metadata.json` & `evaluation_metrics.json`: Full GE2E training progression and unseen-speaker EER evaluation metrics.

## Training Configuration

- **Training Corpus**: `194` strictly speaker-disjoint speakers (`1,940` utterances = `10` per speaker, synthesized autoregressively at 16 kHz by speaker-independent `W_wo` from 48-bit/20 ms Codec 2 parameters; `0` overlap with evaluation speakers).
- **Optimization**: `3,000` GE2E steps (`32` speakers × `6` utterances/step, `160`-frame crops), AdamW (`1.5e-3 → 5e-5`, weight decay `1e-4`, EMA `0.995`).
- **Training Loss**: Initial `3.6825` → Final **`0.0095`**.

## Unseen-Speaker Verification Results (32 Strictly Held-Out Speakers, 192 Utterances)

Each corpus evaluates all `240` genuine pairs and `4,320` impostor pairs with 95% bootstrap confidence intervals (`1.6 s` single-crop protocol). Reflecting domain adaptation to WaveNet-coded speech, `V_coded` achieves lower EER on `W_wo` 2.4 kb/s coded speech than on uncoded original 16 kHz speech, and outperforms `libcodec2` 2.4 kb/s by `-5.3 to -5.4 pp`:

| Corpus (`16` unseen speakers × `6` utts) | Original 16 kHz EER (%) | 8-bit μ-law EER (%) | WaveNet `W_w` 2.4k EER (%) | WaveNet `W_wo` 2.4k EER (%) | `libcodec2` 2.4k EER (%) | Cross-Utterance 3-AFC Triangle (`W_w` vs `W_wo`, chance `33.33%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech `test-clean`** | 39.98% [37.1, 43.3] | 37.97% [35.1, 41.2] | 37.84% [35.3, 40.7] | **37.07%** [34.4, 41.1] | 42.40% [37.6, 45.8] | 34.79% (ABX `W_w > W_wo`: 51.67%) |
| **CSTR VCTK** | 38.31% [35.4, 41.8] | 37.38% [35.1, 39.9] | 39.12% [35.9, 42.5] | **37.92%** [34.9, 41.3] | 43.34% [40.1, 46.0] | 32.55% (ABX `W_w > W_wo`: 47.92%) |

*(Using sliding-window embedding averaging across the full utterance reduces LibriSpeech unseen-speaker EER to `29.29%` on `W_wo`, `29.95%` on `W_w`, vs `32.40%` on original 16 kHz.)*

## Usage Example

```python
import numpy as np
from huggingface_hub import snapshot_download
from wavenet_coding import configs, dataset, export, model

model_dir = snapshot_download("wq2012/wavenet-speaker-verifier-coded")
cfg = configs.icassp2018_speaker_verifier_config(coded_speech=True)
verifier = model.build_speaker_verifier(cfg)
export.load_safetensors_into_model(verifier, f"{model_dir}/model.safetensors")

wav = dataset.load_audio_16k("coded_utterance.wav")
mel = dataset.extract_log_mel_features(wav, max_frames=160)[np.newaxis, :, :]
embedding = verifier(mel, training=False).numpy()[0]
print("L2-normalized 64-D d-vector norm:", float(np.linalg.norm(embedding)))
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
