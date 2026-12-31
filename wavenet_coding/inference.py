# Copyright 2026 The wavenet_coding Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end inference pipelines for WaveNet Waveform and Parametric Coding.

Provides high-level encoder/decoder classes for:
  1. `WaveNetWaveformCodec` (`WW`, Section 2.3): Closed-loop mu-law waveform
     coder with lossless arithmetic coding of `n_i = Q(x_i)` using the WaveNet
     conditional probability distribution `q^{(i)}`, including standalone
     `.bin` bitstream decoding at the receiver via `IncrementalWaveNetEngine`.
  2. `WaveNetParametricCodec` (`WP` / `W_wo` / `W_w`, Section 2.4): Exact
     2.4 kb/s (48 bits/20 ms) Codec 2 parametric encoder paired with genuine
     sample-by-sample autoregressive 16 kHz WaveNet generation performing
     implicit 8 kHz -> 16 kHz bandwidth extension.
  3. `HybridModeSwitchingCodec` (Section 2.4): Likelihood-guided frame-level
     switching between parametric coding and closed-loop waveform coding.
"""

import json
import os
import struct
from typing import Any, Dict, List, Optional
import numpy as np

from wavenet_coding import codec2
from wavenet_coding import configs
from wavenet_coding import entropy_coding
from wavenet_coding import export
from wavenet_coding import model as model_lib


class WaveNetWaveformCodec:
  """Closed-loop WaveNet Waveform Coder (`WW`, Section 2.3 of the paper)."""

  def __init__(
      self,
      config: Optional[configs.WaveNetCoderConfig] = None,
      keras_model: Optional[Any] = None,
  ) -> None:
    self.config = config or configs.icassp2018_waveform_config()
    self.model = keras_model or model_lib.build_wavenet_coder(self.config)
    self._refresh_engine()

  def _refresh_engine(self) -> None:
    weights = model_lib.extract_model_weights_dict(self.model)
    self.engine = model_lib.IncrementalWaveNetEngine(self.config, weights)

  @classmethod
  def from_pretrained(cls, model_dir: str) -> "WaveNetWaveformCodec":
    """Loads a pretrained `WaveNetWaveformCodec` from a directory."""
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
      cfg_dict = json.load(f)
    cfg = configs.WaveNetCoderConfig.from_dict(cfg_dict)
    keras_model = model_lib.build_wavenet_coder(cfg)
    st_path = os.path.join(model_dir, "model.safetensors")
    export.load_safetensors_into_model(keras_model, st_path)
    return cls(config=cfg, keras_model=keras_model)

  def _compute_teacher_forced_probs(
      self, quant_indices: np.ndarray
  ) -> np.ndarray:
    """Computes causal `q^{(i)}` probabilities across a mu-law sequence."""
    prev_indices = model_lib.shift_right_causal_indices(quant_indices)
    logits = self.model(
        prev_indices.reshape(1, -1).astype(np.int32), training=False
    ).numpy()[0]
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits)
    return (
        exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    ).astype(np.float32)

  def _compute_engine_probs(
      self, quant_indices: np.ndarray
  ) -> np.ndarray:
    """Computes deterministic causal `q^{(i)}` using `IncrementalWaveNetEngine`.

    Running the exact same incremental engine at both encoder and receiver
    eliminates floating-point contraction differences between TensorFlow
    Conv1D and NumPy matmul that can otherwise shift quantized CDF boundaries
    in deep (30-layer) neural arithmetic coding.
    """
    self._refresh_engine()
    self.engine.reset_state()
    num_samples = int(quant_indices.size)
    probs = np.zeros(
        (num_samples, self.config.quantization_channels), dtype=np.float32
    )
    prev_idx = model_lib.MULAW_ZERO_BIN
    for i in range(num_samples):
      probs[i] = self.engine.step(prev_idx, None)
      prev_idx = int(quant_indices[i])
    return probs

  def encode_bitstream(self, waveform_16k: np.ndarray) -> bytes:
    """Losslessly encodes 16 kHz 8-bit mu-law speech to a standalone stream."""
    wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    quant_indices = codec2.mulaw_quantize(
        wav, self.config.quantization_channels - 1
    )
    probs = self._compute_engine_probs(quant_indices)
    payload, _ = entropy_coding.arithmetic_encode_sequence(
        quant_indices, probs
    )
    return struct.pack("<I", int(quant_indices.size)) + payload

  def decode_bitstream(self, bitstream: bytes) -> Dict[str, Any]:
    """Decodes a standalone closed-loop waveform `.bin` file at the receiver.

    Steps the incremental WaveNet and the streaming arithmetic decoder in
    lockstep without any access to encoder-side probabilities.
    """
    if len(bitstream) < 5:
      raise ValueError("Invalid waveform bitstream: fewer than 5 bytes.")
    num_samples = int(struct.unpack("<I", bitstream[:4])[0])
    payload = bitstream[4:]
    self._refresh_engine()
    self.engine.reset_state()
    decoder = entropy_coding.StreamingArithmeticDecoder(payload)

    decoded_indices = np.zeros(num_samples, dtype=np.int32)
    prev_idx = model_lib.MULAW_ZERO_BIN
    for i in range(num_samples):
      probs_i = self.engine.step(prev_idx, None)
      sym = decoder.decode_step(probs_i)
      decoded_indices[i] = sym
      prev_idx = sym

    decoded_wav = codec2.mulaw_dequantize(
        decoded_indices, self.config.quantization_channels - 1
    )
    return {
        "reconstructed_waveform": decoded_wav,
        "quantized_indices": decoded_indices,
        "num_samples": num_samples,
    }

  def encode_and_decode(
      self,
      waveform_16k: np.ndarray,
      run_arithmetic_coder: bool = True,
  ) -> Dict[str, Any]:
    """Encodes a 16 kHz waveform with closed-loop WaveNet and decodes it."""
    wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    quant_indices = codec2.mulaw_quantize(
        wav, self.config.quantization_channels - 1
    )
    reconstructed = codec2.mulaw_dequantize(
        quant_indices, self.config.quantization_channels - 1
    )
    probs = self._compute_teacher_forced_probs(quant_indices)

    rate_metrics = entropy_coding.compute_rate_metrics(
        target_indices=quant_indices,
        probabilities=probs,
        waveform=reconstructed,
        sample_rate=self.config.sample_rate,
    )
    inst_entropy = entropy_coding.compute_instantaneous_entropy_bits(probs)

    result: Dict[str, Any] = {
        "reconstructed_waveform": reconstructed,
        "quantized_indices": quant_indices,
        "probabilities": probs,
        "instantaneous_entropy_bits": inst_entropy,
        "rate_metrics": rate_metrics,
    }

    if run_arithmetic_coder:
      payload, num_bits = entropy_coding.arithmetic_encode_sequence(
          quant_indices, probs
      )
      decoded_indices = entropy_coding.arithmetic_decode_sequence(
          payload, probs
      )
      decoded_wav = codec2.mulaw_dequantize(
          decoded_indices, self.config.quantization_channels - 1
      )
      exact_match = bool(np.array_equal(quant_indices, decoded_indices))
      active_mask = entropy_coding.compute_non_silent_mask(reconstructed)
      active_ratio = float(np.mean(active_mask)) if active_mask.size else 1.0
      raw_bps = float(num_bits) / max(float(quant_indices.size), 1.0)
      raw_kbps = raw_bps * float(self.config.sample_rate) / 1000.0
      if np.any(active_mask):
        _, active_bits = entropy_coding.arithmetic_encode_sequence(
            quant_indices[active_mask], probs[active_mask]
        )
        active_bps = float(active_bits) / float(np.sum(active_mask))
        active_kbps = active_bps * float(self.config.sample_rate) / 1000.0
      else:
        active_kbps = raw_kbps
      result["bitstream"] = struct.pack("<I", int(quant_indices.size)) + payload
      result["arithmetic_num_bits"] = int(num_bits)
      result["arithmetic_bits_per_sample_raw"] = raw_bps
      result["arithmetic_kbps_raw"] = raw_kbps
      result["arithmetic_kbps_active"] = active_kbps
      result["active_speech_ratio"] = active_ratio
      result["lossless_exact_match"] = exact_match
      result["reconstructed_waveform"] = decoded_wav

    return result


class WaveNetParametricCodec:
  """2.4 kb/s Codec 2 Conditioned Parametric WaveNet Coder (`WP`, Sec. 2.4)."""

  def __init__(
      self,
      config: Optional[configs.WaveNetCoderConfig] = None,
      keras_model: Optional[Any] = None,
  ) -> None:
    self.config = config or configs.icassp2018_parametric_config()
    self.model = keras_model or model_lib.build_wavenet_coder(self.config)
    self.codec2_coder = codec2.Codec2ParametricCoder(
        sample_rate_16k=self.config.sample_rate
    )
    self._refresh_engine()

  def _refresh_engine(self) -> None:
    weights = model_lib.extract_model_weights_dict(self.model)
    self.engine = model_lib.IncrementalWaveNetEngine(self.config, weights)

  @classmethod
  def from_pretrained(cls, model_dir: str) -> "WaveNetParametricCodec":
    """Loads a pretrained `WaveNetParametricCodec` from a directory."""
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
      cfg_dict = json.load(f)
    cfg = configs.WaveNetCoderConfig.from_dict(cfg_dict)
    keras_model = model_lib.build_wavenet_coder(cfg)
    st_path = os.path.join(model_dir, "model.safetensors")
    export.load_safetensors_into_model(keras_model, st_path)
    return cls(config=cfg, keras_model=keras_model)

  def encode(self, waveform_16k: np.ndarray) -> Dict[str, Any]:
    """Encodes 16 kHz speech into an exact 2.4 kb/s (48 bits/20 ms) stream."""
    bitstream = self.codec2_coder.encode_bitstream(waveform_16k)
    frames, conditioning = self.codec2_coder.decode_bitstream_to_conditioning(
        bitstream
    )
    payload_bits = (len(bitstream) - codec2.STREAM_HEADER_BYTES) * 8
    dur_sec = max(float(conditioning.shape[0]) / float(self.config.sample_rate),
                  1e-6)
    return {
        "bitstream": bitstream,
        "frames": frames,
        "conditioning": conditioning,
        "bitrate_bps": float(payload_bits) / dur_sec,
        "bitrate_kbps": 2.4,
        "num_frames": len(frames),
    }

  def decode_bitstream(
      self,
      bitstream: bytes,
      temperature: float = 0.85,
      seed: int = 42,
  ) -> Dict[str, Any]:
    """Decodes a 48-bit/20 ms byte stream into 16 kHz wideband speech."""
    frames, conditioning = self.codec2_coder.decode_bitstream_to_conditioning(
        bitstream
    )
    return self.decode(
        frames, conditioning, temperature=temperature, seed=seed
    )

  def decode(
      self,
      frames: List[codec2.Codec2FrameParams],
      conditioning: np.ndarray,
      temperature: float = 0.85,
      seed: int = 42,
  ) -> Dict[str, Any]:
    """Autoregressively synthesizes 16 kHz speech from 2.4 kb/s parameters.

    Runs genuine sample-by-sample causal WaveNet synthesis:
      n_i ~ q^{(i)}(. | n_0, ..., n_{i-1}; theta_i),   x_hat_i = Z(n_i)
    with zero access to any reference waveform or DSP post-filtering.
    """
    del frames
    self._refresh_engine()
    wideband, probs = self.engine.synthesize_parametric(
        conditioning=conditioning,
        temperature=temperature,
        seed=seed,
    )
    return {
        "reconstructed_waveform": wideband,
        "probabilities": probs,
    }

  def decode_batch(
      self,
      conditioning_list: List[np.ndarray],
      temperature: float = 0.85,
      seed: int = 42,
  ) -> List[np.ndarray]:
    """Batched sample-by-sample autoregressive WaveNet synthesis."""
    if not conditioning_list:
      return []
    self._refresh_engine()
    max_len = max(int(c.shape[0]) for c in conditioning_list)
    cond_dim = int(conditioning_list[0].shape[1])
    padded = np.zeros(
        (len(conditioning_list), max_len, cond_dim), dtype=np.float32
    )
    lengths: List[int] = []
    for idx, c in enumerate(conditioning_list):
      lengths.append(int(c.shape[0]))
      padded[idx, :c.shape[0]] = c
    wavs, _ = self.engine.synthesize_parametric_batch(
        padded, temperature=temperature, seed=seed
    )
    return [wavs[i, :lengths[i]].copy() for i in range(len(lengths))]

  def compute_conditional_rates(
      self,
      waveform_16k: np.ndarray,
      conditioning: np.ndarray,
  ) -> Dict[str, Any]:
    """Evaluates teacher-forced conditional entropy H_bar and code rate R."""
    num_samples = int(conditioning.shape[0])
    wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)[:num_samples]
    quant_target = codec2.mulaw_quantize(
        wav, self.config.quantization_channels - 1
    )
    prev_target = model_lib.shift_right_causal_indices(quant_target)
    tf_logits = self.model(
        [
            prev_target.reshape(1, -1).astype(np.int32),
            conditioning[:num_samples].reshape(1, num_samples, -1).astype(
                np.float32
            ),
        ],
        training=False,
    ).numpy()[0]
    shifted = tf_logits - np.max(tf_logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    tf_probs = (
        exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    ).astype(np.float32)
    rate_metrics = entropy_coding.compute_rate_metrics(
        target_indices=quant_target,
        probabilities=tf_probs,
        waveform=wav,
        sample_rate=self.config.sample_rate,
    )
    return {"probabilities": tf_probs, "rate_metrics": rate_metrics}

  def encode_and_decode(
      self,
      waveform_16k: np.ndarray,
      temperature: float = 0.85,
      seed: int = 42,
  ) -> Dict[str, Any]:
    """Encodes 16 kHz speech at 2.4 kb/s and decodes autoregressively."""
    enc = self.encode(waveform_16k)
    dec = self.decode(
        enc["frames"],
        enc["conditioning"],
        temperature=temperature,
        seed=seed,
    )
    cond_rates = self.compute_conditional_rates(
        waveform_16k, enc["conditioning"]
    )
    return {
        "reconstructed_waveform": dec["reconstructed_waveform"],
        "probabilities": cond_rates["probabilities"],
        "generation_probabilities": dec["probabilities"],
        "conditioning": enc["conditioning"],
        "frames": enc["frames"],
        "bitstream": enc["bitstream"],
        "bitrate_kbps": 2.4,
        "conditional_rate_metrics": cond_rates["rate_metrics"],
    }


class HybridModeSwitchingCodec:
  """Likelihood-guided hybrid waveform/parametric coder (Section 2.4)."""

  def __init__(
      self,
      waveform_codec: Optional[WaveNetWaveformCodec] = None,
      parametric_codec: Optional[WaveNetParametricCodec] = None,
      frame_samples: int = 320,
      log_likelihood_threshold_nats: float = 0.25,
  ) -> None:
    self.waveform_codec = waveform_codec or WaveNetWaveformCodec()
    self.parametric_codec = parametric_codec or WaveNetParametricCodec()
    self.frame_samples = frame_samples
    self.threshold_nats = log_likelihood_threshold_nats

  def encode_and_decode(
      self,
      waveform_16k: np.ndarray,
      temperature: float = 0.85,
      seed: int = 42,
      ww_out: Optional[Dict[str, Any]] = None,
      wp_out: Optional[Dict[str, Any]] = None,
  ) -> Dict[str, Any]:
    """Encodes and decodes speech by switching per 20 ms frame (Section 2.4)."""
    wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    num_frames = max(1, wav.size // self.frame_samples)
    total_samples = num_frames * self.frame_samples
    wav = wav[:total_samples]

    if ww_out is None:
      ww_out = self.waveform_codec.encode_and_decode(
          wav, run_arithmetic_coder=True
      )
    if wp_out is None:
      wp_out = self.parametric_codec.encode_and_decode(
          wav, temperature=temperature, seed=seed
      )

    ww_probs = ww_out["probabilities"][:total_samples]
    wp_probs = wp_out["probabilities"][:total_samples]
    ww_rec = ww_out["reconstructed_waveform"][:total_samples]
    wp_rec = wp_out["reconstructed_waveform"][:total_samples]
    ww_q = ww_out["quantized_indices"][:total_samples]

    sample_mask = entropy_coding.compute_mode_switch_mask(
        parametric_probs=wp_probs,
        waveform_probs=ww_probs,
        frame_size=self.frame_samples,
        entropy_diff_threshold=(
            self.threshold_nats / float(np.log(2.0))
        ),
    )
    active_mask = entropy_coding.compute_non_silent_mask(
        wav, frame_size=self.frame_samples
    )
    use_waveform = sample_mask & active_mask
    frame_modes = use_waveform[::self.frame_samples]

    reconstructed = np.where(
        use_waveform,
        ww_rec,
        wp_rec,
    ).astype(np.float32)

    # Exact hybrid bitrate: 1-bit mode flag per 20 ms frame + arithmetic bits
    # on WW frames + 48 bits per 20 ms on WP frames.
    n_ww_frames = int(np.sum(frame_modes))
    n_wp_frames = int(num_frames - n_ww_frames)
    if np.any(use_waveform):
      _, ww_bits = entropy_coding.arithmetic_encode_sequence(
          ww_q[use_waveform],
          ww_probs[use_waveform],
      )
    else:
      ww_bits = 0
    wp_bits = n_wp_frames * codec2.BITS_PER_20MS_BLOCK
    header_bits = num_frames
    total_bits = int(header_bits + ww_bits + wp_bits)
    duration_sec = float(total_samples) / float(
        self.waveform_codec.config.sample_rate
    )
    effective_kbps = float(total_bits) / (1000.0 * max(duration_sec, 1e-6))

    return {
        "reconstructed_waveform": reconstructed,
        "frame_modes": frame_modes,
        "waveform_mode_fraction": float(np.mean(frame_modes)),
        "waveform_frame_fraction": float(np.mean(frame_modes)),
        "waveform_frames": n_ww_frames,
        "parametric_frames": n_wp_frames,
        "total_bits": total_bits,
        "effective_bitrate_kbps": effective_kbps,
        "average_bitrate_kbps": effective_kbps,
    }
