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

"""WaveNet speech coder and GE2E speaker verification models (ICASSP 2018).

Implements:
1. Causal dilated WaveNet model (`build_wavenet_coder`) using a 256-bin mu-law
   embedding input (`Embedding(256, residual_channels)`) and gated dilated
   residual blocks (`z = tanh(W_f * x + V_f * theta) * sigmoid(W_g * x +
   V_g * theta)`), supporting both:
   - Unconditioned closed-loop WaveNet Waveform Coding (`WW`, Section 2.3).
   - 2.4 kb/s Codec 2 conditioned Parametric WaveNet Coding (`WP` / `W_wo` /
     `W_w`, Section 2.4).
2. Fast O(T) circular-buffer incremental WaveNet engine
   (`IncrementalWaveNetEngine`) supporting both single-utterance and batched
   autoregressive synthesis (`synthesize_parametric`,
   `synthesize_parametric_batch`) and standalone closed-loop arithmetic
   waveform decoding.
3. 3-layer Projected-LSTM (`LSTMP`) speaker verification embedding network
   (`build_speaker_verifier`, Section 3.4).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import tensorflow as tf

from wavenet_coding import codec2
from wavenet_coding import configs


MULAW_ZERO_BIN = 128


def shift_right_causal(
    waveform: np.ndarray,
    pad_value: float = 0.0,
) -> np.ndarray:
  """Shifts a waveform or index array right by 1 sample for causal prediction.

  At index `i`, the returned array contains `x_{i-1}` (with `x_{-1} =
  pad_value`), so a causal network whose receptive field at index `i` covers
  indices `<= i` depends strictly on past samples `x_0, ..., x_{i-1}`.

  Args:
    waveform: Float or int array of shape `(..., time)` or `(..., time, 1)`.
    pad_value: Fill value placed at time index 0 (use `128` for 8-bit mu-law
      quantization indices and `0.0` for float waveforms).

  Returns:
    Shifted array of the same shape and dtype with `pad_value` at index 0.
  """
  arr = np.asarray(waveform)
  shifted = np.full_like(arr, pad_value)
  if arr.ndim == 1:
    if arr.shape[0] > 1:
      shifted[1:] = arr[:-1]
    return shifted
  if arr.ndim == 2:
    if arr.shape[1] > 1:
      shifted[:, 1:] = arr[:, :-1]
    return shifted
  if arr.ndim == 3:
    if arr.shape[1] > 1:
      shifted[:, 1:, :] = arr[:, :-1, :]
    return shifted
  raise ValueError(f"Unsupported waveform rank: {arr.ndim}")


def shift_right_causal_indices(
    quant_indices: np.ndarray,
    zero_bin: int = MULAW_ZERO_BIN,
) -> np.ndarray:
  """Shifts 8-bit mu-law indices right by 1 sample, padding index 0 with 128."""
  arr = np.asarray(quant_indices, dtype=np.int32)
  return shift_right_causal(arr, pad_value=zero_bin).astype(np.int32)


def build_wavenet_coder(
    config: configs.WaveNetCoderConfig,
    sequence_length: Optional[int] = None,
) -> tf.keras.Model:
  """Builds the causal dilated WaveNet model for speech coding.

  All weights are standard randomly initialized trainable parameters (Glorot /
  He) learned purely via end-to-end backpropagation.

  Args:
    config: `WaveNetCoderConfig` specifying channels, dilations, and
      conditioning mode.
    sequence_length: Optional fixed sequence length (useful for static TFLite
      export). Defaults to `None` (dynamic sequence length).

  Returns:
    A `tf.keras.Model` mapping `prev_indices` (int32 `(batch, time)` in
    `[0, 255]`, and `conditioning` of shape `(batch, time, cond_dim)` if
    `config.use_conditioning` is True) to 256-way mu-law logits of shape
    `(batch, time, quantization_channels)`.
  """
  prev_indices = tf.keras.Input(
      shape=(sequence_length,),
      dtype=tf.int32,
      name="prev_indices",
  )

  cond_feat = None
  if config.use_conditioning:
    conditioning = tf.keras.Input(
        shape=(sequence_length, config.cond_dim),
        dtype=tf.float32,
        name="conditioning",
    )
    if config.cond_conv_channels > 0:
      cond_feat = tf.keras.layers.Conv1D(
          filters=config.cond_conv_channels,
          kernel_size=config.cond_conv_kernel_size,
          padding="causal",
          activation="relu",
          name="cond_conv",
      )(conditioning)
    else:
      cond_feat = conditioning

  embedded = tf.keras.layers.Embedding(
      input_dim=config.quantization_channels,
      output_dim=config.residual_channels,
      name="mulaw_embedding",
  )(prev_indices)

  h = tf.keras.layers.Conv1D(
      filters=config.residual_channels,
      kernel_size=config.filter_width,
      padding="causal",
      activation=None,
      name="causal_input_conv",
  )(embedded)

  skip_outputs: List[tf.Tensor] = []
  total_layers = config.total_layers

  for layer_idx in range(total_layers):
    dilation_rate = int(2 ** (layer_idx % config.layers_per_block))
    filt = tf.keras.layers.Conv1D(
        filters=config.dilation_channels,
        kernel_size=config.filter_width,
        dilation_rate=dilation_rate,
        padding="causal",
        activation=None,
        name=f"dilated_filter_{layer_idx}",
    )(h)
    gate = tf.keras.layers.Conv1D(
        filters=config.dilation_channels,
        kernel_size=config.filter_width,
        dilation_rate=dilation_rate,
        padding="causal",
        activation=None,
        name=f"dilated_gate_{layer_idx}",
    )(h)

    if config.use_conditioning and cond_feat is not None:
      cond_f = tf.keras.layers.Conv1D(
          filters=config.dilation_channels,
          kernel_size=1,
          padding="same",
          activation=None,
          name=f"cond_filter_{layer_idx}",
      )(cond_feat)
      cond_g = tf.keras.layers.Conv1D(
          filters=config.dilation_channels,
          kernel_size=1,
          padding="same",
          activation=None,
          name=f"cond_gate_{layer_idx}",
      )(cond_feat)
      filt = tf.keras.layers.Add(name=f"filt_add_{layer_idx}")([filt, cond_f])
      gate = tf.keras.layers.Add(name=f"gate_add_{layer_idx}")([gate, cond_g])

    filt_act = tf.keras.layers.Activation(
        "tanh", name=f"filt_tanh_{layer_idx}"
    )(filt)
    gate_act = tf.keras.layers.Activation(
        "sigmoid", name=f"gate_sigmoid_{layer_idx}"
    )(gate)
    gated = tf.keras.layers.Multiply(name=f"gated_mult_{layer_idx}")(
        [filt_act, gate_act]
    )

    skip_out = tf.keras.layers.Conv1D(
        filters=config.skip_channels,
        kernel_size=1,
        padding="same",
        activation=None,
        name=f"skip_out_{layer_idx}",
    )(gated)
    skip_outputs.append(skip_out)

    if layer_idx < total_layers - 1:
      res_out = tf.keras.layers.Conv1D(
          filters=config.residual_channels,
          kernel_size=1,
          padding="same",
          activation=None,
          name=f"res_out_{layer_idx}",
      )(gated)
      h = tf.keras.layers.Add(name=f"res_add_{layer_idx}")([h, res_out])

  if len(skip_outputs) == 1:
    skip_sum = skip_outputs[0]
  else:
    skip_sum = tf.keras.layers.Add(name="skip_sum")(skip_outputs)

  post = tf.keras.layers.Activation("relu", name="post_relu_1")(skip_sum)
  post = tf.keras.layers.Conv1D(
      filters=config.skip_channels,
      kernel_size=1,
      padding="same",
      activation="relu",
      name="post_conv_1",
  )(post)
  logits = tf.keras.layers.Conv1D(
      filters=config.quantization_channels,
      kernel_size=1,
      padding="same",
      activation=None,
      name="logits_conv",
  )(post)

  if config.use_conditioning:
    return tf.keras.Model(
        inputs=[prev_indices, conditioning],
        outputs=logits,
        name=f"wavenet_{config.mode}_coder",
    )
  return tf.keras.Model(
      inputs=prev_indices,
      outputs=logits,
      name=f"wavenet_{config.mode}_coder",
  )


def extract_model_weights_dict(model: tf.keras.Model) -> Dict[str, np.ndarray]:
  """Extracts all model layer weights as a clean dictionary of NumPy arrays."""
  weights_dict: Dict[str, np.ndarray] = {}
  for layer in model.layers:
    layer_weights = layer.get_weights()
    if not layer_weights:
      continue
    if len(layer_weights) == 1:
      weights_dict[f"{layer.name}.weight"] = np.asarray(
          layer_weights[0], dtype=np.float32
      )
    elif len(layer_weights) == 2:
      weights_dict[f"{layer.name}.kernel"] = np.asarray(
          layer_weights[0], dtype=np.float32
      )
      weights_dict[f"{layer.name}.bias"] = np.asarray(
          layer_weights[1], dtype=np.float32
      )
    else:
      for idx, w in enumerate(layer_weights):
        weights_dict[f"{layer.name}.weight_{idx}"] = np.asarray(
            w, dtype=np.float32
        )
  return weights_dict


def load_model_weights_dict(
    model: tf.keras.Model,
    weights_dict: Dict[str, np.ndarray],
) -> None:
  """Loads a dictionary of NumPy weights into a `tf.keras.Model`."""
  for layer in model.layers:
    existing = layer.get_weights()
    if not existing:
      continue
    single_key = f"{layer.name}.weight"
    kernel_key = f"{layer.name}.kernel"
    bias_key = f"{layer.name}.bias"
    if len(existing) == 1 and single_key in weights_dict:
      layer.set_weights([weights_dict[single_key]])
    elif (
        len(existing) == 2
        and kernel_key in weights_dict
        and bias_key in weights_dict
    ):
      layer.set_weights([weights_dict[kernel_key], weights_dict[bias_key]])
    else:
      loaded = []
      for idx in range(len(existing)):
        w_key = f"{layer.name}.weight_{idx}"
        if w_key in weights_dict:
          loaded.append(weights_dict[w_key])
      if len(loaded) == len(existing):
        layer.set_weights(loaded)


class IncrementalWaveNetEngine:
  """Fast O(T) circular-buffer WaveNet engine in pure NumPy.

  Matches `build_wavenet_coder` layer-for-layer to float32 precision while
  maintaining per-layer dilation queues for O(L) sample-by-sample causal
  autoregressive synthesis and standalone closed-loop arithmetic decoding.
  """

  def __init__(
      self,
      config: configs.WaveNetCoderConfig,
      weights: Dict[str, np.ndarray],
  ) -> None:
    self.config = config
    self.weights = weights
    self.num_layers = config.total_layers

    self.embed_table = weights["mulaw_embedding.weight"]  # (256, C_res)
    self.in_kernel = weights["causal_input_conv.kernel"]  # (K, C_res, C_res)
    self.in_bias = weights["causal_input_conv.bias"]  # (C_res,)

    self.use_cond = config.use_conditioning
    if self.use_cond and config.cond_conv_channels > 0:
      self.cond_conv_kernel = weights["cond_conv.kernel"]
      self.cond_conv_bias = weights["cond_conv.bias"]
    else:
      self.cond_conv_kernel = None
      self.cond_conv_bias = None

    self.dilations: List[int] = []
    self.fused_fg_prev: List[np.ndarray] = []
    self.fused_fg_curr: List[np.ndarray] = []
    self.fused_fg_bias: List[np.ndarray] = []
    self.fused_cond_fg_kernel: List[Optional[np.ndarray]] = []
    self.fused_cond_fg_bias: List[Optional[np.ndarray]] = []
    self.skip_kernels: List[np.ndarray] = []
    self.skip_biases: List[np.ndarray] = []
    self.res_kernels: List[Optional[np.ndarray]] = []
    self.res_biases: List[Optional[np.ndarray]] = []

    for k in range(self.num_layers):
      d = int(2 ** (k % config.layers_per_block))
      self.dilations.append(d)

      fk = weights[f"dilated_filter_{k}.kernel"]  # (2, C_res, C_dil)
      fb = weights[f"dilated_filter_{k}.bias"]
      gk = weights[f"dilated_gate_{k}.kernel"]  # (2, C_res, C_dil)
      gb = weights[f"dilated_gate_{k}.bias"]

      fg_k = np.concatenate([fk, gk], axis=-1)  # (2, C_res, 2*C_dil)
      fg_b = np.concatenate([fb, gb], axis=-1)  # (2*C_dil,)
      self.fused_fg_prev.append(fg_k[0])
      self.fused_fg_curr.append(fg_k[1])
      self.fused_fg_bias.append(fg_b)

      if self.use_cond:
        cfk = weights[f"cond_filter_{k}.kernel"][0]  # (C_cond, C_dil)
        cfb = weights[f"cond_filter_{k}.bias"]
        cgk = weights[f"cond_gate_{k}.kernel"][0]
        cgb = weights[f"cond_gate_{k}.bias"]
        self.fused_cond_fg_kernel.append(np.concatenate([cfk, cgk], axis=-1))
        self.fused_cond_fg_bias.append(np.concatenate([cfb, cgb], axis=-1))
      else:
        self.fused_cond_fg_kernel.append(None)
        self.fused_cond_fg_bias.append(None)

      self.skip_kernels.append(weights[f"skip_out_{k}.kernel"][0])
      self.skip_biases.append(weights[f"skip_out_{k}.bias"])
      if k < self.num_layers - 1:
        self.res_kernels.append(weights[f"res_out_{k}.kernel"][0])
        self.res_biases.append(weights[f"res_out_{k}.bias"])
      else:
        self.res_kernels.append(None)
        self.res_biases.append(None)

    self.post1_kernel = weights["post_conv_1.kernel"][0]
    self.post1_bias = weights["post_conv_1.bias"]
    self.logits_kernel = weights["logits_conv.kernel"][0]
    self.logits_bias = weights["logits_conv.bias"]

    self.reset_state()

  def reset_state(self) -> None:
    """Resets all causal convolution circular buffers to zero."""
    self.prev_embed = np.zeros(
        self.config.residual_channels, dtype=np.float32
    )
    self.layer_queues: List[np.ndarray] = []
    self.queue_ptrs: List[int] = []
    for d in self.dilations:
      self.layer_queues.append(
          np.zeros((d, self.config.residual_channels), dtype=np.float32)
      )
      self.queue_ptrs.append(0)

  def precompute_conditioning(
      self, conditioning: np.ndarray
  ) -> List[np.ndarray]:
    """Precomputes per-layer conditioning projections across all time steps."""
    cond = np.asarray(conditioning, dtype=np.float32)
    if self.cond_conv_kernel is not None:
      k_size = self.cond_conv_kernel.shape[0]
      padded = np.pad(cond, ((k_size - 1, 0), (0, 0)), mode="constant")
      out = np.zeros(
          (cond.shape[0], self.config.cond_conv_channels), dtype=np.float32
      )
      for tap in range(k_size):
        slice_t = padded[tap:tap + cond.shape[0]]
        out += slice_t @ self.cond_conv_kernel[tap]
      cond_feat = np.maximum(0.0, out + self.cond_conv_bias)
    else:
      cond_feat = cond

    layer_conds: List[np.ndarray] = []
    for k in range(self.num_layers):
      ck = self.fused_cond_fg_kernel[k]
      cb = self.fused_cond_fg_bias[k]
      assert ck is not None and cb is not None
      layer_conds.append(cond_feat @ ck + cb)
    return layer_conds

  def step(
      self,
      prev_index: int,
      step_layer_conds: Optional[List[np.ndarray]] = None,
  ) -> np.ndarray:
    """Computes the 256-way mu-law probability distribution for one step.

    Args:
      prev_index: Previous mu-law index `n_{i-1}` in `[0, 255]` (use `128` at
        index `i = 0`).
      step_layer_conds: Optional list of `num_layers` conditioning vectors of
        shape `(2 * C_dil,)` for the current time step `i`.

    Returns:
      1D float32 probability array `q^{(i)}` of shape `(256,)` summing to 1.
    """
    emb_curr = self.embed_table[int(prev_index)]
    h = (
        self.prev_embed @ self.in_kernel[0]
        + emb_curr @ self.in_kernel[1]
        + self.in_bias
    )
    self.prev_embed = emb_curr

    c_dil = self.config.dilation_channels
    skip_sum = np.zeros(self.config.skip_channels, dtype=np.float32)

    for k in range(self.num_layers):
      ptr = self.queue_ptrs[k]
      h_delayed = self.layer_queues[k][ptr].copy()
      self.layer_queues[k][ptr] = h
      self.queue_ptrs[k] = (ptr + 1) % self.dilations[k]

      fg = (
          h_delayed @ self.fused_fg_prev[k]
          + h @ self.fused_fg_curr[k]
          + self.fused_fg_bias[k]
      )
      if step_layer_conds is not None:
        fg = fg + step_layer_conds[k]

      filt = np.tanh(fg[:c_dil])
      gate = 1.0 / (1.0 + np.exp(-np.clip(fg[c_dil:], -30.0, 30.0)))
      z = filt * gate

      skip_sum = skip_sum + (z @ self.skip_kernels[k] + self.skip_biases[k])
      rk = self.res_kernels[k]
      rb = self.res_biases[k]
      if rk is not None and rb is not None:
        h = h + (z @ rk + rb)

    post = np.maximum(0.0, skip_sum)
    post = np.maximum(0.0, post @ self.post1_kernel + self.post1_bias)
    logits = post @ self.logits_kernel + self.logits_bias
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits)
    return probs.astype(np.float32)

  def forward_probabilities(
      self,
      prev_indices: np.ndarray,
      conditioning: Optional[np.ndarray] = None,
  ) -> np.ndarray:
    """Computes `q^{(0)}, ..., q^{(T-1)}` over a sequence of past indices."""
    self.reset_state()
    seq = np.asarray(prev_indices, dtype=np.int32).reshape(-1)
    num_steps = int(seq.shape[0])
    probs_seq = np.zeros(
        (num_steps, self.config.quantization_channels), dtype=np.float32
    )
    pre_cond = None
    if self.use_cond:
      if conditioning is None:
        raise ValueError("Conditioning is required for parametric WaveNet.")
      pre_cond = self.precompute_conditioning(conditioning)

    for i in range(num_steps):
      step_cond = (
          [pre_cond[k][i] for k in range(self.num_layers)]
          if pre_cond is not None
          else None
      )
      probs_seq[i] = self.step(int(seq[i]), step_cond)
    return probs_seq

  def synthesize_parametric(
      self,
      conditioning: np.ndarray,
      temperature: float = 0.85,
      seed: int = 42,
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Autoregressively synthesizes 16 kHz speech from Codec 2 conditioning."""
    wavs, probs = self.synthesize_parametric_batch(
        conditioning[np.newaxis, :, :],
        temperature=temperature,
        seed=seed,
    )
    return wavs[0], probs[0]

  def synthesize_parametric_batch(
      self,
      conditioning_batch: np.ndarray,
      temperature: float = 0.85,
      seed: int = 42,
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Batched O(T) autoregressive synthesis for high CPU throughput.

    Args:
      conditioning_batch: Float32 array of shape `(batch, time, cond_dim)`.
      temperature: Sampling temperature (`<= 1e-3` for greedy argmax, `(0, 1]`
        for temperature-scaled categorical sampling).
      seed: Random seed for reproducible synthesis.

    Returns:
      Tuple `(waveforms, probabilities)` of shapes `(batch, time)` and
      `(batch, time, 256)`.
    """
    cond_b = np.asarray(conditioning_batch, dtype=np.float32)
    batch_size, num_steps, _ = cond_b.shape
    rng = np.random.default_rng(seed)

    # Precompute conditioning across batch: list of L arrays (batch, T, 2*C_dil)
    if self.cond_conv_kernel is not None:
      k_size = self.cond_conv_kernel.shape[0]
      padded = np.pad(cond_b, ((0, 0), (k_size - 1, 0), (0, 0)))
      out = np.zeros(
          (batch_size, num_steps, self.config.cond_conv_channels),
          dtype=np.float32,
      )
      for tap in range(k_size):
        out += padded[:, tap:tap + num_steps, :] @ self.cond_conv_kernel[tap]
      cond_feat = np.maximum(0.0, out + self.cond_conv_bias)
    else:
      cond_feat = cond_b

    pre_cond: List[np.ndarray] = []
    for k in range(self.num_layers):
      ck = self.fused_cond_fg_kernel[k]
      cb = self.fused_cond_fg_bias[k]
      assert ck is not None and cb is not None
      pre_cond.append(cond_feat @ ck + cb)

    c_res = self.config.residual_channels
    c_dil = self.config.dilation_channels
    c_skip = self.config.skip_channels
    n_bins = self.config.quantization_channels

    prev_embed = np.zeros((batch_size, c_res), dtype=np.float32)
    queues = [
        np.zeros((d, batch_size, c_res), dtype=np.float32)
        for d in self.dilations
    ]
    ptrs = [0] * self.num_layers

    indices = np.zeros((batch_size, num_steps), dtype=np.int32)
    probs_seq = np.zeros((batch_size, num_steps, n_bins), dtype=np.float32)
    prev_idx = np.full((batch_size,), MULAW_ZERO_BIN, dtype=np.int32)

    for i in range(num_steps):
      emb_curr = self.embed_table[prev_idx]
      h = (
          prev_embed @ self.in_kernel[0]
          + emb_curr @ self.in_kernel[1]
          + self.in_bias
      )
      prev_embed = emb_curr

      skip_sum = np.zeros((batch_size, c_skip), dtype=np.float32)
      for k in range(self.num_layers):
        ptr = ptrs[k]
        h_delayed = queues[k][ptr].copy()
        queues[k][ptr] = h
        ptrs[k] = (ptr + 1) % self.dilations[k]

        fg = (
            h_delayed @ self.fused_fg_prev[k]
            + h @ self.fused_fg_curr[k]
            + self.fused_fg_bias[k]
            + pre_cond[k][:, i, :]
        )
        filt = np.tanh(fg[:, :c_dil])
        gate = 1.0 / (1.0 + np.exp(-np.clip(fg[:, c_dil:], -30.0, 30.0)))
        z = filt * gate

        skip_sum += z @ self.skip_kernels[k] + self.skip_biases[k]
        rk = self.res_kernels[k]
        rb = self.res_biases[k]
        if rk is not None and rb is not None:
          h = h + (z @ rk + rb)

      post = np.maximum(0.0, skip_sum)
      post = np.maximum(0.0, post @ self.post1_kernel + self.post1_bias)
      logits = post @ self.logits_kernel + self.logits_bias
      shifted = logits - np.max(logits, axis=-1, keepdims=True)
      exp_l = np.exp(shifted)
      probs = (exp_l / np.sum(exp_l, axis=-1, keepdims=True)).astype(np.float32)
      probs_seq[:, i, :] = probs

      if temperature <= 1e-3:
        sym = np.argmax(probs, axis=-1).astype(np.int32)
      else:
        scaled = logits / float(temperature)
        scaled -= np.max(scaled, axis=-1, keepdims=True)
        p_t = np.exp(scaled)
        p_t /= np.sum(p_t, axis=-1, keepdims=True)
        cdf = np.cumsum(p_t, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random(size=(batch_size, 1))
        sym = np.argmax(cdf >= u, axis=-1).astype(np.int32)

      indices[:, i] = sym
      prev_idx = sym

    waveforms = codec2.mulaw_dequantize(indices, n_bins - 1).astype(np.float32)
    return waveforms, probs_seq


def build_speaker_verifier(
    config: Optional[configs.SpeakerVerifierConfig] = None,
) -> tf.keras.Model:
  """Builds the 3-layer Projected-LSTM speaker verification network.

  Matches Section 3.4 of Kleijn et al. (ICASSP 2018) and Wan et al. (GE2E,
  ICASSP 2018): a 3-layer LSTM stack (128 units projected to 64 dimensions per
  layer) over 40-channel log-Mel filterbank frames, followed by temporal mean
  pooling and L2 normalization. All weights are randomly initialized and
  trained end-to-end via GE2E loss.

  Args:
    config: Optional `SpeakerVerifierConfig`.

  Returns:
    A `tf.keras.Model` mapping `(batch, frames, n_mels)` log-Mel filterbank
    features to L2-normalized speaker embeddings of shape `(batch, 64)`.
  """
  if config is None:
    config = configs.icassp2018_speaker_verifier_config()

  mel_input = tf.keras.Input(
      shape=(None, config.n_mels),
      dtype=tf.float32,
      name="log_mel_features",
  )
  h = mel_input
  for idx in range(config.num_lstm_layers):
    h = tf.keras.layers.LSTM(
        units=config.lstm_units,
        return_sequences=True,
        name=f"lstm_{idx}",
    )(h)
    act = "tanh" if idx < config.num_lstm_layers - 1 else None
    h = tf.keras.layers.Dense(
        units=config.projection_dim,
        activation=act,
        name=f"lstm_proj_{idx}",
    )(h)

  pooled = tf.keras.layers.GlobalAveragePooling1D(name="temporal_mean_pool")(h)
  normed = tf.keras.layers.Lambda(
      lambda x: tf.math.l2_normalize(x, axis=-1),
      name="l2_normalized_embedding",
  )(pooled)
  return tf.keras.Model(
      inputs=mel_input,
      outputs=normed,
      name="ge2e_speaker_verifier",
  )
