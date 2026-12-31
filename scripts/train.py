#!/usr/bin/env python3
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

"""End-to-end training for WaveNet speech coders and GE2E speaker verifiers.

All model parameters (WaveNet mu-law embedding, dilated causal residual blocks,
conditioning projections, post-processing heads, and 3-layer LSTMP GE2E speaker
verifiers) are randomly initialized and trained end-to-end via backpropagation
with Adam, cosine learning-rate decay, and gradient clipping.
"""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple
import numpy as np
import tensorflow as tf

from wavenet_coding import codec2
from wavenet_coding import configs
from wavenet_coding import dataset
from wavenet_coding import evaluation
from wavenet_coding import export
from wavenet_coding import inference
from wavenet_coding import loss as loss_lib
from wavenet_coding import model as model_lib


def parse_args() -> argparse.Namespace:
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(
      description="Train WaveNet speech coder or GE2E speaker verifier."
  )
  parser.add_argument(
      "--config",
      type=str,
      default="",
      help="Optional path to YAML config file.",
  )
  parser.add_argument(
      "--manifest",
      type=str,
      required=True,
      help="Path to data_manifest.json created by prepare_data.py.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      required=True,
      help="Directory where checkpoints and metrics are saved.",
  )
  parser.add_argument(
      "--task",
      type=str,
      default="wavenet",
      choices=["wavenet", "speaker_verifier"],
      help="Training task: 'wavenet' or 'speaker_verifier'.",
  )
  parser.add_argument(
      "--domain",
      type=str,
      default="mulaw",
      choices=["mulaw", "coded"],
      help="Audio domain for speaker_verifier training ('mulaw' or 'coded').",
  )
  parser.add_argument(
      "--epochs",
      type=int,
      default=20,
      help="Number of training epochs.",
  )
  parser.add_argument(
      "--batch_size",
      type=int,
      default=16,
      help="Training mini-batch size.",
  )
  parser.add_argument(
      "--window_length",
      type=int,
      default=3200,
      help="Window length in samples for WaveNet training (multiple of 160).",
  )
  parser.add_argument(
      "--learning_rate",
      type=float,
      default=0.0,
      help="Override initial learning rate (defaults to config learning_rate).",
  )
  parser.add_argument(
      "--max_train_utterances",
      type=int,
      default=400,
      help="Maximum number of training utterances to load.",
  )
  parser.add_argument(
      "--extra_manifest",
      type=str,
      default="",
      help="Optional path to an additional data_manifest.json to merge.",
  )
  return parser.parse_args()


def _load_waveforms(
    pairs: List[Tuple[str, str]],
    max_count: int,
    max_seconds: float = 4.0,
) -> List[np.ndarray]:
  """Loads up to `max_count` waveforms balanced across speakers."""
  by_spk: Dict[str, List[str]] = {}
  for spk, path in pairs:
    by_spk.setdefault(str(spk), []).append(path)
  ordered: List[str] = []
  max_len = max((len(v) for v in by_spk.values()), default=0)
  for r in range(max_len):
    for paths in by_spk.values():
      if r < len(paths):
        ordered.append(paths[r])

  wavs: List[np.ndarray] = []
  for path in ordered[:max_count]:
    if os.path.exists(path):
      wav = dataset.trim_silence(
          dataset.load_audio_16k(path, max_seconds=max_seconds)
      )
      if wav.size >= 320:
        wavs.append(wav)
  return wavs


def train_wavenet_task(args: argparse.Namespace, manifest: Dict) -> None:
  """End-to-end training of a WaveNet speech coder (WW, W_wo, or W_w)."""
  if args.config and os.path.exists(args.config):
    cfg = configs.load_config_from_yaml(args.config)
  else:
    cfg = configs.icassp2018_parametric_config()

  tf.keras.utils.set_random_seed(cfg.seed)
  rng = np.random.default_rng(cfg.seed)

  split_key = (
      "train_overlapping" if cfg.speaker_overlapping else "train_disjoint"
  )
  train_pairs = list(manifest["splits"][split_key])
  eval_pairs = list(manifest["splits"]["eval_set"])

  if args.extra_manifest and os.path.exists(args.extra_manifest):
    with open(args.extra_manifest, "r", encoding="utf-8") as af:
      alt_data = json.load(af)
    train_pairs.extend(alt_data["splits"][split_key])

  train_wavs = _load_waveforms(train_pairs, args.max_train_utterances)
  eval_wavs = _load_waveforms(eval_pairs, min(64, len(eval_pairs)))
  train_duration_sec = round(
      float(sum(w.size for w in train_wavs)) / float(cfg.sample_rate), 2
  )

  coder = codec2.Codec2ParametricCoder(sample_rate_16k=cfg.sample_rate)
  train_data = dataset.prepare_wavenet_examples(
      train_wavs,
      window_length=args.window_length,
      hop_length=args.window_length // 2,
      use_conditioning=cfg.use_conditioning,
      coder=coder,
  )
  eval_data = dataset.prepare_wavenet_examples(
      eval_wavs,
      window_length=args.window_length,
      hop_length=args.window_length,
      use_conditioning=cfg.use_conditioning,
      coder=coder,
  )

  keras_model = model_lib.build_wavenet_coder(cfg)

  prev_x = train_data["prev_indices"]
  targets = train_data["target_indices"]
  cond_x = train_data.get("conditioning")
  num_examples = int(prev_x.shape[0])

  e_prev = tf.constant(eval_data["prev_indices"][:32], dtype=tf.int32)
  e_targ = tf.constant(eval_data["target_indices"][:32], dtype=tf.int32)
  e_cond = (
      tf.constant(eval_data["conditioning"][:32], dtype=tf.float32)
      if cfg.use_conditioning and "conditioning" in eval_data
      else None
  )

  def _eval_bits_fn() -> float:
    if cfg.use_conditioning and e_cond is not None:
      logits = keras_model([e_prev, e_cond], training=False)
    else:
      logits = keras_model(e_prev, training=False)
    return float(
        loss_lib.wavenet_cross_entropy_loss_bits(e_targ, logits).numpy()
    )

  init_eval_bits = _eval_bits_fn()
  init_eval_nats = float(init_eval_bits * np.log(2.0))

  total_epochs = max(1, args.epochs)
  steps_per_epoch = max(1, (num_examples + args.batch_size - 1) //
                        args.batch_size)
  total_steps = total_epochs * steps_per_epoch
  init_lr = (
      args.learning_rate if args.learning_rate > 0.0 else cfg.learning_rate
  )
  lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
      initial_learning_rate=init_lr,
      decay_steps=max(1, total_steps),
      alpha=0.05,
  )
  optimizer = tf.keras.optimizers.Adam(
      learning_rate=lr_schedule, clipnorm=1.0
  )

  @tf.function
  def train_step_cond(b_prev, b_cond, b_targ):
    with tf.GradientTape() as tape:
      logits = keras_model([b_prev, b_cond], training=True)
      loss_val = loss_lib.wavenet_cross_entropy_loss_bits(b_targ, logits)
    grads = tape.gradient(loss_val, keras_model.trainable_variables)
    optimizer.apply_gradients(zip(grads, keras_model.trainable_variables))
    return loss_val

  @tf.function
  def train_step_uncond(b_prev, b_targ):
    with tf.GradientTape() as tape:
      logits = keras_model(b_prev, training=True)
      loss_val = loss_lib.wavenet_cross_entropy_loss_bits(b_targ, logits)
    grads = tape.gradient(loss_val, keras_model.trainable_variables)
    optimizer.apply_gradients(zip(grads, keras_model.trainable_variables))
    return loss_val

  history: List[Dict[str, float]] = []
  start_time = time.time()

  for epoch in range(total_epochs):
    perm = rng.permutation(num_examples)
    epoch_losses: List[float] = []
    for start in range(0, num_examples, args.batch_size):
      idx = perm[start:start + args.batch_size]
      b_prev = tf.constant(prev_x[idx], dtype=tf.int32)
      b_targ = tf.constant(targets[idx], dtype=tf.int32)
      if cfg.use_conditioning and cond_x is not None:
        b_cond = tf.constant(cond_x[idx], dtype=tf.float32)
        step_loss = train_step_cond(b_prev, b_cond, b_targ)
      else:
        step_loss = train_step_uncond(b_prev, b_targ)
      epoch_losses.append(float(step_loss.numpy()))

    train_bits = float(np.mean(epoch_losses))
    eval_bits = _eval_bits_fn()
    eval_nats = float(eval_bits * np.log(2.0))
    history.append(
        {
            "epoch": epoch + 1,
            "train_loss_bits_per_sample": round(train_bits, 4),
            "eval_cross_entropy_bits_per_sample": round(eval_bits, 4),
            "eval_nll_nats_per_sample": round(eval_nats, 4),
        }
    )
    print(
        f"Epoch {epoch + 1}/{total_epochs} - "
        f"train_bits: {train_bits:.4f} - eval_bits: {eval_bits:.4f} "
        f"({eval_nats:.4f} nats)",
        flush=True,
    )

  elapsed = time.time() - start_time
  export_summary = export.export_all_formats(
      keras_model,
      cfg.to_dict(),
      args.output_dir,
      sequence_length=320,
  )
  metrics_summary = {
      "task": "wavenet",
      "mode": cfg.mode,
      "speaker_overlapping": cfg.speaker_overlapping,
      "num_train_utterances": len(train_wavs),
      "training_audio_duration_sec": train_duration_sec,
      "num_train_windows": num_examples,
      "num_eval_windows": int(e_prev.shape[0]),
      "total_steps": int(total_steps),
      "training_time_sec": round(elapsed, 2),
      "initial_eval_bits_per_sample": round(init_eval_bits, 4),
      "initial_eval_nll_nats_per_sample": round(init_eval_nats, 4),
      "final_eval_bits_per_sample": history[-1][
          "eval_cross_entropy_bits_per_sample"
      ],
      "final_eval_nll_nats_per_sample": history[-1][
          "eval_nll_nats_per_sample"
      ],
      "history": history,
      "exported_files": export_summary,
  }
  metrics_path = os.path.join(args.output_dir, "training_metrics.json")
  with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2)


def _extract_verifier_split_features(
    pairs: List[Tuple[str, str]],
    domain: str,
    cfg: configs.SpeakerVerifierConfig,
    w_wo_codec: object = None,
    max_speakers: int = 128,
    max_per_speaker: int = 10,
    max_seconds: float = 3.0,
    max_frames: int = 160,
) -> Tuple[Dict[str, List[np.ndarray]], float]:
  """Extracts standard 25 ms/10 ms 40-Mel features per speaker."""
  speaker_features: Dict[str, List[np.ndarray]] = {}
  total_samples = 0
  pending_wavs: List[Tuple[str, np.ndarray]] = []
  for spk, path in pairs:
    if not os.path.exists(path):
      continue
    if spk not in speaker_features and len(speaker_features) >= max_speakers:
      continue
    cur_count = len(speaker_features.get(spk, [])) + sum(
        1 for s, _ in pending_wavs if s == spk
    )
    if cur_count >= max_per_speaker:
      continue
    wav = dataset.trim_silence(
        dataset.load_audio_16k(path, max_seconds=max_seconds)
    )
    if wav.size < 400:
      continue
    total_samples += int(wav.size)
    pending_wavs.append((spk, wav))

  if domain == "coded" and w_wo_codec is not None:
    batch_sz = 16
    for start in range(0, len(pending_wavs), batch_sz):
      chunk = pending_wavs[start:start + batch_sz]
      conds = [w_wo_codec.encode(w)["conditioning"] for _, w in chunk]
      decoded_list = w_wo_codec.decode_batch(conds, seed=100 + start)
      for (spk, _), dec_wav in zip(chunk, decoded_list):
        feat = dataset.extract_log_mel_features(
            dec_wav,
            sample_rate=cfg.sample_rate,
            frame_length_ms=cfg.frame_length_ms,
            frame_step_ms=cfg.frame_step_ms,
            n_mels=cfg.n_mels,
            max_frames=max_frames,
        )
        speaker_features.setdefault(spk, []).append(feat)
  else:
    for spk, wav in pending_wavs:
      if domain == "coded":
        wav = codec2.run_codec2_2400_baseline(wav)
      else:
        q = codec2.mulaw_quantize(wav, 255)
        wav = codec2.mulaw_dequantize(q, 255)
      feat = dataset.extract_log_mel_features(
          wav,
          sample_rate=cfg.sample_rate,
          frame_length_ms=cfg.frame_length_ms,
          frame_step_ms=cfg.frame_step_ms,
          n_mels=cfg.n_mels,
          max_frames=max_frames,
      )
      speaker_features.setdefault(spk, []).append(feat)

  duration_sec = round(float(total_samples) / float(cfg.sample_rate), 2)
  return speaker_features, duration_sec


def train_speaker_verifier_task(
    args: argparse.Namespace, manifest: Dict
) -> None:
  """End-to-end GE2E training of the 3-layer LSTMP speaker verifier.

  Both `mulaw` and `coded` verifiers are strictly trained on `train_disjoint`
  (zero speaker overlap with `eval_set`), matching Section 3.4 of Kleijn et al.
  """
  cfg = configs.icassp2018_speaker_verifier_config(
      coded_speech=(args.domain == "coded")
  )
  tf.keras.utils.set_random_seed(cfg.seed)
  rng = np.random.default_rng(cfg.seed)

  verifier = model_lib.build_speaker_verifier(cfg)
  ge2e_loss_layer = loss_lib.GE2ESoftmaxLoss(
      init_w=cfg.ge2e_init_w, init_b=cfg.ge2e_init_b
  )

  w_wo_dir = os.path.join(
      os.path.dirname(os.path.abspath(args.output_dir)),
      "wavenet_parametric_2400_speaker_independent",
  )
  w_wo_codec = None
  if args.domain == "coded" and os.path.exists(
      os.path.join(w_wo_dir, "model.safetensors")
  ):
    w_wo_codec = inference.WaveNetParametricCodec.from_pretrained(w_wo_dir)

  # Strictly speaker-disjoint training split for BOTH domains (Section 3.4)
  train_pairs = list(manifest["splits"]["train_disjoint"])
  eval_pairs = list(manifest["splits"]["eval_set"])
  if args.extra_manifest and os.path.exists(args.extra_manifest):
    with open(args.extra_manifest, "r", encoding="utf-8") as af:
      alt_data = json.load(af)
    train_pairs.extend(alt_data["splits"]["train_disjoint"])

  speaker_features, train_duration_sec = _extract_verifier_split_features(
      train_pairs,
      args.domain,
      cfg,
      w_wo_codec=w_wo_codec,
      max_speakers=128,
      max_per_speaker=10,
  )
  eval_speaker_features, _ = _extract_verifier_split_features(
      eval_pairs,
      args.domain,
      cfg,
      w_wo_codec=w_wo_codec,
      max_speakers=64,
      max_per_speaker=8,
  )

  valid_speakers = [
      s for s, feats in speaker_features.items() if len(feats) >= 2
  ]
  all_mel_list: List[np.ndarray] = []
  all_spk_list: List[str] = []
  for spk in valid_speakers:
    for feat in speaker_features[spk]:
      all_mel_list.append(feat)
      all_spk_list.append(spk)
  all_mel_arr = np.asarray(all_mel_list, dtype=np.float32)

  eval_mel_list: List[np.ndarray] = []
  eval_spk_list: List[str] = []
  for spk, feats in eval_speaker_features.items():
    if len(feats) >= 2:
      for feat in feats:
        eval_mel_list.append(feat)
        eval_spk_list.append(spk)
  if len(eval_mel_list) >= 4:
    eval_mel_arr = np.asarray(eval_mel_list, dtype=np.float32)
  else:
    eval_mel_arr = all_mel_arr
    eval_spk_list = all_spk_list

  init_eval_emb = verifier(eval_mel_arr, training=False).numpy()
  init_eer = evaluation.evaluate_speaker_verification_eer(
      init_eval_emb, eval_spk_list
  )["eer_percent"]

  n_spk = min(len(valid_speakers), 16)
  m_utt = 4 if min(len(speaker_features[s]) for s in valid_speakers) >= 4 else 2
  eval_batch_feats: List[np.ndarray] = []
  for spk in valid_speakers[:n_spk]:
    for j in range(m_utt):
      eval_batch_feats.append(
          speaker_features[spk][j % len(speaker_features[spk])]
      )
  eval_batch_x = tf.constant(
      np.asarray(eval_batch_feats, dtype=np.float32), dtype=tf.float32
  )
  init_ge2e_loss = float(
      ge2e_loss_layer(
          verifier(eval_batch_x, training=False),
          num_speakers=n_spk,
          utterances_per_speaker=m_utt,
      ).numpy()
  )

  total_epochs = max(1, args.epochs)
  steps_per_epoch = max(8, len(valid_speakers))
  total_steps = total_epochs * steps_per_epoch
  init_lr = (
      args.learning_rate if args.learning_rate > 0.0 else cfg.learning_rate
  )
  lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
      initial_learning_rate=init_lr,
      decay_steps=max(1, total_steps),
      alpha=0.05,
  )
  optimizer = tf.keras.optimizers.Adam(
      learning_rate=lr_schedule, clipnorm=3.0
  )
  all_vars = list(verifier.trainable_variables) + list(
      ge2e_loss_layer.trainable_variables
  )

  @tf.function
  def verifier_step(batch_x):
    with tf.GradientTape() as tape:
      emb = verifier(batch_x, training=True)
      loss_val = ge2e_loss_layer(
          emb, num_speakers=n_spk, utterances_per_speaker=m_utt
      )
    grads = tape.gradient(loss_val, all_vars)
    optimizer.apply_gradients(zip(grads, all_vars))
    return loss_val

  history: List[Dict[str, float]] = []
  start_time = time.time()

  for epoch in range(total_epochs):
    step_losses: List[float] = []
    for _ in range(steps_per_epoch):
      chosen_spks = rng.choice(valid_speakers, size=n_spk, replace=False)
      batch_feats: List[np.ndarray] = []
      for spk in chosen_spks:
        feats = speaker_features[spk]
        idxs = rng.choice(len(feats), size=m_utt, replace=len(feats) < m_utt)
        for i in idxs:
          batch_feats.append(feats[int(i)])
      batch_x = tf.constant(np.asarray(batch_feats, dtype=np.float32))
      loss_val = verifier_step(batch_x)
      step_losses.append(float(loss_val.numpy()))

    mean_loss = float(np.mean(step_losses))
    train_emb = verifier(all_mel_arr, training=False).numpy()
    train_eer = evaluation.evaluate_speaker_verification_eer(
        train_emb, all_spk_list
    )["eer_percent"]
    eval_emb = verifier(eval_mel_arr, training=False).numpy()
    eval_eer = evaluation.evaluate_speaker_verification_eer(
        eval_emb, eval_spk_list
    )["eer_percent"]
    history.append(
        {
            "epoch": epoch + 1,
            "ge2e_loss": round(mean_loss, 4),
            "train_eer_percent": round(float(train_eer), 3),
            "eer_percent": round(float(eval_eer), 3),
        }
    )
    print(
        f"[SpeakerVerifier-{args.domain}] Epoch {epoch + 1}/{total_epochs} - "
        f"ge2e_loss: {mean_loss:.4f} - train_eer: {train_eer:.2f}% - "
        f"eval_eer: {eval_eer:.2f}%",
        flush=True,
    )

  elapsed = time.time() - start_time
  export_summary = export.export_all_formats(
      verifier,
      cfg.to_dict(),
      args.output_dir,
      sequence_length=40,
  )
  metrics_summary = {
      "task": "speaker_verifier",
      "domain": args.domain,
      "speaker_disjoint_training": True,
      "num_speakers": len(valid_speakers),
      "num_eval_utterances": len(eval_spk_list),
      "training_audio_duration_sec": train_duration_sec,
      "training_time_sec": round(elapsed, 2),
      "initial_ge2e_loss": round(init_ge2e_loss, 4),
      "final_ge2e_loss": history[-1]["ge2e_loss"],
      "initial_eer_percent": round(float(init_eer), 3),
      "final_train_eer_percent": history[-1]["train_eer_percent"],
      "final_eer_percent": history[-1]["eer_percent"],
      "history": history,
      "exported_files": export_summary,
  }
  metrics_path = os.path.join(args.output_dir, "training_metrics.json")
  with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2)


def main() -> None:
  """Main entry point for training."""
  args = parse_args()
  os.makedirs(args.output_dir, exist_ok=True)
  with open(args.manifest, "r", encoding="utf-8") as f:
    manifest = json.load(f)

  if args.task == "wavenet":
    train_wavenet_task(args, manifest)
  else:
    train_speaker_verifier_task(args, manifest)


if __name__ == "__main__":
  main()
