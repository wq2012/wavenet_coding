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

"""Unit tests for configs, WaveNet & speaker models, and end-to-end training."""

import os
import tempfile
import unittest
import numpy as np
import tensorflow as tf
import yaml

from wavenet_coding import configs
from wavenet_coding import dataset
from wavenet_coding import loss
from wavenet_coding import model


class ModelAndLossTest(unittest.TestCase):
  """Tests 30-layer WaveNet architecture, engine equivalence, and gradients."""

  def test_configs_and_receptive_field(self) -> None:
    cfg_p = configs.icassp2018_parametric_config(speaker_overlapping=True)
    cfg_w = configs.icassp2018_waveform_config()
    cfg_large = configs.icassp2018_large_paper_config()
    self.assertEqual(cfg_p.total_layers, 30)
    self.assertEqual(cfg_p.receptive_field_samples, 3071)
    self.assertAlmostEqual(cfg_p.receptive_field_ms, 3071.0 / 16.0)
    self.assertFalse(cfg_w.use_conditioning)
    self.assertEqual(cfg_w.total_layers, 30)
    self.assertEqual(cfg_large.total_layers, 30)

    # Ensure zero analytical weight-fitting shortcuts remain in model module
    self.assertFalse(hasattr(model, "fit_wavenet_acoustic_weights"))
    self.assertFalse(hasattr(model, "fit_speaker_verifier_lstmp_weights"))

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
      yaml.safe_dump(cfg_p.to_dict(), f)
      tmp_path = f.name
    try:
      loaded = configs.load_config_from_yaml(tmp_path)
      self.assertEqual(loaded.to_dict(), cfg_p.to_dict())
    finally:
      os.remove(tmp_path)

  def test_incremental_engine_matches_keras_and_end_to_end_training(
      self,
  ) -> None:
    rng = np.random.default_rng(7)
    cfg_p = configs.WaveNetCoderConfig(
        mode="parametric",
        num_blocks=2,
        layers_per_block=4,
        residual_channels=16,
        dilation_channels=16,
        skip_channels=32,
        use_conditioning=True,
        cond_dim=16,
        cond_conv_channels=16,
    )
    keras_p = model.build_wavenet_coder(cfg_p)
    prev_idx = rng.integers(0, 256, size=(1, 48)).astype(np.int32)
    prev_idx[0, 0] = model.MULAW_ZERO_BIN
    cond = rng.normal(0.0, 0.5, size=(1, 48, 16)).astype(np.float32)

    tf_logits = keras_p([prev_idx, cond], training=False).numpy()[0]
    tf_probs = tf.nn.softmax(tf_logits, axis=-1).numpy()

    weights_p = model.extract_model_weights_dict(keras_p)
    engine_p = model.IncrementalWaveNetEngine(cfg_p, weights_p)
    inc_probs = engine_p.forward_probabilities(prev_idx[0], cond[0])
    np.testing.assert_allclose(tf_probs, inc_probs, atol=1e-5)

    synth_wav, synth_probs = engine_p.synthesize_parametric(
        cond[0, :16], temperature=0.8, seed=17
    )
    self.assertEqual(synth_wav.shape, (16,))
    self.assertEqual(synth_probs.shape, (16, 256))

    # Batched synthesis matches single-utterance synthesis deterministically
    batch_wavs, batch_probs = engine_p.synthesize_parametric_batch(
        cond[:, :16, :], temperature=0.8, seed=17
    )
    self.assertEqual(batch_wavs.shape, (1, 16))
    self.assertEqual(batch_probs.shape, (1, 16, 256))
    np.testing.assert_allclose(batch_wavs[0], synth_wav, atol=1e-5)
    np.testing.assert_allclose(batch_probs[0], synth_probs, atol=1e-5)

    # Verify genuine end-to-end gradient descent reduces cross-entropy loss
    synth = dataset.generate_synthetic_speech_dataset(
        num_speakers=2, utterances_per_speaker=1, duration_sec=0.25
    )
    wavs = synth["spk_00"] + synth["spk_01"]
    ex = dataset.prepare_wavenet_examples(
        wavs, window_length=160, hop_length=160, use_conditioning=True
    )
    p_in = tf.constant(ex["prev_indices"][:4], dtype=tf.int32)
    c_in = tf.constant(ex["conditioning"][:4], dtype=tf.float32)
    t_in = tf.constant(ex["target_indices"][:4], dtype=tf.int32)

    init_bits = float(
        loss.wavenet_cross_entropy_loss_bits(
            t_in, keras_p([p_in, c_in], training=False)
        ).numpy()
    )
    opt = tf.keras.optimizers.Adam(learning_rate=5e-3)
    for _ in range(12):
      with tf.GradientTape() as tape:
        logits = keras_p([p_in, c_in], training=True)
        step_loss = loss.wavenet_cross_entropy_loss_bits(t_in, logits)
      grads = tape.gradient(step_loss, keras_p.trainable_variables)
      self.assertTrue(all(g is not None for g in grads))
      opt.apply_gradients(zip(grads, keras_p.trainable_variables))

    final_bits = float(
        loss.wavenet_cross_entropy_loss_bits(
            t_in, keras_p([p_in, c_in], training=False)
        ).numpy()
    )
    self.assertLess(final_bits, init_bits - 0.5)

  def test_unconditioned_engine_matches_keras(self) -> None:
    rng = np.random.default_rng(19)
    cfg_w = configs.WaveNetCoderConfig(
        mode="waveform",
        num_blocks=2,
        layers_per_block=3,
        residual_channels=16,
        dilation_channels=16,
        skip_channels=32,
        use_conditioning=False,
        cond_dim=0,
        cond_conv_channels=0,
    )
    keras_w = model.build_wavenet_coder(cfg_w)
    prev_idx = rng.integers(0, 256, size=(1, 32)).astype(np.int32)
    prev_idx[0, 0] = model.MULAW_ZERO_BIN
    tf_logits = keras_w(prev_idx, training=False).numpy()[0]
    tf_probs = tf.nn.softmax(tf_logits, axis=-1).numpy()

    engine_w = model.IncrementalWaveNetEngine(
        cfg_w, model.extract_model_weights_dict(keras_w)
    )
    inc_probs = engine_w.forward_probabilities(prev_idx[0], None)
    np.testing.assert_allclose(tf_probs, inc_probs, atol=1e-5)

  def test_losses_and_pure_lstmp_speaker_verifier_gradients(self) -> None:
    rng = np.random.default_rng(11)
    targets = tf.constant(rng.integers(0, 256, size=(2, 32)), dtype=tf.int32)
    logits = tf.constant(
        rng.normal(0.0, 1.0, size=(2, 32, 256)), dtype=tf.float32
    )
    cond = tf.constant(
        rng.uniform(0.0, 1.0, size=(2, 32, 16)), dtype=tf.float32
    )
    weights = loss.compute_voiced_sample_weights(cond, voiced_loss_weight=2.0)
    ce_bits = loss.wavenet_cross_entropy_loss_bits(
        targets, logits, sample_weights=weights
    )
    self.assertGreater(float(ce_bits.numpy()), 4.0)

    spk_cfg = configs.SpeakerVerifierConfig(
        num_lstm_layers=3, lstm_units=32, projection_dim=16
    )
    verifier = model.build_speaker_verifier(spk_cfg)
    layer_names = {layer.name for layer in verifier.layers}
    self.assertNotIn("spec_proj", layer_names)
    self.assertNotIn("residual_embedding", layer_names)
    self.assertIn("lstm_2", layer_names)
    self.assertIn("lstm_proj_2", layer_names)
    self.assertIn("temporal_mean_pool", layer_names)

    ge2e = loss.GE2ESoftmaxLoss()
    synth = dataset.generate_synthetic_speech_dataset(
        num_speakers=4, utterances_per_speaker=3, duration_sec=0.3
    )
    mels = []
    for wav_list in synth.values():
      for w in wav_list:
        mels.append(dataset.extract_log_mel_features(w, max_frames=30))
    mel_arr = np.asarray(mels, dtype=np.float32)

    # Verify genuine temporal recurrence via forward vs time-reversed input
    ramp = np.linspace(0.6, 1.4, mel_arr.shape[1], dtype=np.float32)
    mel_asym = mel_arr * ramp[np.newaxis, :, np.newaxis]
    emb_f = verifier(mel_asym, training=False).numpy()
    emb_r = verifier(mel_asym[:, ::-1, :], training=False).numpy()
    rev_diff = float(np.mean(np.linalg.norm(emb_f - emb_r, axis=-1)))
    self.assertGreater(rev_diff, 1e-3)

    # Verify end-to-end GE2E gradient descent reduces speaker loss
    opt = tf.keras.optimizers.Adam(learning_rate=5e-3)
    all_vars = verifier.trainable_variables + ge2e.trainable_variables
    init_loss = float(
        ge2e(
            verifier(tf.constant(mel_arr[:6]), training=False),
            num_speakers=2,
            utterances_per_speaker=3,
        ).numpy()
    )
    for _ in range(8):
      with tf.GradientTape() as tape:
        emb_t = verifier(tf.constant(mel_arr[:6]), training=True)
        l_val = ge2e(emb_t, num_speakers=2, utterances_per_speaker=3)
      grads = tape.gradient(l_val, all_vars)
      self.assertTrue(all(g is not None for g in grads))
      opt.apply_gradients(zip(grads, all_vars))

    final_loss = float(
        ge2e(
            verifier(tf.constant(mel_arr[:6]), training=False),
            num_speakers=2,
            utterances_per_speaker=3,
        ).numpy()
    )
    self.assertEqual(emb_t.shape, (6, 16))
    self.assertLess(final_loss, init_loss)


if __name__ == "__main__":
  unittest.main()
