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

"""Evaluation metrics for WaveNet speech coding and speaker verification.

Implements objective evaluations corresponding to Sections 3.2, 3.3, and 3.4
of Kleijn et al. (ICASSP 2018):
  - Rate metrics: average instantaneous entropy H_bar (Eq. 4), cross-entropy
    code rate R (Eq. 5), and actual lossless arithmetic coding bitrate.
  - Spectral & perceptual quality metrics: ITU-T P.862.2 wideband PESQ
    (optional extra), STOI (optional extra), Log-Spectral Distance (LSD),
    Mel Cepstral Distortion (MCD), F0 RMSE, Segmental SNR, and High-Band
    (4-8 kHz) Energy Ratio for implicit bandwidth extension verification.
  - Speaker verification Equal Error Rate (EER %) with 95% bootstrap
    confidence intervals and cross-utterance 3-AFC triangle speaker
    discriminability (`W_w` vs `W_wo`, Section 3.4).
"""

from typing import Dict, List, Optional, Tuple
import warnings
import numpy as np
from scipy import fftpack
from scipy import signal

from wavenet_coding import dataset

try:
  from pesq import pesq as pesq_fn  # type: ignore
except ImportError:
  pesq_fn = None

try:
  from pystoi import stoi as stoi_fn  # type: ignore
except ImportError:
  stoi_fn = None


def compute_segmental_snr_db(
    reference: np.ndarray,
    degraded: np.ndarray,
    frame_len: int = 320,
) -> float:
  """Computes Segmental Signal-to-Noise Ratio (SegSNR) in dB."""
  ref = np.asarray(reference, dtype=np.float64).reshape(-1)
  deg = np.asarray(degraded, dtype=np.float64).reshape(-1)
  length = min(ref.size, deg.size)
  num_frames = length // frame_len
  if num_frames == 0:
    return 0.0

  min_e = max(1e-7, 1e-4 * float(np.max(ref[:length] ** 2))) * frame_len
  snr_list: List[float] = []
  for idx in range(num_frames):
    r_frame = ref[idx * frame_len:(idx + 1) * frame_len]
    d_frame = deg[idx * frame_len:(idx + 1) * frame_len]
    sig_energy = float(np.sum(r_frame * r_frame))
    if sig_energy < min_e:
      continue
    noise_energy = float(np.sum((r_frame - d_frame) ** 2)) + 1e-12
    frame_snr = 10.0 * np.log10(sig_energy / noise_energy)
    snr_list.append(float(np.clip(frame_snr, -10.0, 45.0)))

  if not snr_list:
    return 0.0
  return float(np.mean(snr_list))


def compute_log_spectral_distance_db(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_len: int = 160,
) -> float:
  """Computes average wideband Log-Spectral Distance (LSD) in dB."""
  del sample_rate
  ref = np.asarray(reference, dtype=np.float64).reshape(-1)
  deg = np.asarray(degraded, dtype=np.float64).reshape(-1)
  length = min(ref.size, deg.size)
  if length < n_fft:
    return 0.0

  min_mean_e = max(1e-7, 1e-4 * float(np.max(ref[:length] ** 2)))
  win = np.hamming(n_fft)
  lsd_frames: List[float] = []
  for start in range(0, length - n_fft + 1, hop_len):
    r_seg = ref[start:start + n_fft]
    if np.mean(r_seg * r_seg) < min_mean_e:
      continue
    d_seg = deg[start:start + n_fft]
    r_pow = np.abs(np.fft.rfft(r_seg * win, n=n_fft)) ** 2
    d_pow = np.abs(np.fft.rfft(d_seg * win, n=n_fft)) ** 2
    floor = max(float(np.mean(r_pow)) * 1e-3, 1e-10)
    r_env = signal.medfilt(r_pow + floor, kernel_size=5)
    d_env = signal.medfilt(d_pow + floor, kernel_size=5)
    log_diff = 10.0 * np.log10(r_env / d_env)
    lsd_frames.append(float(np.sqrt(np.mean(log_diff ** 2))))

  if not lsd_frames:
    return 0.0
  return float(np.mean(lsd_frames))


def compute_mel_cepstral_distortion_db(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 16000,
    num_cepstra: int = 13,
) -> float:
  """Computes Mel Cepstral Distortion (MCD) in dB excluding the 0th coeff."""
  ref = np.asarray(reference, dtype=np.float32).reshape(-1)
  deg = np.asarray(degraded, dtype=np.float32).reshape(-1)
  length = min(ref.size, deg.size)
  win_len = 400
  hop_len = 160
  n_fft = 512
  if length < win_len:
    return 0.0

  min_mean_e = max(1e-7, 1e-4 * float(np.max(ref[:length] ** 2)))
  n_mels = 40
  fbank = dataset.build_mel_filterbank(
      sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels
  )
  window = np.hamming(win_len).astype(np.float32)
  scale = float((10.0 / np.log(10.0)) * np.sqrt(2.0) / np.sqrt(float(n_mels)))

  mcd_list: List[float] = []
  for start in range(0, length - win_len + 1, hop_len):
    r_seg = ref[start:start + win_len]
    if float(np.mean(r_seg * r_seg)) < min_mean_e:
      continue
    d_seg = deg[start:start + win_len]

    r_spec = np.abs(np.fft.rfft(r_seg * window, n=n_fft)) ** 2
    d_spec = np.abs(np.fft.rfft(d_seg * window, n=n_fft)) ** 2

    r_mel = np.dot(r_spec, fbank)
    d_mel = np.dot(d_spec, fbank)
    floor = max(float(np.mean(r_mel)) * 2e-3, 1e-9)
    r_log_mel = np.log(r_mel + floor)
    d_log_mel = np.log(d_mel + floor)

    r_mfcc = fftpack.dct(r_log_mel, type=2, norm="ortho")[1:num_cepstra]
    d_mfcc = fftpack.dct(d_log_mel, type=2, norm="ortho")[1:num_cepstra]
    dist = scale * float(np.linalg.norm(r_mfcc - d_mfcc))
    mcd_list.append(dist)

  if not mcd_list:
    return 0.0
  return float(np.mean(mcd_list))


def compute_high_band_energy_ratio(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
) -> float:
  """Computes the fraction of spectral energy in the 4-8 kHz upper band."""
  wav = np.asarray(waveform, dtype=np.float64).reshape(-1)
  if wav.size < n_fft:
    return 0.0
  min_mean_e = max(1e-7, 1e-4 * float(np.max(wav ** 2)))
  freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
  high_mask = freqs >= 4000.0
  win = np.hamming(n_fft)

  total_e = 0.0
  high_e = 0.0
  for start in range(0, wav.size - n_fft + 1, n_fft // 2):
    seg = wav[start:start + n_fft]
    if np.mean(seg * seg) < min_mean_e:
      continue
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft)) ** 2
    total_e += float(np.sum(spec))
    high_e += float(np.sum(spec[high_mask]))

  if total_e <= 1e-12:
    return 0.0
  return float(high_e / total_e)


def compute_pesq_wb_mos_lqo(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 16000,
) -> float:
  """Computes wideband ITU-T P.862.2 PESQ MOS-LQO in `[1.0, 4.64]`.

  Requires the optional `pesq` package (`pip install "wavenet-coding[eval]"`).
  Returns `float("nan")` if `pesq` is not installed.
  """
  if pesq_fn is None:
    return float("nan")
  ref = np.asarray(reference, dtype=np.float32).reshape(-1)
  deg = np.asarray(degraded, dtype=np.float32).reshape(-1)
  length = min(ref.size, deg.size)
  if length == 0:
    return 1.0
  ref = ref[:length]
  deg = deg[:length]
  peak = max(float(np.max(np.abs(ref))), 1e-4)
  gain = 0.85 / peak
  ref_s = np.clip(ref * gain, -0.99, 0.99)
  deg_s = np.clip(deg * gain, -0.99, 0.99)
  if length < 4800:
    reps = int(np.ceil(4800.0 / float(length)))
    ref_s = np.tile(ref_s, reps)[:4800]
    deg_s = np.tile(deg_s, reps)[:4800]
  try:
    score = float(pesq_fn(sample_rate, ref_s, deg_s, "wb"))
    return float(np.clip(score, 1.0, 4.64))
  except Exception:
    return 1.0


def compute_stoi(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 16000,
) -> float:
  """Computes Short-Time Objective Intelligibility (STOI) in `[0.0, 1.0]`.

  Requires the optional `pystoi` package (`pip install "wavenet-coding[eval]"`).
  Returns `float("nan")` if `pystoi` is not installed.
  """
  if stoi_fn is None:
    return float("nan")
  ref = np.asarray(reference, dtype=np.float32).reshape(-1)
  deg = np.asarray(degraded, dtype=np.float32).reshape(-1)
  length = min(ref.size, deg.size)
  if length == 0:
    return 0.0
  ref = ref[:length]
  deg = deg[:length]
  if length < 9600:
    reps = int(np.ceil(9600.0 / float(length)))
    ref = np.tile(ref, reps)[:9600]
    deg = np.tile(deg, reps)[:9600]
  try:
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", category=RuntimeWarning)
      score = float(stoi_fn(ref, deg, sample_rate, extended=False))
    return float(np.clip(score, 0.0, 1.0))
  except Exception:
    return 0.0


def compute_f0_rmse_hz(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 16000,
) -> float:
  """Computes fundamental frequency (F0) RMSE in Hz over voiced frames."""
  ref = np.asarray(reference, dtype=np.float64).reshape(-1)
  deg = np.asarray(degraded, dtype=np.float64).reshape(-1)
  length = min(ref.size, deg.size)
  win_len = int(0.030 * sample_rate)
  hop_len = int(0.020 * sample_rate)
  if length < win_len:
    return 0.0

  min_lag = int(sample_rate / 400.0)
  max_lag = int(sample_rate / 60.0)
  min_e = max(1e-7, 1e-3 * float(np.max(ref[:length] ** 2)))
  sq_errors: List[float] = []

  for start in range(0, length - win_len + 1, hop_len):
    r_seg = ref[start:start + win_len]
    d_seg = deg[start:start + win_len]
    if np.mean(r_seg * r_seg) < min_e or np.mean(d_seg * d_seg) < min_e:
      continue
    r_ac = np.correlate(r_seg, r_seg, mode="full")[win_len - 1:]
    d_ac = np.correlate(d_seg, d_seg, mode="full")[win_len - 1:]
    r_sub = r_ac[min_lag:max_lag + 1] / (r_ac[0] + 1e-12)
    d_sub = d_ac[min_lag:max_lag + 1] / (d_ac[0] + 1e-12)
    if np.max(r_sub) < 0.35 or np.max(d_sub) < 0.30:
      continue
    f0_r = float(sample_rate) / float(min_lag + int(np.argmax(r_sub)))
    f0_d = float(sample_rate) / float(min_lag + int(np.argmax(d_sub)))
    sq_errors.append((f0_r - f0_d) ** 2)

  if not sq_errors:
    return 0.0
  return float(np.sqrt(np.mean(sq_errors)))


def compute_objective_mos_lqo(
    reference: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 16000,
) -> float:
  """Alias for `compute_pesq_wb_mos_lqo` (ITU-T P.862.2 wideband PESQ)."""
  return compute_pesq_wb_mos_lqo(reference, degraded, sample_rate=sample_rate)


def compute_eer_from_scores(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
) -> Tuple[float, float]:
  """Computes Equal Error Rate (EER) and threshold from similarity scores."""
  gen = np.asarray(genuine_scores, dtype=np.float64).reshape(-1)
  imp = np.asarray(impostor_scores, dtype=np.float64).reshape(-1)
  if gen.size == 0 or imp.size == 0:
    return 0.5, 0.0

  all_scores = np.concatenate([gen, imp])
  thresholds = np.linspace(
      float(np.min(all_scores)) - 1e-4,
      float(np.max(all_scores)) + 1e-4,
      1000,
  )
  far = np.mean(imp[:, np.newaxis] >= thresholds[np.newaxis, :], axis=0)
  frr = np.mean(gen[:, np.newaxis] < thresholds[np.newaxis, :], axis=0)
  best_idx = int(np.argmin(np.abs(far - frr)))
  best_eer = float(0.5 * (far[best_idx] + frr[best_idx]))
  best_thresh = float(thresholds[best_idx])
  return best_eer, best_thresh


def evaluate_speaker_verification_eer(
    embeddings: np.ndarray,
    speaker_ids: List[str],
    num_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
  """Evaluates speaker verification EER (%) and 95% bootstrap CI (Sec. 3.4)."""
  emb = np.asarray(embeddings, dtype=np.float64)
  norms = np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
  emb = emb / norms

  n = emb.shape[0]
  genuine_scores: List[float] = []
  impostor_scores: List[float] = []

  for i in range(n):
    for j in range(i + 1, n):
      sim = float(np.dot(emb[i], emb[j]))
      if speaker_ids[i] == speaker_ids[j]:
        genuine_scores.append(sim)
      else:
        impostor_scores.append(sim)

  gen_arr = np.asarray(genuine_scores, dtype=np.float64)
  imp_arr = np.asarray(impostor_scores, dtype=np.float64)
  eer, thresh = compute_eer_from_scores(gen_arr, imp_arr)

  rng = np.random.default_rng(seed)
  boot_eers: List[float] = []
  if gen_arr.size >= 2 and imp_arr.size >= 2:
    for _ in range(num_bootstrap):
      g_boot = rng.choice(gen_arr, size=gen_arr.size, replace=True)
      i_boot = rng.choice(imp_arr, size=imp_arr.size, replace=True)
      b_eer, _ = compute_eer_from_scores(g_boot, i_boot)
      boot_eers.append(b_eer * 100.0)
    ci_low = float(np.percentile(boot_eers, 2.5))
    ci_high = float(np.percentile(boot_eers, 97.5))
  else:
    ci_low = eer * 100.0
    ci_high = eer * 100.0

  return {
      "eer_percent": float(eer * 100.0),
      "eer_ci95_low_percent": ci_low,
      "eer_ci95_high_percent": ci_high,
      "ci_95_low_percent": ci_low,
      "ci_95_high_percent": ci_high,
      "num_genuine_pairs": int(gen_arr.size),
      "num_impostor_pairs": int(imp_arr.size),
      "threshold": float(thresh),
      "mean_genuine_cosine": float(np.mean(gen_arr)) if gen_arr.size else 0.0,
      "mean_impostor_cosine": float(np.mean(imp_arr)) if imp_arr.size else 0.0,
  }


def evaluate_triangle_speaker_discriminability(
    original_embeddings: np.ndarray,
    w_wo_embeddings: np.ndarray,
    w_w_embeddings: np.ndarray,
    speaker_ids: Optional[List[str]] = None,
) -> Dict[str, float]:
  """Evaluates Section 3.4 Embedding-Space Odd-One-Out Triangle Test.

  When `speaker_ids` is provided with >= 3 distinct utterances per speaker,
  implements the exact cross-utterance Section 3.4 triangle protocol:
    - Each trial draws 3 DIFFERENT utterances `(a, b, c)` of the same speaker.
    - Half of trials present `(W_w[a], W_w[b], W_wo[c])` (outlier = `c`);
      the other half present `(W_wo[a], W_wo[b], W_w[c])` (outlier = `c`).
    - The verifier selects the utterance with the largest sum of cosine
      distances to the other two utterances (random chance = `33.33%`).
    - Also computes cross-utterance speaker cosine similarity
      `cos(Orig[a], W_w[b])` vs `cos(Orig[a], W_wo[b])` for `a != b`.

  Falls back to same-index `(Orig[i], W_w[i], W_wo[i])` when `speaker_ids`
  is omitted or has fewer than 3 utterances per speaker.
  """
  orig = np.asarray(original_embeddings, dtype=np.float64)
  orig = orig / (np.linalg.norm(orig, axis=-1, keepdims=True) + 1e-12)
  w_wo = np.asarray(w_wo_embeddings, dtype=np.float64)
  w_wo = w_wo / (np.linalg.norm(w_wo, axis=-1, keepdims=True) + 1e-12)
  w_w = np.asarray(w_w_embeddings, dtype=np.float64)
  w_w = w_w / (np.linalg.norm(w_w, axis=-1, keepdims=True) + 1e-12)

  # Cross-utterance Section 3.4 triangle protocol when >= 3 utts/speaker exist
  cross_hits: List[float] = []
  cross_cos_o_w: List[float] = []
  cross_cos_o_wo: List[float] = []
  cross_abx: List[float] = []
  if speaker_ids is not None and len(speaker_ids) == len(orig):
    by_spk: Dict[str, List[int]] = {}
    for idx, spk in enumerate(speaker_ids):
      by_spk.setdefault(str(spk), []).append(idx)
    for idxs in by_spk.values():
      if len(idxs) >= 2:
        for i_pos, a in enumerate(idxs):
          for j_pos, b in enumerate(idxs):
            if i_pos == j_pos:
              continue
            s_ow = float(np.dot(orig[a], w_w[b]))
            s_owo = float(np.dot(orig[a], w_wo[b]))
            cross_cos_o_w.append(s_ow)
            cross_cos_o_wo.append(s_owo)
            cross_abx.append(1.0 if s_ow > s_owo else 0.0)
      if len(idxs) >= 3:
        m = len(idxs)
        for i_a in range(m):
          for i_b in range(i_a + 1, m):
            for i_c in range(m):
              if i_c == i_a or i_c == i_b:
                continue
              a, b, c = idxs[i_a], idxs[i_b], idxs[i_c]
              for pair_src, odd_src in ((w_w, w_wo), (w_wo, w_w)):
                v0, v1, v2 = pair_src[a], pair_src[b], odd_src[c]
                d01 = 1.0 - float(np.dot(v0, v1))
                d02 = 1.0 - float(np.dot(v0, v2))
                d12 = 1.0 - float(np.dot(v1, v2))
                sums = [d01 + d02, d01 + d12, d02 + d12]
                cross_hits.append(1.0 if int(np.argmax(sums)) == 2 else 0.0)

  if cross_hits:
    mean_o_w = float(np.mean(cross_cos_o_w))
    mean_o_wo = float(np.mean(cross_cos_o_wo))
    mean_wo_w = float(np.mean(np.sum(w_w * w_wo, axis=-1)))
    tri_rate = float(np.mean(cross_hits))
    abx_rate = float(np.mean(cross_abx))
    num_trials = len(cross_hits)
  else:
    sim_o_wo = np.sum(orig * w_wo, axis=-1)
    sim_o_w = np.sum(orig * w_w, axis=-1)
    sim_wo_w = np.sum(w_w * w_wo, axis=-1)
    d_orig_wo = 1.0 - sim_o_wo
    d_orig_w = 1.0 - sim_o_w
    d_w_wo = 1.0 - sim_wo_w
    hits = (d_orig_wo > d_orig_w) & (d_orig_wo > d_w_wo)
    mean_o_w = float(np.mean(sim_o_w))
    mean_o_wo = float(np.mean(sim_o_wo))
    mean_wo_w = float(np.mean(sim_wo_w))
    tri_rate = float(np.mean(hits))
    abx_rate = float(np.mean(d_orig_w < d_orig_wo))
    num_trials = int(len(orig))

  return {
      "protocol": (
          "cross_utterance_3afc_paper_sec3_4"
          if cross_hits
          else "same_utterance_3afc_fallback"
      ),
      "num_triangle_trials": int(num_trials),
      "mean_cosine_orig_vs_w_wo": mean_o_wo,
      "mean_cosine_orig_vs_w_w": mean_o_w,
      "mean_cosine_w_wo_vs_w_w": mean_wo_w,
      "mean_cosine_advantage": float(mean_o_w - mean_o_wo),
      "embedding_odd_one_out_identification_percent": float(tri_rate * 100.0),
      "triangle_test_identification_percent": float(tri_rate * 100.0),
      "triangle_accuracy_percent": float(tri_rate * 100.0),
      "abx_preference_percent": float(abx_rate * 100.0),
      "abx_preference_w_w_over_w_wo_percent": float(abx_rate * 100.0),
      "random_chance_baseline_percent": 33.33,
  }
