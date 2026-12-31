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

"""End-to-end single-utterance encoding and decoding CLI."""

import argparse
import json
import os
import soundfile as sf

from wavenet_coding import dataset
from wavenet_coding import evaluation
from wavenet_coding import inference


def parse_args() -> argparse.Namespace:
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(
      description="Encode and decode speech with WaveNet speech coder."
  )
  parser.add_argument(
      "--action",
      type=str,
      default="roundtrip",
      choices=["roundtrip", "encode", "decode"],
      help=(
          "Action to perform: 'roundtrip' (.wav -> .wav), 'encode' (.wav -> "
          ".bin), or 'decode' (.bin -> .wav)."
      ),
  )
  parser.add_argument(
      "--input_wav",
      type=str,
      default="",
      help="Path to input .wav or .flac audio file.",
  )
  parser.add_argument(
      "--output_wav",
      type=str,
      default="",
      help="Path where reconstructed 16 kHz .wav will be written.",
  )
  parser.add_argument(
      "--bitstream",
      "--output_bin",
      "--input_bin",
      dest="bitstream",
      type=str,
      default="",
      help="Path to binary .bin bitstream file (for encode, decode, or save).",
  )
  parser.add_argument(
      "--mode",
      type=str,
      default="parametric",
      choices=["parametric", "waveform", "hybrid"],
      help=(
          "Coding mode: 'parametric' (2.4 kb/s), 'waveform' (closed-loop), "
          "or 'hybrid' (mode-switching)."
      ),
  )
  parser.add_argument(
      "--model_dir",
      type=str,
      default="",
      help=(
          "Optional path to pretrained model directory (or parent directory "
          "containing model subdirs when --mode=hybrid)."
      ),
  )
  parser.add_argument(
      "--waveform_model_dir",
      type=str,
      default="",
      help="Optional path to WW model directory for --mode=hybrid.",
  )
  parser.add_argument(
      "--parametric_model_dir",
      type=str,
      default="",
      help="Optional path to WP model directory for --mode=hybrid.",
  )
  parser.add_argument(
      "--temperature",
      type=float,
      default=0.85,
      help="Sampling temperature for autoregressive parametric synthesis.",
  )
  parser.add_argument(
      "--max_seconds",
      type=float,
      default=None,
      help="Optional maximum audio duration in seconds (default: full audio).",
  )
  return parser.parse_args()


def _load_waveform_codec(model_dir: str) -> inference.WaveNetWaveformCodec:
  if model_dir and os.path.exists(
      os.path.join(model_dir, "model.safetensors")
  ):
    return inference.WaveNetWaveformCodec.from_pretrained(model_dir)
  return inference.WaveNetWaveformCodec()


def _load_parametric_codec(
    model_dir: str,
) -> inference.WaveNetParametricCodec:
  if model_dir and os.path.exists(
      os.path.join(model_dir, "model.safetensors")
  ):
    return inference.WaveNetParametricCodec.from_pretrained(model_dir)
  return inference.WaveNetParametricCodec()


def _load_hybrid_codec(
    args: argparse.Namespace,
) -> inference.HybridModeSwitchingCodec:
  ww_dir = args.waveform_model_dir
  wp_dir = args.parametric_model_dir
  if not ww_dir and args.model_dir:
    cand = os.path.join(args.model_dir, "wavenet_waveform_coder")
    if os.path.exists(os.path.join(cand, "model.safetensors")):
      ww_dir = cand
  if not wp_dir and args.model_dir:
    for sub in (
        "wavenet_parametric_2400_speaker_overlapping",
        "wavenet_parametric_2400_speaker_independent",
    ):
      cand = os.path.join(args.model_dir, sub)
      if os.path.exists(os.path.join(cand, "model.safetensors")):
        wp_dir = cand
        break
    if not wp_dir and os.path.exists(
        os.path.join(args.model_dir, "model.safetensors")
    ):
      wp_dir = args.model_dir
  return inference.HybridModeSwitchingCodec(
      waveform_codec=_load_waveform_codec(ww_dir),
      parametric_codec=_load_parametric_codec(wp_dir),
  )


def main() -> None:
  """Main entry point."""
  args = parse_args()

  if args.action == "decode":
    if not args.bitstream or not os.path.exists(args.bitstream):
      raise ValueError("A valid --bitstream (.bin) file is required.")
    if not args.output_wav:
      raise ValueError("--output_wav is required when --action=decode.")
    with open(args.bitstream, "rb") as bf:
      raw_bytes = bf.read()
    if args.mode == "waveform":
      codec = _load_waveform_codec(args.model_dir)
      dec = codec.decode_bitstream(raw_bytes)
      rec = dec["reconstructed_waveform"]
      summary = {
          "action": "decode",
          "mode": "waveform",
          "bitstream_bytes": len(raw_bytes),
          "output_samples": int(rec.size),
      }
    else:
      codec = _load_parametric_codec(args.model_dir)
      dec = codec.decode_bitstream(raw_bytes, temperature=args.temperature)
      rec = dec["reconstructed_waveform"]
      summary = {
          "action": "decode",
          "mode": "parametric",
          "bitstream_bytes": len(raw_bytes),
          "output_samples": int(rec.size),
          "bitrate_kbps": 2.4,
      }
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_wav)), exist_ok=True
    )
    sf.write(args.output_wav, rec, 16000)
    print(json.dumps(summary, indent=2))
    return

  if not args.input_wav:
    raise ValueError("--input_wav is required for encode or roundtrip.")
  wav = dataset.load_audio_16k(args.input_wav, max_seconds=args.max_seconds)
  n_frames = max(1, wav.size // 160)
  wav = wav[:n_frames * 160]

  if args.action == "encode":
    if not args.bitstream:
      raise ValueError("--bitstream (.bin) is required when --action=encode.")
    if args.mode == "waveform":
      codec = _load_waveform_codec(args.model_dir)
      bs = codec.encode_bitstream(wav)
    else:
      codec = _load_parametric_codec(args.model_dir)
      bs = codec.encode(wav)["bitstream"]
    os.makedirs(
        os.path.dirname(os.path.abspath(args.bitstream)), exist_ok=True
    )
    with open(args.bitstream, "wb") as bf:
      bf.write(bs)
    summary = {
        "action": "encode",
        "mode": args.mode,
        "bitstream_path": args.bitstream,
        "bitstream_bytes": len(bs),
    }
    print(json.dumps(summary, indent=2))
    return

  if args.mode == "waveform":
    codec = _load_waveform_codec(args.model_dir)
    result = codec.encode_and_decode(wav, run_arithmetic_coder=True)
    rec = result["reconstructed_waveform"]
    summary = {
        "mode": "waveform",
        "rate_metrics": result["rate_metrics"],
        "lossless_exact_match": result["lossless_exact_match"],
        "pesq_wb_mos_lqo": evaluation.compute_pesq_wb_mos_lqo(wav, rec),
        "stoi": evaluation.compute_stoi(wav, rec),
    }
  elif args.mode == "hybrid":
    codec = _load_hybrid_codec(args)
    result = codec.encode_and_decode(wav, temperature=args.temperature)
    rec = result["reconstructed_waveform"]
    summary = {
        "mode": "hybrid",
        "average_bitrate_kbps": result["average_bitrate_kbps"],
        "waveform_frame_fraction": result["waveform_frame_fraction"],
        "pesq_wb_mos_lqo": evaluation.compute_pesq_wb_mos_lqo(wav, rec),
        "stoi": evaluation.compute_stoi(wav, rec),
    }
  else:
    codec = _load_parametric_codec(args.model_dir)
    result = codec.encode_and_decode(wav, temperature=args.temperature)
    rec = result["reconstructed_waveform"]
    summary = {
        "mode": "parametric",
        "bitrate_kbps": 2.4,
        "conditional_rate_metrics": result["conditional_rate_metrics"],
        "pesq_wb_mos_lqo": evaluation.compute_pesq_wb_mos_lqo(wav, rec),
        "stoi": evaluation.compute_stoi(wav, rec),
        "mcd_db": evaluation.compute_mel_cepstral_distortion_db(wav, rec),
        "lsd_db": evaluation.compute_log_spectral_distance_db(wav, rec),
        "high_band_energy_ratio_percent": (
            evaluation.compute_high_band_energy_ratio(rec) * 100.0
        ),
    }

  if args.bitstream and "bitstream" in result:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.bitstream)), exist_ok=True
    )
    with open(args.bitstream, "wb") as bf:
      bf.write(result["bitstream"])
    summary["bitstream_bytes"] = len(result["bitstream"])

  if args.output_wav:
    os.makedirs(
        os.path.dirname(os.path.abspath(args.output_wav)), exist_ok=True
    )
    sf.write(args.output_wav, rec, 16000)
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
