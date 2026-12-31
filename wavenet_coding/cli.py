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

"""Console-script entry points for `pip install wavenet-coding`."""

import argparse
import json
import os
import soundfile as sf

from wavenet_coding import dataset
from wavenet_coding import evaluation
from wavenet_coding import inference


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds the argument parser for `wavenet-coding-infer`."""
  parser = argparse.ArgumentParser(
      description="Encode or decode speech with wavenet-coding."
  )
  parser.add_argument(
      "--action",
      type=str,
      default="roundtrip",
      choices=["roundtrip", "encode", "decode"],
  )
  parser.add_argument("--input_wav", type=str, default="")
  parser.add_argument("--output_wav", type=str, default="")
  parser.add_argument("--bitstream", type=str, default="")
  parser.add_argument(
      "--mode",
      type=str,
      default="parametric",
      choices=["parametric", "waveform", "hybrid"],
  )
  parser.add_argument("--model_dir", type=str, default="")
  parser.add_argument("--temperature", type=float, default=0.85)
  parser.add_argument("--max_seconds", type=float, default=None)
  return parser


def infer_main() -> None:
  """Entry point for `wavenet-coding-infer`."""
  args = build_arg_parser().parse_args()

  if args.action == "decode":
    with open(args.bitstream, "rb") as bf:
      raw_bytes = bf.read()
    if args.mode == "waveform":
      codec = (
          inference.WaveNetWaveformCodec.from_pretrained(args.model_dir)
          if args.model_dir
          else inference.WaveNetWaveformCodec()
      )
      rec = codec.decode_bitstream(raw_bytes)["reconstructed_waveform"]
    else:
      codec = (
          inference.WaveNetParametricCodec.from_pretrained(args.model_dir)
          if args.model_dir
          else inference.WaveNetParametricCodec()
      )
      rec = codec.decode_bitstream(
          raw_bytes, temperature=args.temperature
      )["reconstructed_waveform"]
    sf.write(args.output_wav, rec, 16000)
    print(json.dumps({"action": "decode", "samples": int(rec.size)}, indent=2))
    return

  wav = dataset.load_audio_16k(args.input_wav, max_seconds=args.max_seconds)
  n_frames = max(1, wav.size // 160)
  wav = wav[:n_frames * 160]

  if args.action == "encode":
    if args.mode == "waveform":
      codec = (
          inference.WaveNetWaveformCodec.from_pretrained(args.model_dir)
          if args.model_dir
          else inference.WaveNetWaveformCodec()
      )
      bs = codec.encode_bitstream(wav)
    else:
      codec = (
          inference.WaveNetParametricCodec.from_pretrained(args.model_dir)
          if args.model_dir
          else inference.WaveNetParametricCodec()
      )
      bs = codec.encode(wav)["bitstream"]
    os.makedirs(os.path.dirname(os.path.abspath(args.bitstream)), exist_ok=True)
    with open(args.bitstream, "wb") as bf:
      bf.write(bs)
    print(json.dumps({"action": "encode", "bytes": len(bs)}, indent=2))
    return

  if args.mode == "waveform":
    codec = (
        inference.WaveNetWaveformCodec.from_pretrained(args.model_dir)
        if args.model_dir
        else inference.WaveNetWaveformCodec()
    )
    res = codec.encode_and_decode(wav, run_arithmetic_coder=True)
  elif args.mode == "hybrid":
    codec = inference.HybridModeSwitchingCodec()
    res = codec.encode_and_decode(wav, temperature=args.temperature)
  else:
    codec = (
        inference.WaveNetParametricCodec.from_pretrained(args.model_dir)
        if args.model_dir
        else inference.WaveNetParametricCodec()
    )
    res = codec.encode_and_decode(wav, temperature=args.temperature)

  rec = res["reconstructed_waveform"]
  if args.output_wav:
    out_dir = os.path.dirname(os.path.abspath(args.output_wav))
    os.makedirs(out_dir, exist_ok=True)
    sf.write(args.output_wav, rec, 16000)
  print(
      json.dumps(
          {
              "mode": args.mode,
              "mcd_db": evaluation.compute_mel_cepstral_distortion_db(wav, rec),
              "lsd_db": evaluation.compute_log_spectral_distance_db(wav, rec),
          },
          indent=2,
      )
  )
