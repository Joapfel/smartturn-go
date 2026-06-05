#!/usr/bin/env python3
"""
Download a subset of pipecat-ai/smart-turn-data-v3.2-test from HuggingFace
and write fixtures consumed by cmd/evaluate.

Each fixture:
  testdata/hf_fixtures/{id}.f32        raw little-endian float32 audio at 16 kHz
  testdata/hf_fixtures/manifest.json   [{id, label, language, n_samples}, ...]

Usage:
  python3 scripts/download_hf_fixtures.py [--n 20] [--dataset ...] [--out ...]

Run from the project root with the smart-turn venv:
  /path/to/smart-turn/venv/bin/python3 scripts/download_hf_fixtures.py --n 20
"""

import argparse
import json
import os
import struct
import sys

import io

import numpy as np
import soundfile as sf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20,
                   help="Number of samples to download (-1 = all)")
    p.add_argument("--dataset", default="pipecat-ai/smart-turn-data-v3.2-test")
    p.add_argument("--out", default="testdata/hf_fixtures")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' library not found.", file=sys.stderr)
        print("Run with: /path/to/smart-turn/venv/bin/python3", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    print(f"Loading dataset {args.dataset} ...")
    from datasets import Audio
    ds = load_dataset(args.dataset, split="train")
    # Disable torchcodec / automatic decoding — decode manually with soundfile
    ds = ds.cast_column("audio", Audio(decode=False))

    if args.n != -1:
        ds = ds.shuffle(seed=args.seed).select(range(min(args.n, len(ds))))

    total = len(ds)
    print(f"Writing {total} samples to {args.out}/")

    manifest = []

    for i, sample in enumerate(ds):
        sid = sample.get("id", str(i))
        label = bool(sample["endpoint_bool"])
        language = sample.get("language", "unknown")

        # Decode audio bytes with soundfile (avoids torchcodec / FFmpeg dependency)
        raw = sample["audio"]["bytes"]
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)  # stereo → mono
        n_samples = len(audio)

        # Write raw little-endian float32
        out_path = os.path.join(args.out, f"{sid}.f32")
        with open(out_path, "wb") as f:
            f.write(struct.pack(f"<{n_samples}f", *audio))

        manifest.append({
            "id": sid,
            "label": label,
            "language": language,
            "n_samples": n_samples,
        })

        if (i + 1) % max(1, total // 20) == 0 or (i + 1) == total:
            print(f"  {i+1}/{total}  id={sid}  lang={language}  label={label}  samples={n_samples}")

    manifest_path = os.path.join(args.out, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone. manifest → {manifest_path}")
    print(f"Run: go run cmd/evaluate/main.go -fixtures {args.out}")


if __name__ == "__main__":
    main()
