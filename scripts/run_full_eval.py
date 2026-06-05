#!/usr/bin/env python3
"""
Run the Go evaluation binary across the full HuggingFace test set in batches
so the total disk footprint stays below ~300 MB at any time.

Usage (from project root):
  /path/to/smart-turn/venv/bin/python3 scripts/run_full_eval.py

Options:
  --batch-size  500      samples per batch (default 500)
  --dataset     pipecat-ai/smart-turn-data-v3.2-test
  --binary      ./evaluate
  --lib         runtime/libonnxruntime.so.1.26.0
  --model       models/smart-turn-v3.2-cpu.onnx
  --out         testdata/full_results.json
"""

import argparse
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--dataset", default="pipecat-ai/smart-turn-data-v3.2-test")
    p.add_argument("--binary", default="./evaluate")
    p.add_argument("--lib", default="runtime/libonnxruntime.so.1.26.0")
    p.add_argument("--model", default="models/smart-turn-v3.2-cpu.onnx")
    p.add_argument("--out", default="testdata/full_results.json")
    return p.parse_args()


def save_batch(batch, tmpdir):
    """Write audio .f32 files + manifest.json for one batch."""
    manifest = []
    for i, sample in enumerate(batch):
        sid = sample.get("id", str(i))
        label = bool(sample["endpoint_bool"])
        language = sample.get("language", "unknown")

        raw = sample["audio"]["bytes"]
        audio, _ = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        out_path = os.path.join(tmpdir, f"{sid}.f32")
        with open(out_path, "wb") as f:
            f.write(struct.pack(f"<{len(audio)}f", *audio))

        manifest.append({"id": sid, "label": label, "language": language, "n_samples": len(audio)})

    with open(os.path.join(tmpdir, "manifest.json"), "w") as f:
        json.dump(manifest, f)


def run_evaluate(binary, lib, model, fixtures_dir, stats_path):
    """Run the Go evaluate binary on one batch; returns True on success."""
    result = subprocess.run(
        [binary, "-lib", lib, "-model", model, "-fixtures", fixtures_dir, "-out", stats_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"  WARN evaluate failed:\n{result.stderr}", file=sys.stderr)
        return False
    return True


def accumulate(global_stats, batch_stats):
    """Merge a batch result dict into the running global_stats dict."""
    for key in ("tp", "tn", "fp", "fn"):
        global_stats[key] = global_stats.get(key, 0) + batch_stats.get(key, 0)

    for lang, ls in batch_stats.get("by_language", {}).items():
        g = global_stats.setdefault("by_language", {}).setdefault(lang, {"tp": 0, "tn": 0, "fp": 0, "fn": 0})
        for key in ("tp", "tn", "fp", "fn"):
            g[key] += ls.get(key, 0)


def safe_div(a, b):
    return a / b if b else float("nan")


def compute_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn
    acc = safe_div(tp + tn, total)
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1 = safe_div(2 * prec * rec, prec + rec)
    return {"total": total, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def print_summary(global_stats):
    tp, tn, fp, fn = global_stats["tp"], global_stats["tn"], global_stats["fp"], global_stats["fn"]
    m = compute_metrics(tp, tn, fp, fn)

    sep = "─" * 52
    print(f"\n{sep}")
    print(f"{'Total':<12} {m['total']:>6}")
    print(f"{'Accuracy':<12} {m['accuracy']:>6.4f}")
    print(f"{'Precision':<12} {m['precision']:>6.4f}")
    print(f"{'Recall':<12} {m['recall']:>6.4f}")
    print(f"{'F1':<12} {m['f1']:>6.4f}")
    print(f"\nConfusion matrix:")
    print(f"  TP {tp:<6}  FP {fp:<6}")
    print(f"  FN {fn:<6}  TN {tn:<6}")

    langs = sorted(global_stats.get("by_language", {}).keys())
    if langs:
        print(f"\nBy language:")
        print(f"  {'lang':<8}  {'total':>6}  {'acc':>6}  {'F1':>6}")
        for lang in langs:
            ls = global_stats["by_language"][lang]
            lm = compute_metrics(ls["tp"], ls["tn"], ls["fp"], ls["fn"])
            print(f"  {lang:<8}  {lm['total']:>6}  {lm['accuracy']:>6.4f}  {lm['f1']:>6.4f}")
    print(sep)

    return m


def main():
    args = parse_args()

    try:
        from datasets import load_dataset, Audio
    except ImportError:
        print("ERROR: 'datasets' library not found.", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(args.binary):
        print(f"ERROR: binary not found at {args.binary}", file=sys.stderr)
        print("Run: go build ./cmd/evaluate/", file=sys.stderr)
        sys.exit(1)

    print(f"Loading dataset {args.dataset} ...")
    ds = load_dataset(args.dataset, split="train")
    ds = ds.cast_column("audio", Audio(decode=False))
    total = len(ds)
    n_batches = math.ceil(total / args.batch_size)
    print(f"Dataset: {total} samples, {n_batches} batches of {args.batch_size}\n")

    checkpoint_path = args.out + ".checkpoint.json"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Resume from checkpoint if it exists
    start_batch = 0
    global_stats = {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "by_language": {}}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            ckpt = json.load(f)
        start_batch = ckpt["next_batch"]
        global_stats = ckpt["stats"]
        done_so_far = start_batch * args.batch_size
        print(f"Resuming from checkpoint: batch {start_batch}/{n_batches} ({done_so_far} samples done)\n")

    for batch_idx in range(start_batch, n_batches):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, total)
        batch = ds.select(range(start, end))

        tmpdir = tempfile.mkdtemp(prefix="smartturn_eval_")
        stats_path = os.path.join(tmpdir, "stats.json")

        try:
            save_batch(batch, tmpdir)
            ok = run_evaluate(args.binary, args.lib, args.model, tmpdir, stats_path)
            if ok and os.path.exists(stats_path):
                raw = open(stats_path).read().strip()
                if raw:
                    batch_stats = json.loads(raw)
                    accumulate(global_stats, batch_stats)
                else:
                    print(f"  WARN batch {batch_idx+1}: empty stats, skipping")
            else:
                print(f"  WARN batch {batch_idx+1}: evaluate failed, skipping")

            done = end
            acc_so_far = safe_div(
                global_stats["tp"] + global_stats["tn"],
                global_stats["tp"] + global_stats["tn"] + global_stats["fp"] + global_stats["fn"]
            )
            print(f"[batch {batch_idx+1:3d}/{n_batches}]  samples {done}/{total}"
                  f"  running acc={acc_so_far:.4f}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        # Save checkpoint after every batch
        with open(checkpoint_path, "w") as f:
            json.dump({"next_batch": batch_idx + 1, "stats": global_stats}, f)

    # Final metrics
    tp, tn, fp, fn = global_stats["tp"], global_stats["tn"], global_stats["fp"], global_stats["fn"]
    final = compute_metrics(tp, tn, fp, fn)
    final["by_language"] = {}
    for lang, ls in global_stats.get("by_language", {}).items():
        lm = compute_metrics(ls["tp"], ls["tn"], ls["fp"], ls["fn"])
        final["by_language"][lang] = lm

    with open(args.out, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\nFull results written to {args.out}")

    # Remove checkpoint on clean completion
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print_summary(global_stats)


if __name__ == "__main__":
    main()
