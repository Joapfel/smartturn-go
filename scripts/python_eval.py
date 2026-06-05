#!/usr/bin/env python3
"""
Run the Python reference pipeline (WhisperFeatureExtractor + ONNX) against
the full pipecat-ai/smart-turn-data-v3.2-test dataset.

Outputs testdata/python_results.json with the same schema as full_results.json
so the two can be compared side by side in EVALUATION.md.

Usage (from project root):
  /path/to/smart-turn/venv/bin/python3 scripts/python_eval.py
"""

import argparse
import io
import json
import math
import os
import sys

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="pipecat-ai/smart-turn-data-v3.2-test")
    p.add_argument("--model", default="models/smart-turn-v3.2-cpu.onnx")
    p.add_argument("--out", default="testdata/python_results.json")
    p.add_argument("--batch-size", type=int, default=100)
    return p.parse_args()


def safe_div(a, b):
    return a / b if b else float("nan")


def compute_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn
    acc  = safe_div(tp + tn, total)
    prec = safe_div(tp, tp + fp)
    rec  = safe_div(tp, tp + fn)
    f1   = safe_div(2 * prec * rec, prec + rec)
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


def main():
    args = parse_args()

    try:
        from datasets import load_dataset, Audio
        from transformers import WhisperFeatureExtractor
        from transformers.audio_utils import spectrogram, window_function
        import onnxruntime as ort
    except ImportError as e:
        print(f"ERROR: missing dependency — {e}", file=sys.stderr)
        print("Run with the smart-turn venv", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"ERROR: model not found at {args.model}", file=sys.stderr)
        sys.exit(1)

    # Feature extractor and ONNX session
    fe = WhisperFeatureExtractor(chunk_length=8)
    window = window_function(fe.n_fft, "hann", periodic=True)
    sess_opts = ort.SessionOptions()
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"],
                                sess_options=sess_opts)

    def extract_features(audio_array):
        """Replicate the Python WhisperFeatureExtractor pipeline."""
        max_samples = 8 * 16000
        padded = np.zeros(max_samples, dtype=np.float32)
        n = min(len(audio_array), max_samples)
        # Take the last max_samples if longer (matches Go behaviour)
        padded[:n] = np.array(audio_array, dtype=np.float32)[-max_samples:][:max_samples]

        log_spec = spectrogram(
            padded, window,
            frame_length=fe.n_fft,
            hop_length=fe.hop_length,
            power=2.0,
            mel_filters=np.array(fe.mel_filters),
            mel_floor=1e-10,
            log_mel="log10",
        )
        log_spec = log_spec[:, :-1]
        log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.astype(np.float32)

    def predict(audio_array):
        feats = extract_features(audio_array)[np.newaxis]  # (1, 80, 800)
        out = sess.run(None, {"input_features": feats})
        return float(out[0][0][0])

    # Load dataset
    print(f"Loading {args.dataset} ...")
    ds = load_dataset(args.dataset, split="train")
    ds = ds.cast_column("audio", Audio(decode=False))
    total = len(ds)
    print(f"Dataset: {total} samples\n")

    global_stats = {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "by_language": {}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    import soundfile as sf
    checkpoint_path = args.out + ".checkpoint.json"

    # Resume from checkpoint if available
    start = 0
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            ckpt = json.load(f)
        start = ckpt["next_idx"]
        global_stats = ckpt["stats"]
        print(f"Resuming from checkpoint at sample {start}\n")

    for i in range(start, total):
        sample = ds[i]
        label = bool(sample["endpoint_bool"])
        lang  = sample.get("language", "unknown")

        try:
            raw = sample["audio"]["bytes"]
            audio, _ = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            prob = predict(audio)
        except Exception as e:
            print(f"  WARN sample {i}: {e}", file=sys.stderr)
            continue

        predicted = prob > 0.5
        if predicted and label:
            global_stats["tp"] += 1
        elif not predicted and not label:
            global_stats["tn"] += 1
        elif predicted and not label:
            global_stats["fp"] += 1
        else:
            global_stats["fn"] += 1

        ls = global_stats.setdefault("by_language", {}).setdefault(
            lang, {"tp": 0, "tn": 0, "fp": 0, "fn": 0})
        if predicted and label:
            ls["tp"] += 1
        elif not predicted and not label:
            ls["tn"] += 1
        elif predicted and not label:
            ls["fp"] += 1
        else:
            ls["fn"] += 1

        if (i + 1) % 500 == 0 or (i + 1) == total:
            tp, tn, fp, fn = global_stats["tp"], global_stats["tn"], global_stats["fp"], global_stats["fn"]
            acc = safe_div(tp + tn, tp + tn + fp + fn)
            print(f"[{i+1:6d}/{total}]  running acc={acc:.4f}")

            # Checkpoint
            with open(checkpoint_path, "w") as f:
                json.dump({"next_idx": i + 1, "stats": global_stats}, f)

    # Final results
    tp, tn, fp, fn = global_stats["tp"], global_stats["tn"], global_stats["fp"], global_stats["fn"]
    final = compute_metrics(tp, tn, fp, fn)
    final["by_language"] = {}
    for lang, ls in global_stats.get("by_language", {}).items():
        final["by_language"][lang] = compute_metrics(ls["tp"], ls["tn"], ls["fp"], ls["fn"])

    with open(args.out, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\nResults written to {args.out}")

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print_summary(global_stats)


if __name__ == "__main__":
    main()
