# AGENTS.md — smartturn-go

Context and conventions for AI agents working on this codebase.

---

## What this project does

Real-time turn-end detection in Go. The pipeline is:

1. **Microphone** → 512-sample chunks at 16 kHz mono via PortAudio
2. **Silero VAD** → speech probability per chunk; gates segment recording
3. **Segment buffer** → accumulates speech (with pre-speech context), ends on 1 s silence or 8 s cap
4. **WhisperFeatureExtractor** → converts segment audio to an [80 × 800] log-mel spectrogram
5. **ONNX classifier** → outputs P(complete) — whether the speaker has finished their turn

---

## Key design decision: feature extraction

The ONNX model (`smart-turn-v3.2-cpu.onnx`) was trained with HuggingFace's `WhisperFeatureExtractor`. The Go code in `internal/audio/` is a faithful reimplementation of that Python pipeline. **Do not change the feature extraction parameters** without also retraining the model.

Critical parameters:
- `FFTSize = 400` (n_fft = win_length — no window centering)
- `HopSize = 160` (10 ms)
- `MaxSamples = 128000` (8 seconds)
- `NumFrames = 800` (8 s × 100 fps)
- Slaney mel scale (`htk=False`, `norm="slaney"`)
- Normalization: `log10(mel)`, clamp to `max - 8`, then `(x + 4) / 4`
- Padding: **reflect** (`pad_mode="reflect"`), not zero/constant

Python reference:
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py
- https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py

The parity test in `internal/audio/compare_test.go` must pass (max diff < 0.05; currently ~1e-6) after any change to the audio package:

```bash
go test ./internal/audio/ -run TestFeatureParity -v
```

To regenerate the reference JSON (e.g. after a deliberate pipeline change):

```bash
cd smart-turn/tools && python3 feature_dump.py
```

---

## ONNX runtime version pinning

`onnxruntime_go` version and the `libonnxruntime` shared library **must be compatible at the C API level**:

| onnxruntime_go | C API requested | Min libonnxruntime |
|---|---|---|
| v1.31.0 | 26 | 1.26.x |

The `runtime/libonnxruntime.so.1.26.0` file in the repo satisfies this. The `-lib` flag in `cmd/smartturn/main.go` points to it by default. Do not upgrade `onnxruntime_go` without also supplying a matching shared library.

If you see `The requested API version [N] is not available`, the library and Go module are mismatched. Check the `ORT_API_VERSION` define in the module's bundled `onnxruntime_c_api.h`:

```bash
grep "^#define ORT_API_VERSION" $(go env GOPATH)/pkg/mod/github.com/yalue/onnxruntime_go@<version>/onnxruntime_c_api.h
```

---

## Silero VAD internals

`internal/vad/vad.go` wraps the Silero VAD ONNX model. Important details:

- Input shape: `[1, 576]` — 64-sample context window prepended to each 512-sample chunk
- After each call the context is updated to the **last 64 samples of the current chunk**
- LSTM state (`state → stateN`) is propagated between calls; the backing slices are shared with the pre-allocated tensors, so `copy(stateData, stateNData)` is sufficient
- State is reset every ~5 s (`resetChunks = 156`) to prevent drift on long silences
- The model has mixed input types (`float32` input/state, `int64` sr scalar) — uses `ort.NewAdvancedSession` with `[]ort.Value`

---

## Module structure

The repository has **two Go modules**:

- `.` — `github.com/Joapfel/smartturn-go` — the library (no PortAudio)
- `cmd/smartturn/` — `github.com/Joapfel/smartturn-go/cmd/smartturn` — the binary (adds PortAudio)

`go.work` at the root ties them together for local development. The `replace` directive in `cmd/smartturn/go.mod` makes it self-contained for builds outside a workspace.

```
internal/audio/          Feature extraction (WhisperFeatureExtractor pipeline)
internal/inference/      SmartTurnSession — wraps the classifier ONNX model
internal/vad/            SileroVAD — wraps the VAD ONNX model
smartturn/               Public API: Detector (rolling buffer) + Predictor
cmd/smartturn/
    main.go              Microphone loop, VAD gating, inference
    go.mod               Separate module — owns the PortAudio dependency
go.work                  Workspace linking both modules for local development
models/                  ONNX model files (not generated — committed assets)
runtime/                 libonnxruntime shared library
smart-turn/tools/        Python scripts including feature_dump.py (reference generator)
```

---

## Conventions

- **No comments explaining what code does** — only comments that explain *why* (non-obvious constraints, HuggingFace equivalents, version pinning rationale).
- Pre-allocated ONNX tensors share their backing Go slices — write into the slice, then call `session.Run()`. Do not reallocate tensors on the hot path.
- All audio is 16 kHz mono `float32` normalised to `[-1, 1]`.
- `MelEnergy` returns raw mel energies (no log). The log + normalization is applied globally in `Extract()` because the Whisper clamp (`max - 8`) requires the full frame set.
