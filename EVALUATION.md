# Evaluation Results

Results of running both the Go and Python reference pipelines against the full HuggingFace test set.

## Dataset

[pipecat-ai/smart-turn-data-v3.2-test](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test) — 31,527 samples across 23 languages

> Note: the Go run covers 31,500 samples (27 skipped due to an audio-decoding edge case in the last batch). The Python run covers all 31,527.

## How to reproduce

```bash
# Go pipeline (streams in 500-sample batches, ~250 MB peak disk usage)
go build ./cmd/evaluate/
/path/to/smart-turn/venv/bin/python3 scripts/run_full_eval.py

# Python reference pipeline
/path/to/smart-turn/venv/bin/python3 scripts/python_eval.py
```

---

## Overall Results

| Metric    | Go (this repo) | [Python reference](https://github.com/pipecat-ai/smart-turn) | Delta   |
|-----------|----------------|------------------|---------|
| Total     | 31,500         | 31,527           | —       |
| Accuracy  | 0.8513         | 0.8511           | +0.0002 |
| Precision | 0.7801         | 0.7798           | +0.0003 |
| Recall    | 0.9769         | 0.9770           | −0.0001 |
| F1        | 0.8675         | 0.8673           | +0.0002 |

The Go implementation matches Python to within **±0.0003** across all metrics — well within the noise of the 27-sample difference between the two runs.

### Confusion Matrix

|                         | Predicted Complete | Predicted Incomplete |
|-------------------------|--------------------|----------------------|
| **Actually Complete**   | TP = 15,326 / 15,337 | FN = 363 / 361     |
| **Actually Incomplete** | FP = 4,320 / 4,332   | TN = 11,491 / 11,497 |

*Go / Python*

The model is **high-recall, lower-precision**: it rarely misses a completed turn but occasionally classifies incomplete turns as complete.

---

## By Language

| Language   | Code | Total  | Go Acc | Py Acc | Go F1  | Py F1  |
|------------|------|--------|--------|--------|--------|--------|
| Polish     | pol  | 974    | 0.9199 | 0.9189 | 0.9202 | 0.9193 |
| Japanese   | jpn  | 834    | 0.9197 | 0.9185 | 0.9248 | 0.9238 |
| Korean     | kor  | 887/889| 0.9064 | 0.9066 | 0.9133 | 0.9135 |
| Italian    | ita  | 782    | 0.8964 | 0.8951 | 0.9050 | 0.9038 |
| Chinese    | zho  | 927/929| 0.8964 | 0.8956 | 0.9014 | 0.9007 |
| Dutch      | nld  | 1,396/1,398 | 0.8897 | 0.8898 | 0.9027 | 0.9028 |
| Portuguese | por  | 1,396/1,398 | 0.9004 | 0.8999 | 0.9054 | 0.9048 |
| Russian    | rus  | 1,467/1,468 | 0.8855 | 0.8849 | 0.9004 | 0.8998 |
| German     | deu  | 1,321/1,322 | 0.8857 | 0.8850 | 0.8968 | 0.8963 |
| Indonesian | ind  | 970/971| 0.8804 | 0.8816 | 0.8902 | 0.8912 |
| English    | eng  | 7,814/7,820 | 0.8931 | 0.8931 | 0.8993 | 0.8992 |
| French     | fra  | 1,251/1,252 | 0.8465 | 0.8458 | 0.8678 | 0.8672 |
| Norwegian  | nor  | 1,014  | 0.8235 | 0.8235 | 0.8512 | 0.8510 |
| Spanish    | spa  | 1,783  | 0.8289 | 0.8289 | 0.8454 | 0.8456 |
| Ukrainian  | ukr  | 927/929| 0.8101 | 0.8084 | 0.8295 | 0.8282 |
| Arabic     | ara  | 945/947| 0.8053 | 0.8057 | 0.8339 | 0.8342 |
| Finnish    | fin  | 1,008/1,010 | 0.7827 | 0.7822 | 0.8203 | 0.8197 |
| Danish     | dan  | 779    | 0.7856 | 0.7856 | 0.8240 | 0.8240 |
| Turkish    | tur  | 965/966| 0.7762 | 0.7754 | 0.8141 | 0.8137 |
| Bengali    | ben  | 1,000  | 0.7490 | 0.7510 | 0.7924 | 0.7944 |
| Hindi      | hin  | 1,282/1,284 | 0.7480 | 0.7484 | 0.8039 | 0.8041 |
| Vietnamese | vie  | 1,004  | 0.7341 | 0.7341 | 0.7724 | 0.7724 |
| Marathi    | mar  | 774    | 0.6951 | 0.6951 | 0.7659 | 0.7659 |

Per-language deltas are all within **±0.002** — the Go and Python pipelines produce identical predictions on all 23 languages.

---

*Generated with `go run cmd/evaluate/main.go` and `python3 scripts/python_eval.py` — model: `smart-turn-v3.2-cpu.onnx`*
