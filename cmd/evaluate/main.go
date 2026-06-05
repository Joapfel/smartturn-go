package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"

	ort "github.com/yalue/onnxruntime_go"

	"github.com/Joapfel/smartturn-go/smartturn"
)

type manifestEntry struct {
	ID       string `json:"id"`
	Label    bool   `json:"label"`
	Language string `json:"language"`
	NSamples int    `json:"n_samples"`
}

type langStats struct {
	tp, tn, fp, fn int
}

type results struct {
	Total     int                       `json:"total"`
	TP        int                       `json:"tp"`
	TN        int                       `json:"tn"`
	FP        int                       `json:"fp"`
	FN        int                       `json:"fn"`
	Accuracy  float64                   `json:"accuracy"`
	Precision float64                   `json:"precision"`
	Recall    float64                   `json:"recall"`
	F1        float64                   `json:"f1"`
	ByLang    map[string]langSummary    `json:"by_language"`
}

type langSummary struct {
	Total    int     `json:"total"`
	TP       int     `json:"tp"`
	TN       int     `json:"tn"`
	FP       int     `json:"fp"`
	FN       int     `json:"fn"`
	Accuracy float64 `json:"accuracy"`
	F1       float64 `json:"f1"`
}

func main() {
	libPath  := flag.String("lib", "runtime/libonnxruntime.so.1.26.0", "path to libonnxruntime shared library")
	model    := flag.String("model", "models/smart-turn-v3.2-cpu.onnx", "path to smart-turn ONNX model")
	fixtures := flag.String("fixtures", "testdata/hf_fixtures", "path to fixtures directory (from download_hf_fixtures.py)")
	out      := flag.String("out", "", "optional path to write JSON results file")
	flag.Parse()

	// Load manifest
	manifestPath := filepath.Join(*fixtures, "manifest.json")
	manifestData, err := os.ReadFile(manifestPath)
	if err != nil {
		log.Fatalf("cannot read manifest at %s — run scripts/download_hf_fixtures.py first\nerror: %v", manifestPath, err)
	}
	var manifest []manifestEntry
	if err := json.Unmarshal(manifestData, &manifest); err != nil {
		log.Fatalf("malformed manifest: %v", err)
	}

	// Init ONNX runtime
	ort.SetSharedLibraryPath(*libPath)
	if err := ort.InitializeEnvironment(); err != nil {
		log.Fatalf("onnxruntime init: %v", err)
	}
	defer ort.DestroyEnvironment()

	// Init predictor
	predictor, err := smartturn.NewPredictor(*model)
	if err != nil {
		log.Fatalf("predictor: %v", err)
	}

	// Evaluate
	total := len(manifest)
	var tp, tn, fp, fn int
	langMap := map[string]*langStats{}
	fmt.Printf("Evaluating %d samples from %s\n\n", total, *fixtures)

	for i, entry := range manifest {
		audio, err := loadF32(filepath.Join(*fixtures, entry.ID+".f32"))
		if err != nil {
			log.Printf("WARN  skip %s: %v", entry.ID, err)
			continue
		}

		result, err := predictor.Predict(audio)
		if err != nil {
			log.Printf("WARN  skip %s inference: %v", entry.ID, err)
			continue
		}

		predicted := result.Complete
		correct := predicted == entry.Label

		switch {
		case predicted && entry.Label:
			tp++
		case !predicted && !entry.Label:
			tn++
		case predicted && !entry.Label:
			fp++
		default:
			fn++
		}

		if _, ok := langMap[entry.Language]; !ok {
			langMap[entry.Language] = &langStats{}
		}
		ls := langMap[entry.Language]
		switch {
		case predicted && entry.Label:
			ls.tp++
		case !predicted && !entry.Label:
			ls.tn++
		case predicted && !entry.Label:
			ls.fp++
		default:
			ls.fn++
		}

		mark := "✗"
		if correct {
			mark = "✓"
		}
		fmt.Printf("[%4d/%d]  %s  prob=%.4f  label=%-5v  pred=%-5v  lang=%-4s  %s\n",
			i+1, total, entry.ID[:min(8, len(entry.ID))],
			result.Probability, entry.Label, predicted, entry.Language, mark)
	}

	// Compute metrics
	acc := safeDivide(float64(tp+tn), float64(tp+tn+fp+fn))
	prec := safeDivide(float64(tp), float64(tp+fp))
	rec := safeDivide(float64(tp), float64(tp+fn))
	f1 := safeDivide(2*prec*rec, prec+rec)

	fmt.Printf("\n%s\n", separator())
	fmt.Printf("%-12s %6d\n", "Total", tp+tn+fp+fn)
	fmt.Printf("%-12s %6.4f\n", "Accuracy", acc)
	fmt.Printf("%-12s %6.4f\n", "Precision", prec)
	fmt.Printf("%-12s %6.4f\n", "Recall", rec)
	fmt.Printf("%-12s %6.4f\n", "F1", f1)
	fmt.Printf("\nConfusion matrix:\n")
	fmt.Printf("  TP %-6d  FP %-6d\n", tp, fp)
	fmt.Printf("  FN %-6d  TN %-6d\n", fn, tn)

	// Per-language summary
	langs := make([]string, 0, len(langMap))
	for l := range langMap {
		langs = append(langs, l)
	}
	sort.Strings(langs)

	fmt.Printf("\nBy language:\n")
	fmt.Printf("  %-8s  %6s  %6s  %6s\n", "lang", "total", "acc", "F1")
	byLang := map[string]langSummary{}
	for _, lang := range langs {
		ls := langMap[lang]
		n := ls.tp + ls.tn + ls.fp + ls.fn
		la := safeDivide(float64(ls.tp+ls.tn), float64(n))
		lp := safeDivide(float64(ls.tp), float64(ls.tp+ls.fp))
		lr := safeDivide(float64(ls.tp), float64(ls.tp+ls.fn))
		lf := safeDivide(2*lp*lr, lp+lr)
		fmt.Printf("  %-8s  %6d  %6.4f  %6.4f\n", lang, n, la, lf)
		byLang[lang] = langSummary{Total: n, TP: ls.tp, TN: ls.tn, FP: ls.fp, FN: ls.fn, Accuracy: la, F1: lf}
	}
	fmt.Printf("%s\n", separator())

	// Optional JSON output
	if *out != "" {
		r := results{
			Total: tp + tn + fp + fn, TP: tp, TN: tn, FP: fp, FN: fn,
			Accuracy: acc, Precision: prec, Recall: rec, F1: f1,
			ByLang: byLang,
		}
		data, _ := json.MarshalIndent(r, "", "  ")
		if err := os.WriteFile(*out, data, 0644); err != nil {
			log.Printf("WARN  could not write results to %s: %v", *out, err)
		} else {
			fmt.Printf("Results written to %s\n", *out)
		}
	}
}

func loadF32(path string) ([]float32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	n := len(data) / 4
	audio := make([]float32, n)
	if err := binary.Read(bytes.NewReader(data), binary.LittleEndian, audio); err != nil {
		return nil, err
	}
	return audio, nil
}

func safeDivide(a, b float64) float64 {
	if b == 0 {
		return math.NaN()
	}
	return a / b
}

func separator() string {
	s := ""
	for i := 0; i < 52; i++ {
		s += "─"
	}
	return s
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
