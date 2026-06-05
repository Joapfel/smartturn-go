// Package audio implements the feature extraction pipeline that is compatible
// with HuggingFace's WhisperFeatureExtractor (numpy path).
//
// Original Python reference:
//
//	https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py
//	https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py
//
// The pipeline was rewritten in Go because the model (smart-turn-v3.x) was
// trained with WhisperFeatureExtractor and therefore requires identical
// feature values at inference time.  The four steps that needed explicit
// reimplementation are spread across this package:
//
//  1. window.go  – reflect center-padding + frame extraction   (_extract_fbank_features / spectrogram)
//  2. stft.go    – periodic Hann window + power spectrum        (spectrogram, power=2.0)
//  3. mel.go     – Slaney mel filterbank with area norm         (librosa.filters.mel, norm="slaney")
//  4. features.go – log10 + dynamic-range clamp + (x+4)/4      (_extract_fbank_features, numpy path)
package audio

import "math"

type FeatureExtractor interface {
	Extract(audio []float32) [MelBins][NumFrames]float32
}

type MelExtractor struct {
	sampleRate int
}

func NewMelExtractor() *MelExtractor {
	return &MelExtractor{sampleRate: SampleRate}
}

// Extract implements step 4 of the WhisperFeatureExtractor numpy pipeline:
//
//	log_spec = log10(mel_energy)          # floor at 1e-10 applied in MelEnergy
//	log_spec = max(log_spec, max - 8.0)   # dynamic-range compression
//	log_spec = (log_spec + 4.0) / 4.0    # shift + scale to ≈ [-1, 1.6]
//
// Ref: WhisperFeatureExtractor._extract_fbank_features (numpy path)
// https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py
func (m *MelExtractor) Extract(audio []float32) [MelBins][NumFrames]float32 {
	frames := Frame(audio, m.sampleRate)

	// Compute raw mel energies (floor already applied in MelEnergy)
	var energies [MelBins][NumFrames]float32
	for t, frame := range frames {
		if t >= NumFrames {
			break
		}
		spectrum := STFT(frame)
		mel := MelEnergy(spectrum)
		for i := 0; i < MelBins; i++ {
			energies[i][t] = mel[i]
		}
	}

	// log10 pass + find global max
	var logMel [MelBins][NumFrames]float32
	globalMax := float32(math.Inf(-1))
	for i := 0; i < MelBins; i++ {
		for t := 0; t < NumFrames; t++ {
			v := float32(math.Log10(float64(energies[i][t])))
			logMel[i][t] = v
			if v > globalMax {
				globalMax = v
			}
		}
	}

	// Clamp and normalize
	var out [MelBins][NumFrames]float32
	floor := globalMax - 8.0
	for i := 0; i < MelBins; i++ {
		for t := 0; t < NumFrames; t++ {
			v := logMel[i][t]
			if v < floor {
				v = floor
			}
			out[i][t] = (v + 4) / 4
		}
	}
	return out
}
