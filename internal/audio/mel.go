package audio

import "math"

// MelEnergy implements step 3 of the WhisperFeatureExtractor numpy pipeline:
// Slaney mel filterbank with area normalisation applied to the power spectrum.
//
// Python equivalent:
//
//	mel_filters = librosa.filters.mel(
//	    sr=16000, n_fft=400, n_mels=80,
//	    fmin=0, fmax=8000, norm="slaney", htk=False,
//	)                                             # shape (201, 80)
//	mel_spec = np.maximum(mel_floor, mel_filters.T @ power_spec)
//
// Ref: transformers.audio_utils.spectrogram (mel_filters path, mel_floor=1e-10)
// https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py

var melFilterbank = buildMelFilterbank()
func MelEnergy(spectrum []float32) []float32 {
	mel := make([]float32, MelBins)
	for m := 0; m < MelBins; m++ {
		var sum float32
		for k := 0; k < len(spectrum); k++ {
			sum += spectrum[k] * melFilterbank[m][k]
		}
		if sum < 1e-10 {
			sum = 1e-10
		}
		mel[m] = sum
	}
	return mel
}

func buildMelFilterbank() [MelBins][FFTSize/2 + 1]float32 {
	var fb [MelBins][FFTSize/2 + 1]float32

	fmin := 0.0
	fmax := 8000.0
	sr := float64(SampleRate)

	// Slaney mel scale (librosa htk=False, norm='slaney')
	fSp := 200.0 / 3.0
	minLogHz := 1000.0
	minLogMel := minLogHz / fSp
	logStep := math.Log(6.4) / 27.0

	hzToMel := func(hz float64) float64 {
		if hz < minLogHz {
			return hz / fSp
		}
		return minLogMel + math.Log(hz/minLogHz)/logStep
	}
	melToHz := func(mel float64) float64 {
		if mel < minLogMel {
			return fSp * mel
		}
		return minLogHz * math.Exp(logStep*(mel-minLogMel))
	}

	melMin := hzToMel(fmin)
	melMax := hzToMel(fmax)
	hzPoints := make([]float64, MelBins+2)
	for i := range hzPoints {
		m := melMin + (melMax-melMin)*float64(i)/float64(MelBins+1)
		hzPoints[i] = melToHz(m)
	}

	fftFreqs := make([]float64, FFTSize/2+1)
	for k := range fftFreqs {
		fftFreqs[k] = float64(k) * sr / float64(FFTSize)
	}

	for m := 0; m < MelBins; m++ {
		lo := hzPoints[m]
		center := hzPoints[m+1]
		hi := hzPoints[m+2]
		dLow := center - lo
		dHigh := hi - center
		norm := 2.0 / (hi - lo)

		for k, f := range fftFreqs {
			var w float64
			if f >= lo && f <= center && dLow > 0 {
				w = (f - lo) / dLow
			} else if f > center && f <= hi && dHigh > 0 {
				w = (hi - f) / dHigh
			}
			fb[m][k] = float32(w * norm)
		}
	}
	return fb
}
