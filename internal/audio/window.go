package audio

import "math"

// Frame implements step 1 of the WhisperFeatureExtractor numpy pipeline:
// padding/truncation to MaxSamples, reflect center-padding, and frame extraction.
//
// Python equivalent (spectrogram helper, center=True, pad_mode='reflect'):
//
//	padding = [(frame_length // 2, frame_length // 2)]
//	waveform = np.pad(waveform, padding, mode="reflect")
//	num_frames = 1 + floor((len(waveform) - frame_length) / hop_length)
//	# → 801 frames; caller trims with log_spec[:, :-1] → 800 frames
//
// Ref: transformers.audio_utils.spectrogram
// https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py
func Frame(audio []float32, sampleRate int) [][]float32 {
	// Pad or truncate to MaxSamples (keep the end for long audio)
	fixed := make([]float32, MaxSamples)
	if len(audio) >= MaxSamples {
		copy(fixed, audio[len(audio)-MaxSamples:])
	} else {
		copy(fixed, audio)
	}

	// Reflect-pad by n_fft//2 = 200 on each side.
	// numpy reflect: result[i] = fixed[pad-i] for left,
	//               result[n+pad+i] = fixed[n-2-i] for right.
	pad := FFTSize / 2 // 200
	n := len(fixed)    // 128000
	padded := make([]float32, n+2*pad)
	copy(padded[pad:], fixed)
	for i := 0; i < pad; i++ {
		padded[i] = fixed[pad-i]
	}
	for i := 0; i < pad; i++ {
		padded[n+pad+i] = fixed[n-2-i]
	}

	// Extract frames: (128400-400)/160+1 = 801 frames; discard the last.
	frames := make([][]float32, 0, NumFrames+1)
	for i := 0; i+FFTSize <= len(padded); i += HopSize {
		frame := make([]float32, FFTSize)
		copy(frame, padded[i:i+FFTSize])
		frames = append(frames, frame)
	}
	if len(frames) > NumFrames {
		frames = frames[:NumFrames]
	}
	return frames
}

// HannWindow returns a periodic Hann window of the given size (fftbins=True).
func HannWindow(size int) []float32 {
	w := make([]float32, size)
	for i := 0; i < size; i++ {
		w[i] = float32(0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(size))))
	}
	return w
}
