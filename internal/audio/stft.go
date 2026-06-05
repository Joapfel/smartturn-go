package audio

import "gonum.org/v1/gonum/dsp/fourier"

// STFT implements step 2 of the WhisperFeatureExtractor numpy pipeline:
// periodic Hann window applied to the full frame, then power spectrum |FFT|².
//
// Python equivalent:
//
//	window = window_function(n_fft, "hann", periodic=True)   # = np.hanning(n+1)[:-1]
//	buffer[:frame_length] *= window
//	spectrum = np.fft.rfft(buffer)
//	power = np.abs(spectrum) ** 2                            # power=2.0
//
// Ref: transformers.audio_utils.spectrogram (power=2.0 path)
// https://github.com/huggingface/transformers/blob/main/src/transformers/audio_utils.py

var fft = fourier.NewFFT(FFTSize)
var hann = HannWindow(FFTSize) // full-frame window: n_fft == win_length
func STFT(frame []float32) []float32 {
	input := make([]float64, FFTSize)
	for i := 0; i < FFTSize; i++ {
		input[i] = float64(frame[i]) * float64(hann[i])
	}
	spectrum := fft.Coefficients(nil, input)
	mag := make([]float32, FFTSize/2+1)
	for i := 0; i <= FFTSize/2; i++ {
		re := real(spectrum[i])
		im := imag(spectrum[i])
		mag[i] = float32(re*re + im*im)
	}
	return mag
}
