package audio

const (
	SampleRate = 16000
	FrameSize  = 400        // n_fft = win_length (WhisperFeatureExtractor)
	HopSize    = 160        // 10ms at 16kHz
	FFTSize    = 400        // = FrameSize (no window centering needed)
	MelBins    = 80
	NumFrames  = 800        // 8s × 100 fps
	MaxSamples = SampleRate * 8 // 128000 samples = 8 seconds
)
