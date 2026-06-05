package audio

import (
	"math"
	"testing"
)

// ── helpers ──────────────────────────────────────────────────────────────────

func sine(sr, seconds int, freq float64) []float32 {
	out := make([]float32, sr*seconds)
	for i := range out {
		out[i] = float32(math.Sin(2.0 * math.Pi * freq * float64(i) / float64(sr)))
	}
	return out
}

func iabs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// ── HannWindow ───────────────────────────────────────────────────────────────

// Periodic Hann: w[0]=0, w[N/2]=1, w[N/4]=w[3N/4]=0.5
func TestHannWindow_Boundaries(t *testing.T) {
	for _, n := range []int{4, 100, 400} {
		w := HannWindow(n)
		if w[0] != 0 {
			t.Errorf("size %d: w[0] = %v, want 0", n, w[0])
		}
		if math.Abs(float64(w[n/2])-1.0) > 1e-6 {
			t.Errorf("size %d: w[N/2] = %v, want 1.0", n, w[n/2])
		}
		if math.Abs(float64(w[n/4])-0.5) > 1e-6 {
			t.Errorf("size %d: w[N/4] = %v, want 0.5", n, w[n/4])
		}
		if math.Abs(float64(w[3*n/4])-0.5) > 1e-6 {
			t.Errorf("size %d: w[3N/4] = %v, want 0.5", n, w[3*n/4])
		}
	}
}

func TestHannWindow_Length(t *testing.T) {
	for _, n := range []int{1, 10, 400, 512} {
		if got := len(HannWindow(n)); got != n {
			t.Errorf("len(HannWindow(%d)) = %d", n, got)
		}
	}
}

func TestHannWindow_NonNegative(t *testing.T) {
	for _, v := range HannWindow(400) {
		if v < 0 {
			t.Fatalf("HannWindow contains negative value %v", v)
		}
	}
}

// ── Frame ─────────────────────────────────────────────────────────────────────

// Frame must return exactly NumFrames frames regardless of input length.
func TestFrame_Shape(t *testing.T) {
	for _, n := range []int{0, 512, MaxSamples / 2, MaxSamples, MaxSamples + 5000} {
		frames := Frame(make([]float32, n), SampleRate)
		if len(frames) != NumFrames {
			t.Errorf("input len %d: got %d frames, want %d", n, len(frames), NumFrames)
		}
		for i, f := range frames {
			if len(f) != FFTSize {
				t.Errorf("input len %d: frame[%d] len = %d, want %d", n, i, len(f), FFTSize)
			}
		}
	}
}

// Audio longer than MaxSamples should use the last MaxSamples, discarding the front.
func TestFrame_LongAudioUsesEnd(t *testing.T) {
	audio := make([]float32, MaxSamples+1000)
	// Mark the first 1000 samples with a sentinel value.
	for i := 0; i < 1000; i++ {
		audio[i] = -99
	}
	for _, f := range Frame(audio, SampleRate) {
		for _, v := range f {
			if v == -99 {
				t.Fatal("long audio: sentinel from discarded front appeared in frames")
			}
		}
	}
}

// Reflect padding: for constant-valued audio the reflected region equals the audio value.
func TestFrame_ReflectPaddingConstant(t *testing.T) {
	audio := make([]float32, MaxSamples)
	for i := range audio {
		audio[i] = 1.0
	}
	frames := Frame(audio, SampleRate)
	// Every sample in the first frame (which covers the padded-left region) should be 1.
	for i, v := range frames[0] {
		if v != 1.0 {
			t.Fatalf("constant input: frames[0][%d] = %v, want 1.0", i, v)
		}
	}
}

// Reflect padding: verify the actual reflected values for a known ramp input.
func TestFrame_ReflectPaddingValues(t *testing.T) {
	// audio[i] = float32(i), MaxSamples long.
	audio := make([]float32, MaxSamples)
	for i := range audio {
		audio[i] = float32(i)
	}
	frames := Frame(audio, SampleRate)
	// Left padding: padded[i] = audio[pad-i] for i in [0, pad).
	// pad = FFTSize/2 = 200. So padded[0] = audio[200] = 200, padded[1] = audio[199] = 199, …
	// Frame 0 starts at padded[0].
	pad := FFTSize / 2
	for i := 0; i < pad; i++ {
		want := float32(pad - i) // audio[pad - i]
		if frames[0][i] != want {
			t.Fatalf("reflect pad: frames[0][%d] = %v, want %v", i, frames[0][i], want)
		}
	}
}

// ── STFT ──────────────────────────────────────────────────────────────────────

func TestSTFT_OutputLength(t *testing.T) {
	if got := len(STFT(make([]float32, FFTSize))); got != FFTSize/2+1 {
		t.Errorf("len(STFT) = %d, want %d", got, FFTSize/2+1)
	}
}

func TestSTFT_ZeroInputZeroOutput(t *testing.T) {
	for i, v := range STFT(make([]float32, FFTSize)) {
		if v != 0 {
			t.Fatalf("STFT(zero)[%d] = %v, want 0", i, v)
		}
	}
}

// A pure tone at a bin-aligned frequency must produce peak power at that bin.
func TestSTFT_PureToneLocalizesAtCorrectBin(t *testing.T) {
	// 440 Hz at 16 kHz with FFTSize=400: bin = round(440*400/16000) = 11
	targetBin := 11
	frame := make([]float32, FFTSize)
	for i := range frame {
		frame[i] = float32(math.Sin(2 * math.Pi * float64(targetBin) * float64(i) / float64(FFTSize)))
	}
	mag := STFT(frame)

	peakBin := 1
	for i := 2; i < len(mag); i++ {
		if mag[i] > mag[peakBin] {
			peakBin = i
		}
	}
	if iabs(peakBin-targetBin) > 1 {
		t.Errorf("STFT peak at bin %d, want %d ± 1", peakBin, targetBin)
	}
}

func TestSTFT_NonNegativePower(t *testing.T) {
	frame := sine(FFTSize, 1, 440)[:FFTSize]
	for i, v := range STFT(frame) {
		if v < 0 {
			t.Fatalf("STFT power[%d] = %v < 0", i, v)
		}
	}
}

// ── Mel filterbank ────────────────────────────────────────────────────────────

func TestMelFilterbank_NonNegative(t *testing.T) {
	fb := buildMelFilterbank()
	for m := range fb {
		for k, v := range fb[m] {
			if v < 0 {
				t.Fatalf("filterbank[%d][%d] = %v < 0", m, k, v)
			}
		}
	}
}

// Every FFT bin in the interior of the spectrum must be covered by at least one filter.
func TestMelFilterbank_FullCoverage(t *testing.T) {
	fb := buildMelFilterbank()
	for k := 5; k < FFTSize/2-5; k++ {
		var sum float32
		for m := range fb {
			sum += fb[m][k]
		}
		if sum == 0 {
			t.Errorf("no mel filter covers FFT bin %d", k)
		}
	}
}

// ── MelEnergy ─────────────────────────────────────────────────────────────────

func TestMelEnergy_OutputLength(t *testing.T) {
	if got := len(MelEnergy(make([]float32, FFTSize/2+1))); got != MelBins {
		t.Errorf("len(MelEnergy) = %d, want %d", got, MelBins)
	}
}

// Zero power spectrum → every mel energy hits the 1e-10 floor.
func TestMelEnergy_ZeroInputFloor(t *testing.T) {
	const floor = float32(1e-10)
	for i, v := range MelEnergy(make([]float32, FFTSize/2+1)) {
		if math.Abs(float64(v-floor)) > 1e-20 {
			t.Fatalf("MelEnergy(zero)[%d] = %v, want %v", i, v, floor)
		}
	}
}

func TestMelEnergy_NonNegative(t *testing.T) {
	frame := sine(FFTSize, 1, 440)[:FFTSize]
	for i, v := range MelEnergy(STFT(frame)) {
		if v < 0 {
			t.Fatalf("MelEnergy[%d] = %v < 0", i, v)
		}
	}
}

// ── Extract (full pipeline) ───────────────────────────────────────────────────

func TestExtract_OutputShape(t *testing.T) {
	out := NewMelExtractor().Extract(make([]float32, SampleRate))
	if len(out) != MelBins {
		t.Errorf("output rows = %d, want %d", len(out), MelBins)
	}
	for i := range out {
		if len(out[i]) != NumFrames {
			t.Errorf("output[%d] cols = %d, want %d", i, len(out[i]), NumFrames)
		}
	}
}

// Zero audio: all mel energies hit 1e-10 → log10 = -10 → (−10+4)/4 = −1.5
func TestExtract_ZeroInputNormalization(t *testing.T) {
	out := NewMelExtractor().Extract(make([]float32, MaxSamples))
	// Compute the expected value from the same constants used by the pipeline
	// to avoid sensitivity to float32 rounding of 1e-10.
	floorEnergy := float32(1e-10)
	logFloor := float32(math.Log10(float64(floorEnergy)))
	want := (logFloor + 4) / 4 // ≈ -1.5

	for mel := 0; mel < MelBins; mel++ {
		for fr := 0; fr < NumFrames; fr++ {
			if math.Abs(float64(out[mel][fr]-want)) > 1e-5 {
				t.Fatalf("zero input: out[%d][%d] = %v, want %v", mel, fr, out[mel][fr], want)
			}
		}
	}
}

// Values must stay in the range produced by Whisper normalization.
func TestExtract_OutputRange(t *testing.T) {
	out := NewMelExtractor().Extract(sine(SampleRate, 3, 440))
	for mel := 0; mel < MelBins; mel++ {
		for fr := 0; fr < NumFrames; fr++ {
			v := float64(out[mel][fr])
			if v < -2.0 || v > 3.0 {
				t.Fatalf("out[%d][%d] = %f outside expected range [-2, 3]", mel, fr, v)
			}
		}
	}
}

// 440 Hz is at FFT bin 11 (11*16000/400=440) and falls in the lower mel bins (~11).
// The average energy in mel bins 6–18 must exceed that in the high-frequency bins 50–79.
func TestExtract_SpectralPeak440Hz(t *testing.T) {
	out := NewMelExtractor().Extract(sine(SampleRate, 3, 440))

	avgBand := func(lo, hi int) float64 {
		var sum float64
		for mel := lo; mel < hi; mel++ {
			for fr := 0; fr < NumFrames; fr++ {
				sum += float64(out[mel][fr])
			}
		}
		return sum / float64((hi-lo)*NumFrames)
	}

	near440 := avgBand(6, 18)
	highFreq := avgBand(50, 79)
	if near440 <= highFreq {
		t.Errorf("440Hz sine: avg energy near 440Hz (%.4f) should exceed high-freq (%.4f)", near440, highFreq)
	}
}

// Same input must always produce bit-identical output.
func TestExtract_Deterministic(t *testing.T) {
	audio := sine(SampleRate, 3, 440)
	out1 := NewMelExtractor().Extract(audio)
	out2 := NewMelExtractor().Extract(audio)
	for mel := 0; mel < MelBins; mel++ {
		for fr := 0; fr < NumFrames; fr++ {
			if out1[mel][fr] != out2[mel][fr] {
				t.Fatalf("non-deterministic at [%d][%d]", mel, fr)
			}
		}
	}
}

// Short audio (< MaxSamples) and full-length audio starting with the same samples
// must produce the same features for the overlapping (non-silent) frames.
func TestExtract_ShortAudioPaddedCorrectly(t *testing.T) {
	audio := sine(SampleRate, 1, 440) // 1 second

	// Pad manually to MaxSamples and extract
	padded := make([]float32, MaxSamples)
	copy(padded, audio)
	outPadded := NewMelExtractor().Extract(padded)
	outShort := NewMelExtractor().Extract(audio)

	for mel := 0; mel < MelBins; mel++ {
		for fr := 0; fr < NumFrames; fr++ {
			if outPadded[mel][fr] != outShort[mel][fr] {
				t.Fatalf("short vs manually padded differ at [%d][%d]: %v vs %v",
					mel, fr, outShort[mel][fr], outPadded[mel][fr])
			}
		}
	}
}
