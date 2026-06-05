package vad

import (
	"fmt"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	ChunkSize   = 512 // samples per VAD call at 16kHz
	contextSize = 64  // Silero context window
	sampleRate  = 16000
	stateHidden = 128
	// Reset state every ~5 s: 5 / (512/16000) ≈ 156 chunks
	resetChunks = 156
)

// SileroVAD wraps the Silero VAD ONNX model.
//
// Model I/O:
//
//	input:  "input"  [1, 576]    float32  (context 64 + chunk 512)
//	input:  "state"  [2, 1, 128] float32  (LSTM hidden state)
//	input:  "sr"     scalar      int64    (always 16000)
//	output: "output" [1, 1]      float32  (speech probability)
//	output: "stateN" [2, 1, 128] float32  (updated hidden state)
type SileroVAD struct {
	session      *ort.AdvancedSession
	inputData    []float32 // [1, contextSize+ChunkSize] backing slice
	stateData    []float32 // [2, 1, 128]
	stateNData   []float32 // [2, 1, 128]
	outputData   []float32 // [1, 1]
	inputTensor  *ort.Tensor[float32]
	stateTensor  *ort.Tensor[float32]
	stateNTensor *ort.Tensor[float32]
	outputTensor *ort.Tensor[float32]
	srScalar     *ort.Scalar[int64]
	chunkCount   int
}

func New(modelPath string) (*SileroVAD, error) {
	inputData := make([]float32, contextSize+ChunkSize) // 576
	inputTensor, err := ort.NewTensor(ort.NewShape(1, contextSize+ChunkSize), inputData)
	if err != nil {
		return nil, fmt.Errorf("input tensor: %w", err)
	}

	stateData := make([]float32, 2*stateHidden) // 2×1×128
	stateTensor, err := ort.NewTensor(ort.NewShape(2, 1, stateHidden), stateData)
	if err != nil {
		inputTensor.Destroy()
		return nil, fmt.Errorf("state tensor: %w", err)
	}

	outputData := make([]float32, 1)
	outputTensor, err := ort.NewTensor(ort.NewShape(1, 1), outputData)
	if err != nil {
		inputTensor.Destroy()
		stateTensor.Destroy()
		return nil, fmt.Errorf("output tensor: %w", err)
	}

	stateNData := make([]float32, 2*stateHidden)
	stateNTensor, err := ort.NewTensor(ort.NewShape(2, 1, stateHidden), stateNData)
	if err != nil {
		inputTensor.Destroy()
		stateTensor.Destroy()
		outputTensor.Destroy()
		return nil, fmt.Errorf("stateN tensor: %w", err)
	}

	srScalar, err := ort.NewScalar[int64](sampleRate)
	if err != nil {
		inputTensor.Destroy()
		stateTensor.Destroy()
		outputTensor.Destroy()
		stateNTensor.Destroy()
		return nil, fmt.Errorf("sr scalar: %w", err)
	}

	session, err := ort.NewAdvancedSession(
		modelPath,
		[]string{"input", "state", "sr"},
		[]string{"output", "stateN"},
		[]ort.Value{inputTensor, stateTensor, srScalar},
		[]ort.Value{outputTensor, stateNTensor},
		nil,
	)
	if err != nil {
		inputTensor.Destroy()
		stateTensor.Destroy()
		outputTensor.Destroy()
		stateNTensor.Destroy()
		srScalar.Destroy()
		return nil, fmt.Errorf("session: %w", err)
	}

	return &SileroVAD{
		session:      session,
		inputData:    inputData,
		stateData:    stateData,
		stateNData:   stateNData,
		outputData:   outputData,
		inputTensor:  inputTensor,
		stateTensor:  stateTensor,
		stateNTensor: stateNTensor,
		outputTensor: outputTensor,
		srScalar:     srScalar,
	}, nil
}

// Prob returns the speech probability for one ChunkSize-sample chunk.
//
// The ONNX input is [context (64) | chunk (512)].  After each call the context
// is updated to the last 64 samples of the current chunk and the LSTM state is
// propagated from stateN → state.
func (v *SileroVAD) Prob(chunk []float32) float32 {
	// inputData[0:64]  = context (carried over from previous call, zero on first)
	// inputData[64:576] = current chunk
	copy(v.inputData[contextSize:], chunk)

	if err := v.session.Run(); err != nil {
		return 0
	}

	// Update context: last contextSize samples of the concatenated input
	copy(v.inputData[:contextSize], v.inputData[len(v.inputData)-contextSize:])

	// Propagate LSTM state for next call
	copy(v.stateData, v.stateNData)

	// Periodic state reset to avoid drift (every ~5 s)
	v.chunkCount++
	if v.chunkCount >= resetChunks {
		v.Reset()
	}

	return v.outputData[0]
}

// Reset clears the LSTM state and context buffer.
func (v *SileroVAD) Reset() {
	for i := range v.stateData {
		v.stateData[i] = 0
	}
	for i := range v.inputData[:contextSize] {
		v.inputData[i] = 0
	}
	v.chunkCount = 0
}

func (v *SileroVAD) Destroy() {
	v.session.Destroy()
	v.inputTensor.Destroy()
	v.stateTensor.Destroy()
	v.outputTensor.Destroy()
	v.stateNTensor.Destroy()
	v.srScalar.Destroy()
}
