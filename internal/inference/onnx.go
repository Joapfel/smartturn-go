package inference

import (
	"fmt"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	melBins   = 80
	numFrames = 800
)

// SmartTurnSession wraps the smart-turn ONNX model.
// Input:  "input_features" [1, 80, 800] float32
// Output: "logits"         [1, 1]       float32 (sigmoid probability)
type SmartTurnSession struct {
	session      *ort.AdvancedSession
	inputData    []float32 // [melBins * numFrames] — shared with inputTensor
	outputData   []float32 // [1]                  — shared with outputTensor
	inputTensor  *ort.Tensor[float32]
	outputTensor *ort.Tensor[float32]
}

func NewSmartTurnSession(modelPath string) (*SmartTurnSession, error) {
	inputData := make([]float32, melBins*numFrames)
	inputTensor, err := ort.NewTensor(ort.NewShape(1, melBins, numFrames), inputData)
	if err != nil {
		return nil, fmt.Errorf("input tensor: %w", err)
	}

	outputData := make([]float32, 1)
	outputTensor, err := ort.NewTensor(ort.NewShape(1, 1), outputData)
	if err != nil {
		inputTensor.Destroy()
		return nil, fmt.Errorf("output tensor: %w", err)
	}

	session, err := ort.NewAdvancedSession(
		modelPath,
		[]string{"input_features"},
		[]string{"logits"},
		[]ort.Value{inputTensor},
		[]ort.Value{outputTensor},
		nil,
	)
	if err != nil {
		inputTensor.Destroy()
		outputTensor.Destroy()
		return nil, fmt.Errorf("session: %w", err)
	}

	return &SmartTurnSession{
		session:      session,
		inputData:    inputData,
		outputData:   outputData,
		inputTensor:  inputTensor,
		outputTensor: outputTensor,
	}, nil
}

// Run flattens features into the pre-allocated input tensor and returns the
// model's sigmoid probability (output is already a probability, not a raw logit).
func (s *SmartTurnSession) Run(features [melBins][numFrames]float32) (float32, error) {
	idx := 0
	for i := 0; i < melBins; i++ {
		for j := 0; j < numFrames; j++ {
			s.inputData[idx] = features[i][j]
			idx++
		}
	}
	if err := s.session.Run(); err != nil {
		return 0, err
	}
	return s.outputData[0], nil
}

func (s *SmartTurnSession) Destroy() {
	s.session.Destroy()
	s.inputTensor.Destroy()
	s.outputTensor.Destroy()
}
