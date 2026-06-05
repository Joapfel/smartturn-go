package smartturn

import (
	"errors"

	"github.com/Joapfel/smartturn-go/internal/audio"
	"github.com/Joapfel/smartturn-go/internal/inference"
)

// Predictor runs smart-turn inference on a variable-length audio segment.
type Predictor interface {
	Predict(audio []float32) (*Result, error)
}

// Result is returned after each segment evaluation.
type Result struct {
	Complete    bool
	Probability float32
}

type onnxPredictor struct {
	session   *inference.SmartTurnSession
	extractor *audio.MelExtractor
}

// NewPredictor creates a predictor backed by the given smart-turn ONNX model.
// InitializeEnvironment (onnxruntime_go) must be called before this.
func NewPredictor(modelPath string) (Predictor, error) {
	sess, err := inference.NewSmartTurnSession(modelPath)
	if err != nil {
		return nil, err
	}
	return &onnxPredictor{
		session:   sess,
		extractor: audio.NewMelExtractor(),
	}, nil
}

func (p *onnxPredictor) Predict(aud []float32) (*Result, error) {
	if len(aud) == 0 {
		return nil, errors.New("empty audio")
	}
	features := p.extractor.Extract(aud)
	prob, err := p.session.Run(features)
	if err != nil {
		return nil, err
	}
	return &Result{
		Complete:    prob > 0.5,
		Probability: prob,
	}, nil
}
