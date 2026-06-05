package smartturn

import (
	"fmt"
	"time"
)

const sampleRate = 16000

// Detector accumulates audio in a rolling window and evaluates each push.
type Detector interface {
	Push(audio []float32) (*Result, error)
	Reset()
}

type detector struct {
	cfg       *Config
	predictor Predictor
	buffer    []float32
	maxLen    int
}

// New builds a Detector that creates its own Predictor from cfg.SmartTurnModelPath.
func New(opts ...Option) (*detector, error) {
	cfg := Config{
		Threshold: 0.5,
		MaxWindow: 8 * time.Second,
	}
	for _, opt := range opts {
		if err := opt(&cfg); err != nil {
			return nil, err
		}
	}
	if cfg.SmartTurnModelPath == "" {
		return nil, fmt.Errorf("missing smart turn model path")
	}
	p, err := NewPredictor(cfg.SmartTurnModelPath)
	if err != nil {
		return nil, fmt.Errorf("predictor: %w", err)
	}
	maxLen := int(cfg.MaxWindow.Seconds()) * sampleRate
	return &detector{
		cfg:       &cfg,
		predictor: p,
		buffer:    make([]float32, 0, maxLen),
		maxLen:    maxLen,
	}, nil
}

// NewDetector builds a Detector around an existing Predictor.
func NewDetector(p Predictor, opts ...Option) Detector {
	cfg := &Config{MaxWindow: 8 * time.Second}
	for _, opt := range opts {
		opt(cfg)
	}
	maxLen := int(cfg.MaxWindow.Seconds()) * sampleRate
	return &detector{
		cfg:       cfg,
		predictor: p,
		buffer:    make([]float32, 0, maxLen),
		maxLen:    maxLen,
	}
}

func (d *detector) Push(audio []float32) (*Result, error) {
	d.buffer = append(d.buffer, audio...)
	if len(d.buffer) > d.maxLen {
		d.buffer = d.buffer[len(d.buffer)-d.maxLen:]
	}
	return d.predictor.Predict(d.buffer)
}

func (d *detector) Reset() {
	d.buffer = d.buffer[:0]
}
