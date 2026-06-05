package smartturn

import (
    "errors"
    "time"
)

type Config struct {
    SmartTurnModelPath string
    VADModelPath       string

    Threshold float32
    MaxWindow time.Duration
}

type Option func(*Config) error

func WithSmartTurnModel(path string) Option {
    return func(c *Config) error {
        if path == "" {
            return errors.New("smartturn model path cannot be empty")
        }
        c.SmartTurnModelPath = path
        return nil
    }
}

func WithVADModel(path string) Option {
    return func(c *Config) error {
        if path == "" {
            return errors.New("vad model path cannot be empty")
        }
        c.VADModelPath = path
        return nil
    }
}

func WithThreshold(t float32) Option {
    return func(c *Config) error {
        if t < 0 || t > 1 {
            return errors.New("threshold must be between 0 and 1")
        }
        c.Threshold = t
        return nil
    }
}

func WithMaxWindow(d time.Duration) Option {
    return func(c *Config) error {
        if d <= 0 {
            return errors.New("max window must be positive")
        }
        c.MaxWindow = d
        return nil
    }
}

func WithDefaults() Option {
    return func(c *Config) error {
        c.SmartTurnModelPath = "models/smart-turn-v3.2-cpu.onnx"
        c.VADModelPath = "models/silero_vad.onnx"

        c.Threshold = 0.5
        c.MaxWindow = 8 * time.Second

        return nil
    }
}