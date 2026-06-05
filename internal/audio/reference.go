package audio

import (
    "encoding/json"
    "os"
)

type RefFeatures struct {
    Shape  []int     `json:"shape"`
    Values []float32 `json:"values"`
}

func LoadReference(path string) RefFeatures {
    f, _ := os.Open(path)
    defer f.Close()

    var ref RefFeatures
    json.NewDecoder(f).Decode(&ref)

    return ref
}

func Flatten(features [80][800]float32) []float32 {
    out := make([]float32, 80*800)

    idx := 0
    for i := 0; i < 80; i++ {
        for j := 0; j < 800; j++ {
            out[idx] = features[i][j]
            idx++
        }
    }

    return out
}