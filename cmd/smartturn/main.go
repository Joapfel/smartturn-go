package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gordonklaus/portaudio"
	ort "github.com/yalue/onnxruntime_go"

	"github.com/Joapfel/smartturn-go/internal/audio"
	"github.com/Joapfel/smartturn-go/internal/inference"
	"github.com/Joapfel/smartturn-go/internal/vad"
)

const (
	sampleRate   = 16000
	vadThreshold = float32(0.5)
	preSpeechMs  = 200
	stopMs       = 1000
	maxSeconds   = 8
)

func main() {
	libPath  := flag.String("lib", "runtime/libonnxruntime.so.1.26.0", "path to libonnxruntime shared library")
	vadModel := flag.String("vad", "models/silero_vad.onnx", "path to Silero VAD model")
	stModel  := flag.String("model", "models/smart-turn-v3.2-cpu.onnx", "path to smart-turn model")
	flag.Parse()

	ort.SetSharedLibraryPath(*libPath)
	if err := ort.InitializeEnvironment(); err != nil {
		log.Fatal("onnxruntime init:", err)
	}
	defer ort.DestroyEnvironment()

	vadSess, err := vad.New(*vadModel)
	if err != nil {
		log.Fatal("vad:", err)
	}
	defer vadSess.Destroy()

	smartTurn, err := inference.NewSmartTurnSession(*stModel)
	if err != nil {
		log.Fatal("smart-turn:", err)
	}
	defer smartTurn.Destroy()

	extractor := audio.NewMelExtractor()

	if err := portaudio.Initialize(); err != nil {
		log.Fatal("portaudio init:", err)
	}
	defer portaudio.Terminate()

	// Handle Ctrl+C: flush deferred cleanup then exit
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigs
		fmt.Println("\nStopping...")
		os.Exit(0)
	}()

	if err := run(vadSess, smartTurn, extractor); err != nil {
		log.Fatal(err)
	}
}

func run(vadSess *vad.SileroVAD, smartTurn *inference.SmartTurnSession, extractor *audio.MelExtractor) error {
	chunkMs := float64(vad.ChunkSize) / sampleRate * 1000.0
	preChunks := int(math.Ceil(float64(preSpeechMs) / chunkMs))
	stopChunks := int(math.Ceil(float64(stopMs) / chunkMs))
	maxChunks := int(math.Ceil(float64(maxSeconds) / (float64(vad.ChunkSize) / sampleRate)))

	preBuffer := make([][]float32, 0, preChunks+1)
	var segment []float32
	speechActive := false
	trailingSilence := 0
	sinceTrigger := 0

	buf := make([]int16, vad.ChunkSize)
	stream, err := portaudio.OpenDefaultStream(1, 0, float64(sampleRate), vad.ChunkSize, buf)
	if err != nil {
		return fmt.Errorf("open stream: %w", err)
	}
	defer stream.Close()
	if err := stream.Start(); err != nil {
		return fmt.Errorf("start stream: %w", err)
	}
	defer stream.Stop()

	fmt.Println("Listening for speech... (Ctrl+C to stop)")
	fmt.Print("VAD: -.----  [silence]  ")

	for {
		if err := stream.Read(); err != nil {
			return fmt.Errorf("read: %w", err)
		}

		// int16 → float32 normalised to [-1, 1]
		f32 := make([]float32, vad.ChunkSize)
		for i, s := range buf {
			f32[i] = float32(s) / 32768.0
		}

		vadProb := vadSess.Prob(f32)
		isSpeech := vadProb > vadThreshold

		label := "silence"
		if isSpeech {
			label = "speech"
		}
		fmt.Printf("\rVAD: %.4f  [%s]  ", vadProb, label)

		if !speechActive {
			// Roll the pre-speech ring buffer
			if len(preBuffer) >= preChunks {
				preBuffer = preBuffer[1:]
			}
			preBuffer = append(preBuffer, f32)

			if isSpeech {
				// Speech onset: seed segment with pre-speech + trigger chunk
				segment = nil
				for _, c := range preBuffer {
					segment = append(segment, c...)
				}
				speechActive = true
				trailingSilence = 0
				sinceTrigger = 1
			}
		} else {
			segment = append(segment, f32...)
			sinceTrigger++

			if isSpeech {
				trailingSilence = 0
			} else {
				trailingSilence++
			}

			if trailingSilence >= stopChunks || sinceTrigger >= maxChunks {
				processSegment(segment, smartTurn, extractor)
				segment = nil
				speechActive = false
				trailingSilence = 0
				sinceTrigger = 0
				preBuffer = preBuffer[:0]
				fmt.Println("\nListening for speech...")
				fmt.Print("VAD: -.----  [silence]  ")
			}
		}
	}
}

func processSegment(seg []float32, smartTurn *inference.SmartTurnSession, extractor *audio.MelExtractor) {
	if len(seg) == 0 {
		fmt.Println("Empty segment, skipping.")
		return
	}
	durSec := float64(len(seg)) / sampleRate
	fmt.Printf("\nProcessing segment (%.2fs)...\n", durSec)

	t0 := time.Now()
	features := extractor.Extract(seg)
	prob, err := smartTurn.Run(features)
	if err != nil {
		fmt.Printf("Inference error: %v\n", err)
		return
	}
	dt := time.Since(t0)

	label := "Incomplete"
	if prob > 0.5 {
		label = "Complete"
	}
	fmt.Println("--------")
	fmt.Printf("Prediction:              %s\n", label)
	fmt.Printf("Probability of complete: %.4f\n", prob)
	fmt.Printf("Inference time:          %.2f ms\n", float64(dt.Milliseconds()))
}
