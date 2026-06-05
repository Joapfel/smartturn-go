module github.com/Joapfel/smartturn-go/cmd/smartturn

go 1.26.4

require (
	github.com/Joapfel/smartturn-go v0.0.0
	github.com/gordonklaus/portaudio v0.0.0-20260203164431-765aa7dfa631
	github.com/yalue/onnxruntime_go v1.31.0
)

require gonum.org/v1/gonum v0.17.0 // indirect

// Points to the local library module when building outside a workspace.
replace github.com/Joapfel/smartturn-go => ../..
