# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NeuralNote is a C++17/JUCE audio plugin (VST3, AU, Standalone) that transcribes audio to MIDI in real-time. It supports two transcription modes: pitched instruments (via BasicPitch) and drums (via DrumCNN).

## Build Commands

```bash
# Full build (macOS/Linux) — downloads ONNX runtime, configures CMake, compiles, runs tests
./build.sh

# Manual CMake build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRTNeural_Release=ON
cmake --build build --config Release

# Build with tests
cmake -S . -B build -DBUILD_UNIT_TESTS=ON -DRTNeural_Release=ON
cmake --build build

# Run unit tests
./build/Tests/UnitTests_artefacts/Release/UnitTests
```

**Windows**: Use `build.bat` with Visual Studio 2022 (MSVC 19.35+).

## Code Formatting

```bash
clang-format -i path/to/file.cpp   # auto-format in place
```

Config: `_clang-format` — 120 col limit, 4-space indent, C++17 style.

## Architecture

### AI Pipeline (3 stages, runs per transcription)

```
Audio → SourceAudioManager → TranscriptionManager
                                    │
                    ┌───────────────┴──────────────────┐
              BasicPitch (pitched)              DrumPitch (drums)
                    │                                   │
           Features.cpp (ONNX CQT)         DrumFeatures.cpp (JUCE FFT Mel)
                    │                                   │
        BasicPitchCNN.cpp (RTNeural)        DrumCNN.cpp (RTNeural)
                    │                                   │
           Notes.cpp (post-process)        DrumNotes.cpp (post-process)
                    └───────────────┬──────────────────┘
                                Player → MIDI export
```

- **Pitched**: 4-model RTNeural chain → contour/notes/onsets posteriorgram → note events
- **Drums**: 3-model RTNeural chain → onset/9-class classifier/velocity → drum MIDI events
- Model weights are embedded as binary data at compile time (`Lib/ModelData/`)

### Key Source Locations

| Path | Purpose |
|------|---------|
| `NeuralNote/PluginSources/PluginProcessor.h/cpp` | Main audio processor, APVTS, plugin state |
| `NeuralNote/Source/TranscriptionManager.h/cpp` | Selects and runs pitched vs drum pipeline |
| `NeuralNote/Source/SourceAudioManager.h/cpp` | Audio recording and file loading |
| `Lib/Model/BasicPitch.h/cpp` | Pitched transcription orchestration |
| `Lib/Model/DrumPitch.h/cpp` | Drum transcription orchestration |
| `Lib/Model/Features.h/cpp` | CQT feature extraction (ONNX Runtime) |
| `Lib/Model/DrumFeatures.h/cpp` | Mel-spectrogram extraction (JUCE DSP) |
| `Lib/Model/Notes.h/cpp` | Posteriorgram → MIDI note conversion |
| `Lib/Model/DrumNotes.h/cpp` | Drum onset detection → MIDI drum events |
| `Lib/MidiPostProcessing/` | Note/time quantization |
| `Lib/Player/` | MIDI playback/synthesis |
| `Tests/` | Unit tests (features, CNN, notes, perf) |

### Plugin Parameters (APVTS)

Defined in `NnId.h` — key IDs:
- `NoteSensitivityId` — note detection threshold (0.05–0.95); in drum mode: onset threshold
- `SplitSensitivityId` — note split sensitivity; in drum mode: class activation threshold
- `EnableNoteQuantizationId`, `EnableTimeQuantizationId`, `TimeDivisionId`
- `DrumModeId` — toggles between pitched and drum pipeline (stored in ValueTree, not APVTS)

### External Dependencies

- **JUCE** (`ThirdParty/JUCE`) — plugin framework, audio I/O, UI
- **RTNeural** (`ThirdParty/RTNeural`) — fast CNN inference in the audio thread
- **ONNX Runtime** — CQT feature extraction for pitched mode (downloaded by `build.sh`)
- **minimp3** — MP3 decoding

### Supported Audio Formats

WAV, AIFF, FLAC, MP3, OGG Vorbis (input only; output is MIDI drag-and-drop).
