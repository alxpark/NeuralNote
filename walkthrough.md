# Drum AI Model Implementation Walkthrough

## 🎯 Objective
To extend NeuralNote with a specialized AI pipeline designed specifically for drum and percussion transcription, addressing the different acoustics (non-harmonic, transient) of percussion compared to pitched instruments.

## 🏗️ Architecture & Changes Made

1. **Drum Feature Extraction ([DrumFeatures](file:///Users/alexp/Workspace/NeuralNote/Lib/Model/DrumFeatures.cpp#22-36))**
   - Implemented a custom Mel-spectrogram feature extractor taking advantage of JUCE's native `dsp::FFT`, bypassing ONNX entirely for the feature extraction phase.
   - Computes 128 Mel frequency bins suitable for drum transient analysis.

2. **Drum CNN Models ([DrumCNN](file:///Users/alexp/Workspace/NeuralNote/Lib/Model/DrumCNN.h#34-35))**
   - Transformed the architecture to use 3 dedicated real-time convolution models via RTNeural:
     - **Onset Model:** Detects precise drum hits (sigmoid output).
     - **Classifier Model:** Classifies the hit into one of 9 General MIDI drum classes (softmax output).
     - **Velocity Model:** Predicts the strike intensity/velocity (sigmoid output).
   - Trained these weights directly on the Groove MIDI Dataset for 50 epochs and exported them to RTNeural-compatible JSON files.

3. **Drum Event Post-Processing ([DrumNotes](file:///Users/alexp/Workspace/NeuralNote/Lib/Model/DrumNotes.h#31-84), [DrumPitch](file:///Users/alexp/Workspace/NeuralNote/Lib/Model/DrumPitch.h#31-32))**
   - Handled logic explicitly for transient hits, bypassing unnecessary pitched-instrument features like pitch bend and contour detection.
   - Handled drum model probabilities and outputs `Notes::Event` structs containing fixed duration but variable MIDI velocity according to the model predictions.

4. **UI Integration ([NeuralNoteMainView](file:///Users/alexp/Workspace/NeuralNote/NeuralNote/Source/Components/NeuralNoteMainView.h#20-95), [TranscriptionManager](file:///Users/alexp/Workspace/NeuralNote/NeuralNote/Source/TranscriptionManager.h#29-30))**
   - Added a "Drum Mode" toggle accessible via the application's Settings (gear) menu.
   - Flipping the toggle dynamically changes the active transcription pipeline in [TranscriptionManager](file:///Users/alexp/Workspace/NeuralNote/NeuralNote/Source/TranscriptionManager.h#29-30) (between [BasicPitch](file:///Users/alexp/Workspace/NeuralNote/Lib/Model/BasicPitch.h#19-20) and [DrumPitch](file:///Users/alexp/Workspace/NeuralNote/Lib/Model/DrumPitch.h#31-32)).
   - The state is persisted through `NnId::DrumModeId`.

## 🧪 Verification & Testing
- ✅ All new code cleanly builds under `cmake B build`.
- ✅ Standalone executable and plugin formats execute.
- ✅ Custom headless unit testing framework ([drum_cnn_test.h](file:///Users/alexp/Workspace/NeuralNote/Tests/drum_cnn_test.h)) passes successfully, confirming dimensionality, zeros-inference behavior, and correct binary weight initialization from `#include <BinaryData.h>`.
- ✅ Memory leaks in the custom python training script [train.py](file:///Users/alexp/Workspace/NeuralNote/Training/train.py) were actively resolved by creating an indexed [DrumDataset](file:///Users/alexp/Workspace/NeuralNote/Training/dataset.py#90-142) representation, reducing memory load from 40GB to < 2GB.

## 🚀 Future Steps / Improvements
With the `Drum Mode` successfully incorporated end-to-end:
- The F1 scores for the python script can be optimized further with balanced loss functions (BCE with `pos_weight`) to deal with extreme silence-to-hit class imbalances in the Groove MIDI dataset.
- Real-time prediction latency testing.
