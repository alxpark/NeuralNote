# DrumCNN Architecture Fix

## Overview

During validation of the newly integrated `Drum Mode`, users observed that drum MIDI notes were either missing entirely or mapped to the wrong instruments. Detailed parameter tracing confirmed that the UI threshold values correctly mapped to the core model parameters.

The root cause was isolated to the structure of the DrumCNN model itself.

## The Bug: Global Average Pooling (GAP) Dilution

The CNN (`models.py`) processes 128 Mel Bins across 15 time frames (`[128 x 15]`), generating a dense matrix of features. However, the final output layer applied a `GlobalAveragePooling` (`.mean(dim=(2,3))`) across the _entire_ output grid:

```python
x = self.relu(self.conv1(x))       # [batch, 16, T, 128]
x = self.sigmoid(self.conv2(x))    # [batch, num_classes, T, 128]
return x.mean(dim=(2, 3))          # [batch, num_classes]
```

### Why this fails for drum detection:

Drum sounds are highly localized in both time and frequency. A kick drum occupies the lowest Mel bins for only a few frames, while a closed hi-hat lives exclusively in the highest bins.

By applying an indiscriminate `mean()` pool, the network forcibly averages the few high-activation "hit" bins together with the vast majority of zero-activation empty bins. This brutally dilutes the final probability score, typically crushing it down to values like `0.02` or `0.05`. Because the default `onsetThreshold` is `0.35` (or `0.30` from the UI), the model appears completely unresponsive unless the user manually forces the sensitivity threshold near `0.0` (UI > `0.95`).

This also explains why the `F1` onset score hovered near `0.000` during training.

## The Fix: Dense Classification Layer

To resolve this, we will remove the Global Average Pooling layer entirely and replace it with a true learned `Linear` (Dense) layer.

A `Dense` layer will allow the network to learn which specific frequency bins and time offsets matter for each specific drum class. Instead of flatly averaging, it will weight the low frequencies heavily for Kicks, and the high frequencies heavily for Hi-Hats.

### Plan of Action:

1. **Update `models.py`:**
   - Remove `x.mean(dim=(2, 3))`.
   - Add `nn.Flatten()` to unroll the `(T * 128)` features.
   - Add `nn.Linear()` to project these features to the exact number of required output classes (1 for Onset, 9 for Classifier/Velocity).

2. **Update `DrumCNN.h`:**
   - Adapt the `RTNeural` C++ definitions to match the new Dense layer.
   - Replace `_channelMeanPool` logic with `RTNeural::DenseT`.

3. **Retrain Models:**
   - Rerun `train.py` using the updated architecture.
   - The validation `F1` score should skyrocket, and predictions will confidently span the `[0, 1]` domain.
   - Export the new model weights and overwrite the JSON files in `Lib/ModelData/`.

4. **Verify Application:**
   - Re-build the application.
   - Verify drum hits are now detected at standard parameter sensitivities (0.50 - 0.70).
