//
// DrumCNN.h
// NeuralNote - Drum AI Model
//
// Three-model CNN inference engine for drum/percussion transcription.
//
// Architecture follows the same Conv2DT pattern as BasicPitchCNN:
//   - num_features (3rd template int) = DRUM_NUM_MEL_BINS throughout all layers.
//   - The second Conv2D reduces channels but keeps the full frequency dimension.
//   - frameInference() averages across frequency bins to produce scalar outputs.
//

#ifndef DrumCNN_h
#define DrumCNN_h

#include <array>
#include <numeric>
#include <vector>

#include "RTNeural/RTNeural.h"
#include "BinaryData.h"
#include "DrumConstants.h"

/**
 * DrumCNN – real-time CNN inference for drum transcription.
 *
 * Accepts one Mel-spectrogram frame and runs three independent CNN models:
 *
 *   1. mOnsetModel    → raw output [DRUM_NUM_MEL_BINS]  (1 ch × 128 freq bins)
 *                       frameInference averages → outOnset[1]
 *
 *   2. mClassModel    → raw output [NUM_DRUM_CLASSES × DRUM_NUM_MEL_BINS]
 *                       frameInference averages each channel → outClass[9]
 *
 *   3. mVelocityModel → same shape as mClassModel → outVelocity[9]
 *
 * All models end with Sigmoid, so all raw outputs are in [0, 1].
 */
class DrumCNN
{
public:
    DrumCNN();

    ~DrumCNN() = default;

    /**
     * Reset all CNN sub-model internal states.
     * Call before processing a new audio segment.
     */
    void reset();

    /**
     * Run inference for one Mel-spectrogram frame.
     *
     * @param inData      Pointer to DRUM_NUM_MEL_BINS floats.
     * @param outOnset    Output onset probability  [size == 1].
     * @param outClass    Output drum-class probs   [size == NUM_DRUM_CLASSES].
     * @param outVelocity Output velocity estimates [size == NUM_DRUM_CLASSES].
     */
    void frameInference(const float* inData,
                        std::vector<float>& outOnset,
                        std::vector<float>& outClass,
                        std::vector<float>& outVelocity);

private:
    // ── Helpers ─────────────────────────────────────────────────────────────

    /**
     * Average a flat array of (num_channels × DRUM_NUM_MEL_BINS) values
     * into an output vector of length num_channels.
     * Mirrors the global-average-pooling step done after the final Conv2D.
     */
    static void _channelMeanPool(const float* raw, int num_channels, std::vector<float>& out);

    // ── Input buffer ────────────────────────────────────────────────────────
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) std::array<float, DRUM_NUM_MEL_BINS> mInputArray {};

    // ── Internal raw output buffers (before pooling) ─────────────────────────
    // Onset:    1  ch × 128 bins = 128 values
    // Class:    9  ch × 128 bins = 1152 values
    // Velocity: 9  ch × 128 bins = 1152 values
    static constexpr int kOnsetRawSize = 1 * DRUM_NUM_MEL_BINS;
    static constexpr int kClassRawSize = NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS;
    static constexpr int kVelocityRawSize = NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS;

    // ── Model 1 : Onset ──────────────────────────────────────────────────────
    //   in:  [1 ch × 128 bins]
    //   L1:  Conv2D(1→8 ch, freq=128, k=3×3, pad=1) + ReLU  → 8×128
    //   L2:  Conv2D(8→1 ch, freq=128, k=3×3, pad=1) + Sigmoid → 1×128
    //   pool: mean over 128 bins → scalar onset probability
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS, // input  = 1 ch × 128 bins
                     kOnsetRawSize, // output = 1 ch × 128 bins
                     RTNeural::Conv2DT<float, 1, 8, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, 8 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 8, 1, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::SigmoidActivationT<float, kOnsetRawSize>>
        mOnsetModel;

    // ── Model 2 : Drum Classifier ────────────────────────────────────────────
    //   in:  [1 ch × 128 bins]
    //   L1:  Conv2D(1→16 ch, freq=128, k=5×5, pad=2) + ReLU  → 16×128
    //   L2:  Conv2D(16→9 ch, freq=128, k=3×3, pad=1) + Sigmoid → 9×128
    //   pool: per-channel mean → 9 class probabilities
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     kClassRawSize,
                     RTNeural::Conv2DT<float, 1, 16, DRUM_NUM_MEL_BINS, 5, 5, 1, 2, false>,
                     RTNeural::ReLuActivationT<float, 16 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 16, NUM_DRUM_CLASSES, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::SigmoidActivationT<float, kClassRawSize>>
        mClassModel;

    // ── Model 3 : Velocity Regressor ─────────────────────────────────────────
    //   Identical architecture to mClassModel; trained with velocity targets.
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     kVelocityRawSize,
                     RTNeural::Conv2DT<float, 1, 16, DRUM_NUM_MEL_BINS, 5, 5, 1, 2, false>,
                     RTNeural::ReLuActivationT<float, 16 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 16, NUM_DRUM_CLASSES, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::SigmoidActivationT<float, kVelocityRawSize>>
        mVelocityModel;
};

#endif // DrumCNN_h
