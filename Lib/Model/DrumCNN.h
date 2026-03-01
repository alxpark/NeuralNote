//
// DrumCNN.h
// NeuralNote - Drum AI Model
//
// Three-model CNN inference engine for drum/percussion transcription.
// Runs RTNeural models to produce onset, drum-class and velocity posteriorgrams.
//

#ifndef DrumCNN_h
#define DrumCNN_h

#include <array>
#include <vector>

#include "RTNeural/RTNeural.h"
#include "BinaryData.h"
#include "DrumConstants.h"

/**
 * DrumCNN – real-time CNN inference for drum transcription.
 *
 * Accepts a single analysis frame of Mel-spectrogram features and outputs
 * three posteriorgrams that are later decoded by DrumNotes::convert():
 *
 *   1. Onset PG    [1]              – probability of a drum hit in this frame.
 *   2. Class PG    [NUM_DRUM_CLASSES] – per-class probability (which drum?).
 *   3. Velocity PG [NUM_DRUM_CLASSES] – per-class MIDI velocity (how hard?).
 *
 * Architecture (per model):
 *   Conv2D(1 ch → 16 ch, kernel 3×3) → ReLU → Conv2D(16 ch → 1 ch, 1×1) → Sigmoid/Softmax
 *
 * All three models share the same input – one Mel frame of shape
 * [DRUM_NUM_MEL_BINS × 1] – so they can be run in parallel.
 */
class DrumCNN
{
public:
    DrumCNN();

    ~DrumCNN() = default;

    /**
     * Reset the internal state of all CNN sub-models.
     * Call this before processing a new audio segment.
     */
    void reset();

    /**
     * Run inference for a single Mel-spectrogram frame.
     *
     * @param inData        Pointer to DRUM_NUM_MEL_BINS floats (one frame).
     * @param outOnset      Output onset probability [size: 1].
     * @param outClass      Output drum-class probabilities [size: NUM_DRUM_CLASSES].
     * @param outVelocity   Output velocity predictions   [size: NUM_DRUM_CLASSES].
     */
    void frameInference(const float* inData,
                        std::vector<float>& outOnset,
                        std::vector<float>& outClass,
                        std::vector<float>& outVelocity);

private:
    // ── Input buffer ────────────────────────────────────────────────────────
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) std::array<float, DRUM_NUM_MEL_BINS> mInputArray {};

    // ── Model 1 : Onset ─────────────────────────────────────────────────────
    // Input : [DRUM_NUM_MEL_BINS]
    // Hidden: Conv2D(1→16, 3×3) + ReLU, Conv2D(16→1, 1×1) + Sigmoid
    // Output: [DRUM_ONSET_OUT]  (probability of a hit)
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     DRUM_ONSET_OUT,
                     RTNeural::Conv2DT<float, 1, 16, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, 16 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 16, 1, DRUM_ONSET_OUT, 1, 1, 1, 0, false>,
                     RTNeural::SigmoidActivationT<float, DRUM_ONSET_OUT>>
        mOnsetModel;

    // ── Model 2 : Drum Classifier ────────────────────────────────────────────
    // Input : [DRUM_NUM_MEL_BINS]
    // Hidden: Conv2D(1→32, 5×5) + ReLU, Conv2D(32→NUM_DRUM_CLASSES, 1×1) + Sigmoid
    // Output: [NUM_DRUM_CLASSES]  (per-class probability)
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     DRUM_CLASS_OUT,
                     RTNeural::Conv2DT<float, 1, 32, DRUM_NUM_MEL_BINS, 5, 5, 1, 2, false>,
                     RTNeural::ReLuActivationT<float, 32 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 32, DRUM_CLASS_OUT, DRUM_CLASS_OUT, 1, 1, 1, 0, false>,
                     RTNeural::SigmoidActivationT<float, DRUM_CLASS_OUT>>
        mClassModel;

    // ── Model 3 : Velocity Regressor ─────────────────────────────────────────
    // Identical architecture to the classifier but predicts continuous velocity.
    // Output: [NUM_DRUM_CLASSES]  (per-class velocity, 0–1)
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     DRUM_CLASS_OUT,
                     RTNeural::Conv2DT<float, 1, 32, DRUM_NUM_MEL_BINS, 5, 5, 1, 2, false>,
                     RTNeural::ReLuActivationT<float, 32 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 32, DRUM_CLASS_OUT, DRUM_CLASS_OUT, 1, 1, 1, 0, false>,
                     RTNeural::SigmoidActivationT<float, DRUM_CLASS_OUT>>
        mVelocityModel;
};

#endif // DrumCNN_h
