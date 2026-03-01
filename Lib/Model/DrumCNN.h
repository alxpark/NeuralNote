//
// DrumCNN.h
// NeuralNote - Drum AI Model
//
// Three-model CNN inference engine for drum/percussion transcription.
//
// RTNeural Conv2DT template signature:
//   Conv2DT<T, in_ch, out_ch, num_features_in, k_time, k_feat, dilation, stride, valid_pad>
//
//   num_features_out = (valid_pad=false, stride=1) → same as num_features_in
//   layer N+1 must have: num_filters_in = layer N's num_filters_out
//                        num_features_in = layer N's num_features_out
//
// *** All levels use stride=1, dilation=1 for same-size output. ***
//
// Model raw output layout (flat):  out_ch × num_features_in  (channels major)
// _channelMeanPool() compresses → one scalar per output channel.
//

#ifndef DrumCNN_h
#define DrumCNN_h

#include <array>
#include <numeric>
#include <vector>

#include "RTNeural/RTNeural.h"
#include "BinaryData.h"
#include "DrumConstants.h"

class DrumCNN
{
public:
    DrumCNN();
    ~DrumCNN() = default;

    void reset();

    /**
     * Run per-frame inference.
     * @param inData      DRUM_NUM_MEL_BINS floats (one Mel-spectrogram frame).
     * @param outOnset    [1]                – hit probability (0–1).
     * @param outClass    [NUM_DRUM_CLASSES] – per-class probability (0–1).
     * @param outVelocity [NUM_DRUM_CLASSES] – per-class velocity (0–1).
     */
    void frameInference(const float* inData,
                        std::vector<float>& outOnset,
                        std::vector<float>& outClass,
                        std::vector<float>& outVelocity);

private:
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) std::array<float, DRUM_NUM_MEL_BINS> mInputArray {};

    // ── Raw output sizes ─────────────────────────────────────────────────────
    //  onset:    1               ch × 128 bins = 128
    //  class:    NUM_DRUM_CLASSES ch × 128 bins = 9 × 128 = 1152
    //  velocity: NUM_DRUM_CLASSES ch × 128 bins = 9 × 128 = 1152
    static constexpr int kOnsetRawSize = 1 * DRUM_NUM_MEL_BINS;
    static constexpr int kClassRawSize = NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS;
    static constexpr int kVelocityRawSize = NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS;

    // ── Model 1 : Onset ──────────────────────────────────────────────────────
    // Conv2DT<T, in_ch, out_ch, num_feat, k_t, k_f, dil, stride, valid_pad>
    // L1: (1→8  ch, feat=128, k_t=3, k_f=3, dil=1, stride=1, same) → 8×128=1024, ReLU
    // L2: (8→1  ch, feat=128, k_t=3, k_f=3, dil=1, stride=1, same) → 1×128=128,  ReLU
    // Dense: (128 → 1) → Sigmoid
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     1,
                     RTNeural::Conv2DT<float, 1, 8, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, 8 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 8, 1, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, 1 * DRUM_NUM_MEL_BINS>,
                     RTNeural::DenseT<float, 1 * DRUM_NUM_MEL_BINS, 1>,
                     RTNeural::SigmoidActivationT<float, 1>>
        mOnsetModel;

    // ── Model 2 : Drum Classifier ────────────────────────────────────────────
    // L1: (1→16 ch, feat=128, k_t=3, k_f=3, dil=1, stride=1, same) → 16×128=2048, ReLU
    // L2: (16→9 ch, feat=128, k_t=3, k_f=3, dil=1, stride=1, same) → 9×128=1152,  ReLU
    // Dense: (1152 → 9) → Sigmoid
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     NUM_DRUM_CLASSES,
                     RTNeural::Conv2DT<float, 1, 16, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, 16 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 16, NUM_DRUM_CLASSES, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS>,
                     RTNeural::DenseT<float, NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS, NUM_DRUM_CLASSES>,
                     RTNeural::SigmoidActivationT<float, NUM_DRUM_CLASSES>>
        mClassModel;

    // ── Model 3 : Velocity Regressor ─────────────────────────────────────────
    // Same architecture as mClassModel; trained with velocity targets (0–1).
    RTNeural::ModelT<float,
                     DRUM_NUM_MEL_BINS,
                     NUM_DRUM_CLASSES,
                     RTNeural::Conv2DT<float, 1, 16, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, 16 * DRUM_NUM_MEL_BINS>,
                     RTNeural::Conv2DT<float, 16, NUM_DRUM_CLASSES, DRUM_NUM_MEL_BINS, 3, 3, 1, 1, false>,
                     RTNeural::ReLuActivationT<float, NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS>,
                     RTNeural::DenseT<float, NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS, NUM_DRUM_CLASSES>,
                     RTNeural::SigmoidActivationT<float, NUM_DRUM_CLASSES>>
        mVelocityModel;
};

#endif // DrumCNN_h
