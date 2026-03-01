//
// DrumFeatures.h
// NeuralNote - Drum AI Model
//
// Mel-spectrogram based feature extractor for drum/percussion transcription.
// Replaces the CQT + Harmonic Stacking approach used for pitched instruments.
// Uses ONNX Runtime to compute Mel-spectrogram via drum_features_model.ort.
//

#ifndef DrumFeatures_h
#define DrumFeatures_h

#include <cassert>
#include <vector>
#include <onnxruntime_cxx_api.h>

#include "BinaryData.h"
#include "DrumConstants.h"

/**
 * Computes Mel-spectrogram features from raw audio for drum transcription.
 *
 * The output tensor has shape [1, num_frames, DRUM_NUM_MEL_BINS] and is
 * suitable as input to DrumCNN::frameInference().
 *
 * Unlike the pitched-instrument Features class (which uses CQT + harmonic
 * stacking), this extractor uses a standard Mel-filterbank because:
 *  - Drum sounds have irregular / noisy harmonic structures.
 *  - A wider frequency coverage (captured by Mel bins) better separates
 *    kick (low), snare (mid), and cymbal (high) content.
 */
class DrumFeatures
{
public:
    DrumFeatures();

    ~DrumFeatures() = default;

    /**
     * Compute Mel-spectrogram features for a complete audio signal.
     *
     * @param inAudio        Pointer to mono audio samples at DRUM_SAMPLE_RATE Hz.
     * @param inNumSamples   Number of audio samples.
     * @param outNumFrames   Output: number of analysis frames produced.
     * @return Pointer to the flat feature buffer with layout
     *         [frame, mel_bin]  (row-major, num_frames × DRUM_NUM_MEL_BINS).
     */
    const float* computeFeatures(float* inAudio, size_t inNumSamples, size_t& outNumFrames);

private:
    // ONNX Runtime I/O tensors
    std::vector<Ort::Value> mInput;
    std::vector<Ort::Value> mOutput;

    // Dynamic input shape: [1, num_samples, 1]
    std::array<int64_t, 3> mInputShape;

    // Model I/O names (must match the exported ONNX graph)
    const char* mInputNames[1] = {"audio_input"};
    const char* mOutputNames[1] = {"mel_spectrogram"};

    // ONNX Runtime session objects
    Ort::MemoryInfo mMemoryInfo;
    Ort::SessionOptions mSessionOptions;
    Ort::Env mEnv;
    Ort::Session mSession;
    Ort::RunOptions mRunOptions;
};

#endif // DrumFeatures_h
