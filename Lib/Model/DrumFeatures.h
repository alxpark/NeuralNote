//
// DrumFeatures.h
// NeuralNote - Drum AI Model
//
// Mel-spectrogram feature extractor using JUCE dsp::FFT.
// No ONNX model required - uses precomputed Mel filterbank from DrumMelFilterbank.h.
//
// Processing chain per call to computeFeatures():
//   1. Resample if needed (assumed input is already at DRUM_SAMPLE_RATE)
//   2. Frame audio at HOP_LENGTH intervals, N_FFT size
//   3. Apply Hann window
//   4. FFT → power spectrum [N_FFT/2+1]
//   5. Multiply by Mel filterbank [N_FFT/2+1 × N_MELS]
//   6. log10 + normalize → [0, 1]
//

#ifndef DrumFeatures_h
#define DrumFeatures_h

#include <JuceHeader.h>
#include <vector>
#include "DrumConstants.h"

class DrumFeatures
{
public:
    DrumFeatures();
    ~DrumFeatures() = default;

    /**
     * Compute Mel-spectrogram frames from raw audio.
     *
     * @param inAudio      Pointer to mono audio samples (at DRUM_SAMPLE_RATE).
     * @param inNumSamples Number of input samples.
     * @param outNumFrames Set to the number of output frames.
     * @return Pointer to flat frame data: [outNumFrames × DRUM_NUM_MEL_BINS].
     *         Valid until the next call.
     */
    const float* computeFeatures(const float* inAudio, size_t inNumSamples, size_t& outNumFrames);

private:
    // Hann window [DRUM_FFT_SIZE]
    std::vector<float> mHannWindow;

    // JUCE FFT (order = log2(DRUM_FFT_SIZE) = 11 for 2048)
    juce::dsp::FFT mFFT;

    // FFT work buffer [DRUM_FFT_SIZE * 2] (interleaved complex)
    std::vector<float> mFFTBuffer;

    // Power spectrum [DRUM_FFT_SIZE / 2 + 1]
    std::vector<float> mPowerSpec;

    // Output Mel frames [numFrames × DRUM_NUM_MEL_BINS]
    std::vector<float> mMelFrames;
};

#endif // DrumFeatures_h
