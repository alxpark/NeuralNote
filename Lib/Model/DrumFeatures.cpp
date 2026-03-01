//
// DrumFeatures.cpp
// NeuralNote - Drum AI Model
//

#include "DrumFeatures.h"

DrumFeatures::DrumFeatures()
    : mMemoryInfo(nullptr)
    , mSession(nullptr)
{
    mMemoryInfo = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    mSessionOptions.SetInterOpNumThreads(1);
    mSessionOptions.SetIntraOpNumThreads(1);

    // Load drum Mel-spectrogram ONNX model from compiled binary data.
    // The model converts raw audio → Mel-spectrogram frames.
    mSession = Ort::Session(
        mEnv, BinaryData::drum_features_model_ort, BinaryData::drum_features_model_ortSize, mSessionOptions);
}

const float* DrumFeatures::computeFeatures(float* inAudio, size_t inNumSamples, size_t& outNumFrames)
{
    // Build input tensor shape: [batch=1, num_samples, channels=1]
    mInputShape[0] = 1;
    mInputShape[1] = static_cast<int64_t>(inNumSamples);
    mInputShape[2] = 1;

    mInput.clear();
    mInput.push_back(
        Ort::Value::CreateTensor<float>(mMemoryInfo, inAudio, inNumSamples, mInputShape.data(), mInputShape.size()));

    // Run the Mel-spectrogram model
    mOutput = mSession.Run(mRunOptions, mInputNames, mInput.data(), 1, mOutputNames, 1);

    // Validate output shape: expected [1, num_frames, DRUM_NUM_MEL_BINS]
    auto out_shape = mOutput[0].GetTensorTypeAndShapeInfo().GetShape();
    assert(out_shape[0] == 1 && out_shape[2] == DRUM_NUM_MEL_BINS);

    outNumFrames = static_cast<size_t>(out_shape[1]);

    mInput.clear();

    return mOutput[0].GetTensorData<float>();
}
