//
// DrumCNN.cpp
// NeuralNote - Drum AI Model
//

#include "DrumCNN.h"

using json = nlohmann::json;

DrumCNN::DrumCNN()
{
    json json_onset = json::parse(BinaryData::drum_onset_model_json,
                                  BinaryData::drum_onset_model_json + BinaryData::drum_onset_model_jsonSize);
    mOnsetModel.parseJson(json_onset);

    json json_class = json::parse(BinaryData::drum_classifier_model_json,
                                  BinaryData::drum_classifier_model_json + BinaryData::drum_classifier_model_jsonSize);
    mClassModel.parseJson(json_class);

    json json_vel = json::parse(BinaryData::drum_velocity_model_json,
                                BinaryData::drum_velocity_model_json + BinaryData::drum_velocity_model_jsonSize);
    mVelocityModel.parseJson(json_vel);
}

void DrumCNN::reset()
{
    mOnsetModel.reset();
    mClassModel.reset();
    mVelocityModel.reset();
    mInputArray.fill(0.0f);
}

void DrumCNN::frameInference(const float* inData,
                             std::vector<float>& outOnset,
                             std::vector<float>& outClass,
                             std::vector<float>& outVelocity)
{
    assert(outOnset.size() == 1);
    assert(outClass.size() == NUM_DRUM_CLASSES);
    assert(outVelocity.size() == NUM_DRUM_CLASSES);

    std::copy(inData, inData + DRUM_NUM_MEL_BINS, mInputArray.begin());

    // ── Model 1: Onset ──────────────────────────────────────────────────────
    // Raw output: 1 channel × DRUM_NUM_MEL_BINS values.
    // Pool: mean across freq bins → single onset probability.
    mOnsetModel.forward(mInputArray.data());
    _channelMeanPool(mOnsetModel.getOutputs(), 1, outOnset);

    // ── Model 2: Classifier ─────────────────────────────────────────────────
    // Raw output: NUM_DRUM_CLASSES channels × DRUM_NUM_MEL_BINS values.
    // Pool: per-channel mean → 9 class probabilities.
    mClassModel.forward(mInputArray.data());
    _channelMeanPool(mClassModel.getOutputs(), NUM_DRUM_CLASSES, outClass);

    // ── Model 3: Velocity ───────────────────────────────────────────────────
    mVelocityModel.forward(mInputArray.data());
    _channelMeanPool(mVelocityModel.getOutputs(), NUM_DRUM_CLASSES, outVelocity);
}

void DrumCNN::_channelMeanPool(const float* raw, int num_channels, std::vector<float>& out)
{
    // raw layout: [ch0_bin0, ch0_bin1, ..., ch0_bin127,
    //              ch1_bin0, ch1_bin1, ..., ch1_bin127, ...]
    for (int ch = 0; ch < num_channels; ++ch) {
        const float* start = raw + ch * DRUM_NUM_MEL_BINS;
        out[static_cast<size_t>(ch)] =
            std::accumulate(start, start + DRUM_NUM_MEL_BINS, 0.0f) / static_cast<float>(DRUM_NUM_MEL_BINS);
    }
}
