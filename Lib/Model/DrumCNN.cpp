//
// DrumCNN.cpp
// NeuralNote - Drum AI Model
//

#include "DrumCNN.h"

using json = nlohmann::json;

DrumCNN::DrumCNN()
{
    // ── Load onset model weights ──────────────────────────────────────────
    json json_onset = json::parse(BinaryData::drum_onset_model_json,
                                  BinaryData::drum_onset_model_json + BinaryData::drum_onset_model_jsonSize);
    mOnsetModel.parseJson(json_onset);

    // ── Load classifier model weights ─────────────────────────────────────
    json json_class = json::parse(BinaryData::drum_classifier_model_json,
                                  BinaryData::drum_classifier_model_json + BinaryData::drum_classifier_model_jsonSize);
    mClassModel.parseJson(json_class);

    // ── Load velocity model weights ───────────────────────────────────────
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
    assert(outOnset.size() == DRUM_ONSET_OUT);
    assert(outClass.size() == DRUM_CLASS_OUT);
    assert(outVelocity.size() == DRUM_CLASS_OUT);

    // Copy to aligned input buffer
    std::copy(inData, inData + DRUM_NUM_MEL_BINS, mInputArray.begin());

    // ── Model 1: Onset ──────────────────────────────────────────────────
    mOnsetModel.forward(mInputArray.data());
    std::copy(mOnsetModel.getOutputs(), mOnsetModel.getOutputs() + DRUM_ONSET_OUT, outOnset.begin());

    // ── Model 2: Classifier ─────────────────────────────────────────────
    mClassModel.forward(mInputArray.data());
    std::copy(mClassModel.getOutputs(), mClassModel.getOutputs() + DRUM_CLASS_OUT, outClass.begin());

    // ── Model 3: Velocity ───────────────────────────────────────────────
    mVelocityModel.forward(mInputArray.data());
    std::copy(mVelocityModel.getOutputs(), mVelocityModel.getOutputs() + DRUM_CLASS_OUT, outVelocity.begin());
}
