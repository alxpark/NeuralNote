//
// DrumPitch.cpp
// NeuralNote - Drum AI Model
//

#include "DrumPitch.h"

void DrumPitch::reset()
{
    mDrumCNN.reset();
    mDrumNotes.clear();

    mOnsetPG.clear();
    mOnsetPG.shrink_to_fit();
    mClassPG.clear();
    mClassPG.shrink_to_fit();
    mVelocityPG.clear();
    mVelocityPG.shrink_to_fit();
    mNoteEvents.clear();
    mNoteEvents.shrink_to_fit();

    mNumFrames = 0;
}

void DrumPitch::setParameters(float inOnsetThreshold, float inClassThreshold, int inMinHitGapFrames)
{
    mParams.onsetThreshold = inOnsetThreshold;
    mParams.classThreshold = inClassThreshold;
    mParams.minHitGapFrames = inMinHitGapFrames;
}

void DrumPitch::transcribeToMIDI(float* inAudio, int inNumSamples)
{
    // ── Step 1: Compute Mel-spectrogram features ──────────────────────────
    const float* melFrames =
        mFeaturesCalculator.computeFeatures(inAudio, static_cast<size_t>(inNumSamples), mNumFrames);

    // ── Step 2: Allocate posteriorgram buffers ────────────────────────────
    mOnsetPG.assign(mNumFrames, std::vector<float>(1, 0.0f));
    mClassPG.assign(mNumFrames, std::vector<float>(NUM_DRUM_CLASSES, 0.0f));
    mVelocityPG.assign(mNumFrames, std::vector<float>(NUM_DRUM_CLASSES, 0.0f));

    // ── Step 3: CNN inference – one frame at a time ───────────────────────
    mDrumCNN.reset();

    for (size_t frameIdx = 0; frameIdx < mNumFrames; ++frameIdx) {
        const float* frameData = melFrames + frameIdx * DRUM_NUM_MEL_BINS;
        mDrumCNN.frameInference(frameData, mOnsetPG[frameIdx], mClassPG[frameIdx], mVelocityPG[frameIdx]);
    }

    // ── Step 4: Convert posteriorgrams to drum events ─────────────────────
    mNoteEvents = mDrumNotes.convert(mOnsetPG, mClassPG, mVelocityPG, mParams);

    // DEBUG LOG
    float maxOnset = 0.0f;
    for (const auto& row: mOnsetPG)
        maxOnset = std::max(maxOnset, row[0]);
    std::cout << "[DrumPitch] " << mNoteEvents.size() << " notes generated. Max Onset: " << maxOnset << "\n";
}

void DrumPitch::updateMIDI()
{
    // Re-run only the post-processing step (no feature/CNN re-computation).
    mNoteEvents = mDrumNotes.convert(mOnsetPG, mClassPG, mVelocityPG, mParams);

    // DEBUG LOG
    std::cout << "[DrumPitch::updateMIDI] " << mNoteEvents.size() << " notes generated.\n";
}

const std::vector<Notes::Event>& DrumPitch::getNoteEvents() const
{
    return mNoteEvents;
}
