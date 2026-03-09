//
// DrumPitch.cpp
// NeuralNote - Drum AI Model
//
// Drum transcription pipeline.
// Uses energy-based spectral analysis for onset/class detection.
// CNN path is available once real model weights are trained.
//

#include "DrumPitch.h"
#include <iostream>
#include <algorithm>
#include <cmath>

// ─────────────────────────────────────────────────────────────────────────────
// Mel-bin frequency bands for drum class discrimination.
// DRUM_SAMPLE_RATE=22050, DRUM_FFT_SIZE=2048, DRUM_NUM_MEL_BINS=128
// Approximate bin→Hz mapping (Mel scale, fmin=0, fmax=11025):
//   bin  0 ≈    0 Hz    bin 10 ≈  250 Hz    bin 18 ≈  550 Hz
//   bin 25 ≈  900 Hz    bin 35 ≈ 1700 Hz    bin 45 ≈ 3000 Hz
//   bin 55 ≈ 4500 Hz    bin 65 ≈ 6000 Hz    bin 80 ≈ 8200 Hz
// ─────────────────────────────────────────────────────────────────────────────
struct BandRange { int lo, hi; };

// Primary frequency band for each drum class.
// Chosen to be as discriminative as possible.
//   0 Kick:      sub-bass punch      (0-250 Hz)
//   1 Snare:     crack / snap        (1700-3500 Hz)
//   2 Closed HH: high shimmer        (8000+ Hz)
//   3 Open HH:   mid-high shimmer    (6000-8500 Hz)
//   4 Low Tom:   low-bass            (80-350 Hz)
//   5 Mid Tom:   mid-bass            (250-700 Hz)
//   6 High Tom:  upper-bass          (530-1200 Hz)
//   7 Crash:     broad high          (4300+ Hz)
//   8 Ride:      bright high         (6000+ Hz)
static constexpr BandRange kDrumBands[NUM_DRUM_CLASSES] = {
    { 0, 10},   // 0  Kick
    {35, 50},   // 1  Snare
    {80,128},   // 2  Closed HH
    {68, 85},   // 3  Open HH
    { 4, 14},   // 4  Low Tom
    {10, 22},   // 5  Mid Tom
    {17, 30},   // 6  High Tom
    {55,128},   // 7  Crash
    {65,128},   // 8  Ride
};

static float bandMean(const float* frame, int lo, int hi)
{
    float sum = 0.0f;
    for (int b = lo; b < hi; ++b) sum += frame[b];
    return sum / float(hi - lo);
}

// ─────────────────────────────────────────────────────────────────────────────

void DrumPitch::reset()
{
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
    mParams.onsetThreshold  = inOnsetThreshold;
    mParams.classThreshold  = inClassThreshold;
    mParams.minHitGapFrames = inMinHitGapFrames;
}

void DrumPitch::transcribeToMIDI(float* inAudio, int inNumSamples)
{
    // ── Step 1: Compute Mel-spectrogram features ──────────────────────────
    const float* melFrames =
        mFeaturesCalculator.computeFeatures(inAudio, static_cast<size_t>(inNumSamples), mNumFrames);

    if (mNumFrames == 0)
        return;

    // ── Step 2: Allocate posteriorgram buffers ────────────────────────────
    mOnsetPG.assign(mNumFrames, std::vector<float>(1, 0.0f));
    mClassPG.assign(mNumFrames, std::vector<float>(NUM_DRUM_CLASSES, 0.0f));
    mVelocityPG.assign(mNumFrames, std::vector<float>(NUM_DRUM_CLASSES, 0.0f));

    // ── Step 3: Energy-based onset and classification ─────────────────────
    _computeEnergyPG(melFrames);

    // ── Step 4: Convert posteriorgrams to drum events ─────────────────────
    mNoteEvents = mDrumNotes.convert(mOnsetPG, mClassPG, mVelocityPG, mParams);

    std::cout << "[DrumPitch] transcribeToMIDI: " << mNumFrames
              << " frames → " << mNoteEvents.size() << " notes\n";
}

void DrumPitch::_computeEnergyPG(const float* melFrames)
{
    const int nFrames = static_cast<int>(mNumFrames);

    // ── 3a: Total mean energy per frame ──────────────────────────────────
    std::vector<float> energy(nFrames, 0.0f);
    for (int f = 0; f < nFrames; ++f) {
        const float* frame = melFrames + f * DRUM_NUM_MEL_BINS;
        float e = 0.0f;
        for (int b = 0; b < DRUM_NUM_MEL_BINS; ++b) e += frame[b];
        energy[f] = e / DRUM_NUM_MEL_BINS;
    }

    // ── 3b: Spectral flux onset probability ──────────────────────────────
    // Positive half-wave rectified energy difference, scaled to ~[0, 1].
    // A typical drum transient in a normalised recording increases mean
    // energy by ~0.1–0.3 units, so a scale of 4× maps strong hits to ~0.8+.
    for (int f = 0; f < nFrames; ++f) {
        float prev = (f > 0) ? energy[f - 1] : energy[f];
        float flux = std::max(0.0f, energy[f] - prev);
        mOnsetPG[f][0] = std::min(1.0f, flux * 4.0f);
    }

    // ── 3c: Band energy → class probability ──────────────────────────────
    // Class probability = raw mel band mean energy (already in [0, 1]).
    // No cross-band normalisation: lets the energy gate work naturally
    // (silence → all classes near 0; loud hits → active bands above threshold).
    for (int f = 0; f < nFrames; ++f) {
        const float* frame = melFrames + f * DRUM_NUM_MEL_BINS;
        for (int c = 0; c < NUM_DRUM_CLASSES; ++c) {
            float e = bandMean(frame, kDrumBands[c].lo, kDrumBands[c].hi);
            mClassPG[f][c]    = e;
            mVelocityPG[f][c] = e;
        }
    }
}

void DrumPitch::updateMIDI()
{
    mNoteEvents = mDrumNotes.convert(mOnsetPG, mClassPG, mVelocityPG, mParams);
    std::cout << "[DrumPitch::updateMIDI] " << mNoteEvents.size() << " notes\n";
}

const std::vector<Notes::Event>& DrumPitch::getNoteEvents() const
{
    return mNoteEvents;
}
