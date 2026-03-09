//
// DrumNotes.cpp
// NeuralNote - Drum AI Model
//

#include "DrumNotes.h"
#include <iostream>
#include <numeric>
#include <algorithm>

std::vector<Notes::Event> DrumNotes::convert(const std::vector<std::vector<float>>& inOnsetPG,
                                             const std::vector<std::vector<float>>& inClassPG,
                                             const std::vector<std::vector<float>>& inVelocityPG,
                                             const ConvertParams& inParams)
{
    std::vector<Notes::Event> events;
    events.reserve(512);

    const auto numFrames = static_cast<int>(inOnsetPG.size());
    if (numFrames == 0)
        return events;

    assert(inClassPG.size() == static_cast<size_t>(numFrames));
    assert(inVelocityPG.size() == static_cast<size_t>(numFrames));
    assert(inOnsetPG[0].size() == 1);
    assert(inClassPG[0].size() == NUM_DRUM_CLASSES);
    assert(inVelocityPG[0].size() == NUM_DRUM_CLASSES);

    // ── Debug: onset statistics ───────────────────────────────────────────
    float minOnset = 1.0f, maxOnset = 0.0f, sumOnset = 0.0f;
    int framesAboveThreshold = 0;
    for (const auto& row : inOnsetPG) {
        float v = row[0];
        minOnset = std::min(minOnset, v);
        maxOnset = std::max(maxOnset, v);
        sumOnset += v;
        if (v >= inParams.onsetThreshold) ++framesAboveThreshold;
    }
    std::cout << "[DrumNotes] frames=" << numFrames
              << " onsetThresh=" << inParams.onsetThreshold
              << " classThresh=" << inParams.classThreshold
              << " minGap=" << inParams.minHitGapFrames << "\n";
    std::cout << "[DrumNotes] onset min=" << minOnset
              << " max=" << maxOnset
              << " mean=" << (sumOnset / numFrames)
              << " framesAboveThresh=" << framesAboveThreshold << "\n";

    // ── Debug: class statistics ───────────────────────────────────────────
    std::array<float, NUM_DRUM_CLASSES> maxClassProb {};
    maxClassProb.fill(0.0f);
    for (const auto& row : inClassPG)
        for (int c = 0; c < NUM_DRUM_CLASSES; ++c)
            maxClassProb[c] = std::max(maxClassProb[c], row[c]);
    std::cout << "[DrumNotes] classMaxProb:";
    for (int c = 0; c < NUM_DRUM_CLASSES; ++c)
        std::cout << " [" << c << "]=" << maxClassProb[c];
    std::cout << "\n";

    // Initialise last-hit tracker to far in the past
    mLastHitFrame.fill(-1000);

    int suppressedByLocalMax = 0;
    int suppressedByClassThresh = 0;
    int suppressedByGap = 0;

    for (int frameIdx = 0; frameIdx < numFrames; ++frameIdx) {
        const float onsetProb = inOnsetPG[frameIdx][0];

        // ── Step 1: Is this a hit frame? ─────────────────────────────────
        if (onsetProb < inParams.onsetThreshold)
            continue;

        // Suppress if previous frame was also above threshold (local maximum check)
        const bool prevAbove = (frameIdx > 0) && (inOnsetPG[frameIdx - 1][0] >= onsetProb);
        const bool nextAbove = (frameIdx < numFrames - 1) && (inOnsetPG[frameIdx + 1][0] > onsetProb);
        if (prevAbove || nextAbove) {
            ++suppressedByLocalMax;
            continue;
        }

        // ── Step 2: Which drum class(es) are active? ─────────────────────
        for (int classIdx = 0; classIdx < NUM_DRUM_CLASSES; ++classIdx) {
            const float classProb = inClassPG[frameIdx][classIdx];
            if (classProb < inParams.classThreshold) {
                ++suppressedByClassThresh;
                continue;
            }

            // Enforce minimum gap between hits on same drum class
            if (frameIdx - mLastHitFrame[classIdx] < inParams.minHitGapFrames) {
                ++suppressedByGap;
                continue;
            }

            mLastHitFrame[classIdx] = frameIdx;

            // ── Step 3: Determine MIDI velocity ──────────────────────────
            const float rawVelocity = inVelocityPG[frameIdx][classIdx];
            const int midiVelocity = _toMidiVelocity(rawVelocity);

            // ── Step 4: Build event ───────────────────────────────────────
            const int midiNote = DRUM_MIDI_MAP[classIdx];
            const int endFrame = std::min(frameIdx + DRUM_NOTE_DURATION_FRAMES, numFrames - 1);
            const double startTime = _frameToTime(frameIdx);
            const double endTime = _frameToTime(endFrame);

            events.push_back(Notes::Event {
                startTime,
                endTime,
                frameIdx,
                endFrame,
                midiNote,
                static_cast<double>(midiVelocity) / 127.0,
                {} // no pitch bends for drums
            });
        }
    }

    std::cout << "[DrumNotes] result=" << events.size() << " notes"
              << " | suppressed: localMax=" << suppressedByLocalMax
              << " classThresh=" << suppressedByClassThresh
              << " gap=" << suppressedByGap << "\n";

    Notes::sortEvents(events);
    return events;
}

void DrumNotes::clear()
{
    mLastHitFrame.fill(-1000);
}

int DrumNotes::_toMidiVelocity(float rawVelocity)
{
    const int scaled = static_cast<int>(std::round(rawVelocity * DRUM_VELOCITY_SCALE));
    return std::max(DRUM_VELOCITY_MIN, std::min(127, scaled));
}

double DrumNotes::_frameToTime(int frameIdx)
{
    return (static_cast<double>(frameIdx) * DRUM_FFT_HOP) / static_cast<double>(DRUM_SAMPLE_RATE);
}
