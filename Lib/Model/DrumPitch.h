//
// DrumPitch.h
// NeuralNote - Drum AI Model
//
// Orchestrates the full drum transcription pipeline:
//   DrumFeatures → DrumCNN → DrumNotes → Notes::Event list
//
// Counterpart to BasicPitch for the percussion instrument path.
//

#ifndef DrumPitch_h
#define DrumPitch_h

#include "DrumConstants.h"
#include "DrumFeatures.h"
#include "DrumNotes.h"
#include "Notes.h"

/**
 * High-level orchestrator for drum/percussion MIDI transcription.
 *
 * Usage:
 *   DrumPitch dp;
 *   dp.transcribeToMIDI(audioPtr, numSamples);
 *   auto& events = dp.getNoteEvents();
 */
class DrumPitch
{
public:
    DrumPitch() = default;

    /** Reset all pipeline state. Clears posteriorgrams and note events. */
    void reset();

    /**
     * Set detection parameters for drum event extraction.
     *
     * @param inOnsetThreshold  Hit detection threshold (0.05–0.95, default 0.35).
     *                          Higher → fewer but more confident hits.
     * @param inClassThreshold  Per-class activation threshold (0.05–0.95).
     * @param inMinHitGapFrames Minimum frames between two hits on the same class.
     */
    void setParameters(float inOnsetThreshold, float inClassThreshold, int inMinHitGapFrames = 2);

    /**
     * Transcribe raw audio to a list of drum MIDI events.
     *
     * @param inAudio      Mono audio buffer at DRUM_SAMPLE_RATE Hz.
     * @param inNumSamples Number of samples in the buffer.
     */
    void transcribeToMIDI(float* inAudio, int inNumSamples);

    /**
     * Re-run only the DrumNotes post-processing step with updated parameters.
     * Avoids re-running feature extraction and CNN inference.
     */
    void updateMIDI();

    /** @return Reference to the most recently computed drum event list. */
    const std::vector<Notes::Event>& getNoteEvents() const;

private:
    // Posteriorgrams (shape: [num_frames × dim])
    std::vector<std::vector<float>> mOnsetPG; // [frames × 1]
    std::vector<std::vector<float>> mClassPG; // [frames × NUM_DRUM_CLASSES]
    std::vector<std::vector<float>> mVelocityPG; // [frames × NUM_DRUM_CLASSES]

    std::vector<Notes::Event> mNoteEvents;

    DrumNotes::ConvertParams mParams;
    size_t mNumFrames = 0;

    DrumFeatures mFeaturesCalculator;
    DrumNotes mDrumNotes;

    /** Compute onset/class/velocity posteriorgrams from raw Mel frames. */
    void _computeEnergyPG(const float* melFrames);
};

#endif // DrumPitch_h
