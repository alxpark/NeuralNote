//
// DrumNotes.h
// NeuralNote - Drum AI Model
//
// Converts DrumCNN posteriorgrams (onset / class / velocity) into
// a list of drum hit events suitable for MIDI export.
//

#ifndef DrumNotes_h
#define DrumNotes_h

#include <cassert>
#include <cmath>
#include <vector>

#include "DrumConstants.h"
#include "Notes.h" // reuse Notes::Event for MIDI compatibility

/**
 * Converts DrumCNN output posteriorgrams into a list of drum hit events.
 *
 * Unlike the pitched-instrument Notes class, DrumNotes:
 *  - Does NOT perform pitch-bend or contour analysis.
 *  - Produces events with a fixed, short duration (DRUM_NOTE_DURATION_FRAMES).
 *  - Maps drum classes to General MIDI note numbers (channel 10).
 *  - Scales the velocity posteriorgram to a MIDI velocity (1–127).
 *
 * The output is expressed as a std::vector<Notes::Event> to remain compatible
 * with the rest of the NeuralNote pipeline (MIDI file writer, piano roll, etc.).
 */
class DrumNotes
{
public:
    /**
     * Parameters for drum event extraction.
     */
    struct ConvertParams {
        /** Minimum onset probability to consider a frame a drum hit. */
        float onsetThreshold = DRUM_ONSET_THRESHOLD;

        /** Minimum class probability for a drum class to be active in a hit frame. */
        float classThreshold = DRUM_CLASS_THRESHOLD;

        /**
         * Minimum gap (in frames) between two hits on the same drum class.
         * Prevents the same hit from being detected multiple times.
         */
        int minHitGapFrames = 2;
    };

    /**
     * Extract drum events from posteriorgrams produced by DrumCNN.
     *
     * @param inOnsetPG    Onset posteriorgram    [num_frames × 1]
     * @param inClassPG    Class posteriorgram    [num_frames × NUM_DRUM_CLASSES]
     * @param inVelocityPG Velocity posteriorgram [num_frames × NUM_DRUM_CLASSES]
     * @param inParams     Extraction parameters.
     * @return List of drum hit events as Notes::Event (pitch = GM drum note).
     */
    std::vector<Notes::Event> convert(const std::vector<std::vector<float>>& inOnsetPG,
                                      const std::vector<std::vector<float>>& inClassPG,
                                      const std::vector<std::vector<float>>& inVelocityPG,
                                      const ConvertParams& inParams = ConvertParams {});

    /** Release any cached memory. */
    void clear();

private:
    /**
     * Convert a raw velocity value (0–1) to a MIDI velocity (1–127).
     * Clamps the result to [DRUM_VELOCITY_MIN, 127].
     */
    static int _toMidiVelocity(float rawVelocity);

    /**
     * Convert a frame index to a time position in seconds.
     * Uses DRUM_SAMPLE_RATE and DRUM_FFT_HOP constants.
     */
    static double _frameToTime(int frameIdx);

    // Per-class last-hit frame tracking (for minimum gap enforcement)
    std::array<int, NUM_DRUM_CLASSES> mLastHitFrame {};
};

#endif // DrumNotes_h
