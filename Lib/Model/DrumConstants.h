//
// DrumConstants.h
// NeuralNote - Drum AI Model
//
// Defines constants for the drum/percussion transcription pipeline.
// Counterpart to BasicPitchConstants.h for the pitched instrument pipeline.
//

#ifndef DrumConstants_h
#define DrumConstants_h

// ─────────────────────────────────────────────
// Drum kit class definitions
// Based on General MIDI Percussion Map (Channel 10)
// ─────────────────────────────────────────────

/** Number of drum instrument classes the model recognises. */
static constexpr int NUM_DRUM_CLASSES = 9;

/**
 * MIDI note numbers for each drum class (General MIDI standard).
 * Index mapping:
 *   0 → Kick Drum      (MIDI 36)
 *   1 → Snare Drum     (MIDI 38)
 *   2 → Closed Hi-Hat  (MIDI 42)
 *   3 → Open Hi-Hat    (MIDI 46)
 *   4 → Low Tom        (MIDI 41)
 *   5 → Mid Tom        (MIDI 43)
 *   6 → High Tom       (MIDI 45)
 *   7 → Crash Cymbal   (MIDI 49)
 *   8 → Ride Cymbal    (MIDI 51)
 */
static constexpr int DRUM_MIDI_MAP[NUM_DRUM_CLASSES] = {36, 38, 42, 46, 41, 43, 45, 49, 51};

// Human-readable names for each class (for debugging / UI)
static constexpr const char* DRUM_CLASS_NAMES[NUM_DRUM_CLASSES] = {
    "Kick", "Snare", "Closed HH", "Open HH", "Low Tom", "Mid Tom", "High Tom", "Crash", "Ride"};

// ─────────────────────────────────────────────
// Feature extraction parameters
// ─────────────────────────────────────────────

/** Number of Mel-spectrogram frequency bins. */
static constexpr int DRUM_NUM_MEL_BINS = 128;

/** Sample rate expected by the drum model. */
static constexpr int DRUM_SAMPLE_RATE = 22050;

/** Hop size (in samples) between consecutive analysis frames. */
static constexpr int DRUM_FFT_HOP = 256;

/** FFT window size for Mel-spectrogram computation. */
static constexpr int DRUM_FFT_SIZE = 2048;

// ─────────────────────────────────────────────
// CNN model output dimensions
// ─────────────────────────────────────────────

/** Output size of the Onset model (single probability per frame). */
static constexpr int DRUM_ONSET_OUT = 1;

/** Output size of the Classifier / Velocity models (one value per drum class). */
static constexpr int DRUM_CLASS_OUT = NUM_DRUM_CLASSES;

// ─────────────────────────────────────────────
// Post-processing parameters
// ─────────────────────────────────────────────

/**
 * Default onset detection threshold (0.0 – 1.0).
 * A frame is considered a drum hit if its onset probability exceeds this value.
 */
static constexpr float DRUM_ONSET_THRESHOLD = 0.35f;

/**
 * Minimum probability for a drum class to be regarded as active.
 * Used to suppress low-confidence classifications.
 */
static constexpr float DRUM_CLASS_THRESHOLD = 0.25f;

/**
 * Fixed note duration (in frames) assigned to each drum hit event.
 * Drums are effectively instantaneous; this controls the MIDI note-off offset.
 * At 22050 Hz / 256 hop ≈ 86 fps → 4 frames ≈ 47 ms.
 */
static constexpr int DRUM_NOTE_DURATION_FRAMES = 4;

/**
 * MIDI velocity scale factor.
 * Model raw velocity output (0–1) is multiplied by this to produce MIDI velocity (0–127).
 */
static constexpr float DRUM_VELOCITY_SCALE = 127.0f;

/**
 * Minimum allowable MIDI velocity.
 * Ghost notes that fall below this are still retained at this floor value.
 */
static constexpr int DRUM_VELOCITY_MIN = 10;

// ─────────────────────────────────────────────
// MIDI channel for drums
// ─────────────────────────────────────────────

/**
 * General MIDI specifies percussion on channel 10 (0-indexed: 9).
 * This constant is used when writing drum events to a MIDI file.
 */
static constexpr int DRUM_MIDI_CHANNEL = 9; // 0-indexed

#endif // DrumConstants_h
