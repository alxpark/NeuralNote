//
// Created by Damien Ronssin on 02.06.2024.
//

#ifndef TranscriptionManager_h
#define TranscriptionManager_h

#include <JuceHeader.h>
#include "BasicPitch.h"
#include "DrumPitch.h"
#include "NoteOptions.h"
#include "TimeQuantizeOptions.h"

class NeuralNoteAudioProcessor;
class NeuralNoteMainView;
class NeuralNoteEditor;

/** Selects which AI transcription pipeline to use. */
enum class TranscriptionMode {
    Pitched, ///< Default: BasicPitch CNN pipeline for melodic instruments
    Drum ///< DrumPitch CNN pipeline for percussion
};

class TranscriptionManager
    : public Timer
    , public AudioProcessorValueTreeState::Listener
{
public:
    explicit TranscriptionManager(NeuralNoteAudioProcessor* inProcessor);

    void timerCallback() override;

    void prepareToPlay(double inSampleRate);

    void processBlock(int inNumSamples);

    /**
     * Switch between pitched-instrument and drum transcription mode.
     * Clears all internal state and posteriorgrams before switching.
     */
    void setTranscriptionMode(TranscriptionMode inMode);

    TranscriptionMode getTranscriptionMode() const { return mTranscriptionMode; }

    void setLaunchNewTranscription();

    void launchTranscribeJob();

    void parameterChanged(const juce::String& parameterID, float newValue) override;

    bool isJobRunningOrQueued() const;

    const std::vector<Notes::Event>& getNoteEventVector() const;

    TimeQuantizeOptions& getTimeQuantizeOptions();

    void clear();

private:
    void _runModel();

    void _updateTranscription();

    void _updatePostProcessing();

    void _repaintPianoRoll();

    NeuralNoteAudioProcessor* mProcessor;

    TranscriptionMode mTranscriptionMode = TranscriptionMode::Pitched;

    BasicPitch mBasicPitch;
    DrumPitch mDrumPitch;
    NoteOptions mNoteOptions;
    TimeQuantizeOptions mTimeQuantizeOptions;

    std::vector<Notes::Event> mPostProcessedNotes;

    std::atomic<bool> mShouldRunNewTranscription = false;
    std::atomic<bool> mShouldUpdateTranscription = false;
    std::atomic<bool> mShouldUpdatePostProcessing = false;
    std::atomic<bool> mShouldRepaintPianoRoll = false;

    ThreadPool mThreadPool;
    std::function<void()> mJobLambda;
};

#endif //TranscriptionManager_h
