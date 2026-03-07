//
// Created by Alex Park on (Today).
//

#ifndef DrumSampler_h
#define DrumSampler_h

#include <JuceHeader.h>

class DrumSampler
{
public:
    DrumSampler();

    void setCurrentPlaybackSampleRate(double inSampleRate);

    void renderNextBlock(AudioBuffer<float>& inBuffer,
                         const MidiBuffer& inMidiBuffer,
                         int inStartSample,
                         int inNumSamples);

    void turnOffAllVoices(bool allowTailOff);

private:
    void _loadSamples();

    juce::Synthesiser mSynthesiser;
    juce::AudioFormatManager mFormatManager;
};

#endif // DrumSampler_h
