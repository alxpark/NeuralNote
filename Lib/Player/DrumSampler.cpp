//
// Created by Alex Park on (Today).
//

#include "DrumSampler.h"
#include "../Model/DrumConstants.h"

DrumSampler::DrumSampler()
{
    mFormatManager.registerBasicFormats();

    // Use at least 9 voices to ensure all drums can play roughly simultaneously
    for (int i = 0; i < 16; i++) {
        mSynthesiser.addVoice(new juce::SamplerVoice());
    }

    _loadSamples();
}

void DrumSampler::setCurrentPlaybackSampleRate(double inSampleRate)
{
    mSynthesiser.setCurrentPlaybackSampleRate(inSampleRate);
}

void DrumSampler::renderNextBlock(AudioBuffer<float>& inBuffer,
                                  const MidiBuffer& inMidiBuffer,
                                  int inStartSample,
                                  int inNumSamples)
{
    mSynthesiser.renderNextBlock(inBuffer, inMidiBuffer, inStartSample, inNumSamples);
}

void DrumSampler::turnOffAllVoices(bool allowTailOff)
{
    mSynthesiser.clearVoices();
    for (int i = 0; i < 16; i++) {
        mSynthesiser.addVoice(new juce::SamplerVoice());
    }
}

void DrumSampler::_loadSamples()
{
    struct DrumSampleInfo {
        const char* name;
        const char* data;
        int dataSize;
        int midiNote;
    };

    // Needs to match the DRUM_MIDI_MAP defined in DrumConstants.h
    std::vector<DrumSampleInfo> samples = {
        {"Kick", BinaryData::drum_kick_wav, BinaryData::drum_kick_wavSize, DRUM_MIDI_MAP[0]},
        {"Snare", BinaryData::drum_snare_wav, BinaryData::drum_snare_wavSize, DRUM_MIDI_MAP[1]},
        {"ClosedHH", BinaryData::drum_closed_hh_wav, BinaryData::drum_closed_hh_wavSize, DRUM_MIDI_MAP[2]},
        {"OpenHH", BinaryData::drum_open_hh_wav, BinaryData::drum_open_hh_wavSize, DRUM_MIDI_MAP[3]},
        {"LowTom", BinaryData::drum_low_tom_wav, BinaryData::drum_low_tom_wavSize, DRUM_MIDI_MAP[4]},
        {"MidTom", BinaryData::drum_mid_tom_wav, BinaryData::drum_mid_tom_wavSize, DRUM_MIDI_MAP[5]},
        {"HighTom", BinaryData::drum_high_tom_wav, BinaryData::drum_high_tom_wavSize, DRUM_MIDI_MAP[6]},
        {"Crash", BinaryData::drum_crash_wav, BinaryData::drum_crash_wavSize, DRUM_MIDI_MAP[7]},
        {"Ride", BinaryData::drum_ride_wav, BinaryData::drum_ride_wavSize, DRUM_MIDI_MAP[8]}};

    for (const auto& sample: samples) {
        auto memStream = new juce::MemoryInputStream(sample.data, sample.dataSize, false);
        std::unique_ptr<juce::AudioFormatReader> reader(
            mFormatManager.createReaderFor(std::unique_ptr<juce::InputStream>(memStream)));

        if (reader != nullptr) {
            juce::BigInteger midiNotes;
            midiNotes.setBit(sample.midiNote);

            // Register SamplerSound to trigger exactly on this MIDI node. Attack/Release times minimal.
            mSynthesiser.addSound(
                new juce::SamplerSound(sample.name, *reader, midiNotes, sample.midiNote, 0.0f, 0.1f, 0.1f));
        } else {
            jassertfalse; // Data didn't load properly as audio format
        }
    }
}
