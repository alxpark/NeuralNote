#include <JuceHeader.h>
#include "Lib/Model/DrumPitch.h"
#include <iostream>
#include <vector>

int main() {
    DrumPitch dp;
    std::vector<float> fakeAudio(22050 * 2, 0.5f);
    dp.transcribeToMIDI(fakeAudio.data(), fakeAudio.size());
    return 0;
}
