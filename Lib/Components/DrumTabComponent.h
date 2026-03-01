//
// DrumTabComponent.h
// NeuralNote
//

#ifndef DrumTabComponent_h
#define DrumTabComponent_h

#include <JuceHeader.h>
#include <BinaryData.h>
#include "DrumConstants.h"

class DrumTabComponent : public juce::Component
{
public:
    DrumTabComponent()
    {
        mIcons[0] = juce::Drawable::createFromImageData(BinaryData::drum_kick_svg, BinaryData::drum_kick_svgSize);
        mIcons[1] = juce::Drawable::createFromImageData(BinaryData::drum_snare_svg, BinaryData::drum_snare_svgSize);
        mIcons[2] =
            juce::Drawable::createFromImageData(BinaryData::drum_closed_hh_svg, BinaryData::drum_closed_hh_svgSize);
        mIcons[3] = juce::Drawable::createFromImageData(BinaryData::drum_open_hh_svg, BinaryData::drum_open_hh_svgSize);
        mIcons[4] = juce::Drawable::createFromImageData(BinaryData::drum_low_tom_svg, BinaryData::drum_low_tom_svgSize);
        mIcons[5] = juce::Drawable::createFromImageData(BinaryData::drum_mid_tom_svg, BinaryData::drum_mid_tom_svgSize);
        mIcons[6] =
            juce::Drawable::createFromImageData(BinaryData::drum_high_tom_svg, BinaryData::drum_high_tom_svgSize);
        mIcons[7] = juce::Drawable::createFromImageData(BinaryData::drum_crash_svg, BinaryData::drum_crash_svgSize);
        mIcons[8] = juce::Drawable::createFromImageData(BinaryData::drum_ride_svg, BinaryData::drum_ride_svgSize);

        for (auto& icon: mIcons) {
            if (icon != nullptr) {
                icon->replaceColour(juce::Colours::white, juce::Colours::black);
            }
        }
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colours::lightgrey);

        float rowHeight = static_cast<float>(getHeight()) / NUM_DRUM_CLASSES;
        g.setFont(juce::Font(std::min(rowHeight * 0.45f, 12.0f)));

        for (int i = 0; i < NUM_DRUM_CLASSES; i++) {
            float y = static_cast<float>(getHeight()) - (i + 1) * rowHeight;

            juce::Rectangle<float> rect(0, y, static_cast<float>(getWidth()), rowHeight);

            g.setColour((i % 2 == 0) ? juce::Colours::white : juce::Colours::lightgrey.brighter());
            g.fillRect(rect);

            g.setColour(juce::Colours::darkgrey);
            g.drawRect(rect, 0.5f);

            g.setColour(juce::Colours::black);
            g.drawText(DRUM_CLASS_NAMES[i], rect.withTrimmedRight(4.0f), juce::Justification::centredRight, true);

            if (mIcons[i] != nullptr) {
                float iconPadding = rowHeight * 0.2f;
                juce::Rectangle<float> iconRect(rect.getX() + iconPadding,
                                                rect.getY() + iconPadding,
                                                rowHeight - 2 * iconPadding,
                                                rowHeight - 2 * iconPadding);
                mIcons[i]->drawWithin(g, iconRect, juce::RectanglePlacement::centred, 1.0f);
            }
        }
    }

private:
    std::array<std::unique_ptr<juce::Drawable>, NUM_DRUM_CLASSES> mIcons;
};

#endif // DrumTabComponent_h
