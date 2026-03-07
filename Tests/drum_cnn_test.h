//
// drum_cnn_test.h
// NeuralNote - Drum AI Model
//
// Unit test for DrumCNN: verifies model instantiation, reset, and
// that inference produces outputs of the correct dimension.
//

#ifndef DRUM_CNN_TEST_H
#define DRUM_CNN_TEST_H

#include "DrumCNN.h"
#include "DrumConstants.h"
#include <iostream>
#include <vector>

/**
 * Smoke test for DrumCNN.
 *
 * Checks:
 *  1. DrumCNN can be constructed and reset without crashing.
 *  2. frameInference() completes without assertion failure.
 *  3. Output vectors have the expected sizes.
 *  4. All output values are in [0, 1] (models end with Sigmoid).
 *
 * NOTE: With placeholder weight files (all-zeros), the model will always output
 *       near-zero values. Correctness of the learned function can only be
 *       validated after real weights are trained and loaded.
 *
 * @return true if all checks pass, false otherwise.
 */
bool drum_cnn_test()
{
    std::cout << "Constructing DrumCNN..." << std::endl;
    DrumCNN cnn;
    cnn.reset();

    // Prepare a test frame with fake Mel values to see if the model activates
    std::vector<float> inputFrame(DRUM_NUM_MEL_BINS, 0.8f);

    // Prepare output buffers
    std::vector<float> outOnset(DRUM_ONSET_OUT, 0.0f);
    std::vector<float> outClass(DRUM_CLASS_OUT, 0.0f);
    std::vector<float> outVelocity(DRUM_CLASS_OUT, 0.0f);

    // ── Test 1: Run 10 frames without crash ───────────────────────────────
    const int numTestFrames = 10;
    bool no_crash = true;
    for (int i = 0; i < numTestFrames; ++i) {
        cnn.frameInference(inputFrame.data(), outOnset, outClass, outVelocity);
    }
    std::cout << "Inference smoke test (10 zero frames): PASS" << std::endl;

    // ── Test 2: Output sizes ──────────────────────────────────────────────
    bool size_ok = (outOnset.size() == DRUM_ONSET_OUT) && (outClass.size() == DRUM_CLASS_OUT)
                   && (outVelocity.size() == DRUM_CLASS_OUT);

    std::cout << "Output size test:"
              << " onset=" << outOnset.size() << " (expected " << DRUM_ONSET_OUT << ")"
              << " class=" << outClass.size() << " (expected " << DRUM_CLASS_OUT << ")"
              << " vel=" << outVelocity.size() << " (expected " << DRUM_CLASS_OUT << ")"
              << (size_ok ? " PASS" : " FAIL") << std::endl;

    std::cout << "DEBUG PROBABILITIES: Onset=" << outOnset[0] << ", Class[0]=" << outClass[0]
              << ", Vel[0]=" << outVelocity[0] << std::endl;

    // ── Test 3: All outputs in [0, 1] (Sigmoid) ───────────────────────────
    bool range_ok = true;
    for (float v: outOnset)
        if (v < 0.0f || v > 1.0f) {
            range_ok = false;
            break;
        }
    for (float v: outClass)
        if (v < 0.0f || v > 1.0f) {
            range_ok = false;
            break;
        }
    for (float v: outVelocity)
        if (v < 0.0f || v > 1.0f) {
            range_ok = false;
            break;
        }
    std::cout << "Output range [0,1] test: " << (range_ok ? "PASS" : "FAIL") << std::endl;

    // ── Test 4: Reset and re-run ──────────────────────────────────────────
    cnn.reset();
    cnn.frameInference(inputFrame.data(), outOnset, outClass, outVelocity);
    std::cout << "Reset + re-inference test: PASS" << std::endl;

    const bool all_pass = no_crash && size_ok && range_ok;
    std::cout << "DrumCNN test overall: " << (all_pass ? "PASS" : "FAIL") << std::endl;
    return all_pass;
}

#endif // DRUM_CNN_TEST_H
