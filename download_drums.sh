#!/bin/bash
cd NeuralNote/Assets || exit 1

BASE_URL="https://raw.githubusercontent.com/gregharvey/drum-samples/master/GSCW%20Drums%20Kit%201%20Samples"

curl -L "$BASE_URL/Kik-V04-YAMAHA-22.wav" -o drum_kick.wav
curl -L "$BASE_URL/Snr-V04-TAMA-14.wav" -o drum_snare.wav
curl -L "$BASE_URL/HHats-CL-V04-SABIAN-AAX.wav" -o drum_closed_hh.wav
curl -L "$BASE_URL/HHats-OP-V04-SABIAN-AAX.wav" -o drum_open_hh.wav
curl -L "$BASE_URL/Tom-Flr-V04-YAMAHA-16.wav" -o drum_low_tom.wav
curl -L "$BASE_URL/Tom-Mid-V04-YAMAHA-12.wav" -o drum_mid_tom.wav
curl -L "$BASE_URL/Tom-Hi-V04-YAMAHA-10.wav" -o drum_high_tom.wav
curl -L "$BASE_URL/18-Crash-V04-SABIAN-18.wav" -o drum_crash.wav
curl -L "$BASE_URL/Ride-V04-SABIAN-20.wav" -o drum_ride.wav

echo "Download complete"

