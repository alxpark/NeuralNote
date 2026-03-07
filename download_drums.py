import urllib.request
import os

BASE_URL = "https://raw.githubusercontent.com/gregharvey/drum-samples/master/GSCW%20Drums%20Kit%201%20Samples"

mapping = {
    "drum_kick.wav": "Kick-V04-Yamaha-16x16.wav",
    "drum_snare.wav": "SNARE-V04-CustomWorks-6x13.wav",
    "drum_closed_hh.wav": "HHats-CL-V04-SABIAN-AAX.wav",
    "drum_open_hh.wav": "HHats-OP-V02-SABIAN-AAX.wav",
    "drum_low_tom.wav": "TOM16-V02-StarClassic-16x16.wav",
    "drum_mid_tom.wav": "TOM13-V02-StarClassic-13x13.wav",
    "drum_high_tom.wav": "TOM10-V02-StarClassic-10x10.wav",
    "drum_crash.wav": "18-Crash-V04-SABIAN-18.wav",
    "drum_ride.wav": "Ride-V04-ROBMOR-SABIAN-22.wav"
}

out_dir = "/Users/alexp/Workspace/NeuralNote/NeuralNote/Assets"
for out_name, in_name in mapping.items():
    url = f"{BASE_URL}/{in_name}"
    out_path = os.path.join(out_dir, out_name)
    print(f"Downloading {in_name}...")
    try:
        urllib.request.urlretrieve(url, out_path)
    except Exception as e:
        print(f"Failed to download {in_name}: {e}")

print("Done")
