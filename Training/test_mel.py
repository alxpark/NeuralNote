import librosa
import numpy as np

# Load a random test audio
y = np.random.uniform(-1.0, 1.0, 22050 * 2).astype(np.float32)
mel  = librosa.feature.melspectrogram(
    y=y, sr=22050, n_fft=2048, hop_length=512,
    n_mels=128, fmin=20.0, fmax=8000.0, power=2.0,
)
mel_db   = librosa.power_to_db(mel, ref=np.max, top_db=80) 
mel_norm = (mel_db + 80) / 80

print(f"Max mel: {np.max(mel)}")
print(f"Max mel_db (actual from dataset.py): {np.max(librosa.power_to_db(mel, top_db=80))}")
print(f"Min mel_db (actual from dataset.py): {np.min(librosa.power_to_db(mel, top_db=80))}")
