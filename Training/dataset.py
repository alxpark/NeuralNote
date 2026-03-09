"""
dataset.py
===========
드럼 학습 데이터셋 - 오디오/MIDI 쌍을 Mel 스펙트로그램 + 레이블로 변환합니다.

사용법:
    pip install librosa soundfile pretty_midi torch numpy
    from dataset import DrumDataset
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import librosa

try:
    import pretty_midi
except ImportError:
    raise ImportError("pip install pretty_midi 를 먼저 실행해 주세요.")

# ── DrumConstants.h와 동일한 파라미터 ──────────────────────────────────────
SAMPLE_RATE  = 22050  # DRUM_SAMPLE_RATE
N_FFT        = 2048   # DRUM_FFT_SIZE
HOP_LENGTH   = 256    # DRUM_FFT_HOP  ← 256으로 수정 (이전: 512, DrumFeatures.cpp와 일치)
N_MELS       = 128    # DRUM_NUM_MEL_BINS

# 9개 드럼 클래스 MIDI 노트 번호 → 인덱스 매핑
# DrumConstants.h의 DRUM_MIDI_MAP과 반드시 일치해야 합니다.
DRUM_MIDI_MAP = {
    36: 0,  # Kick
    38: 1,  # Snare
    42: 2,  # Closed Hi-Hat
    46: 3,  # Open Hi-Hat
    41: 4,  # Low Tom
    43: 5,  # Mid Tom
    45: 6,  # High Tom
    49: 7,  # Crash
    51: 8,  # Ride
}
NUM_CLASSES = len(DRUM_MIDI_MAP)  # 9


def audio_to_mel(audio_path: str) -> np.ndarray:
    """
    오디오 파일 → 정규화된 Mel 스펙트로그램.

    DrumFeatures.cpp와 동일한 정규화 파이프라인:
      1. Power spectrogram
      2. Mel filterbank (fmin=0, fmax=sr/2)
      3. 10*log10(mel)  → dB
      4. floor at -80 dB
      5. (dB + 80) / 80 → [0, 1]

    Returns:
        mel: np.ndarray, shape [num_frames, N_MELS], dtype float32, range [0, 1]
    """
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    # power=2.0 → power spectrogram (matches |FFT|^2 in DrumFeatures.cpp)
    mel  = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=0.0, fmax=SAMPLE_RATE / 2.0, power=2.0,
    )
    # DrumFeatures.cpp: 10*log10, floor -80dB, then (v+80)/80
    mel_db   = 10.0 * np.log10(np.maximum(mel, 1e-10))  # dB (same as librosa power_to_db ref=1)
    mel_db   = np.maximum(mel_db, -80.0)                 # floor at -80 dB
    mel_norm = (mel_db + 80.0) / 80.0                    # [0, 1]
    return mel_norm.T.astype(np.float32)                 # [num_frames, N_MELS]


def midi_to_labels(midi_path: str, num_frames: int):
    """
    MIDI 파일 → onset / class / velocity 레이블 배열.

    Returns:
        onset:    np.ndarray [num_frames, 1],         0 or 1
        classes:  np.ndarray [num_frames, NUM_CLASSES], 0 or 1 (multi-label)
        velocity: np.ndarray [num_frames, NUM_CLASSES], 0~1 (연속값)
    """
    pm      = pretty_midi.PrettyMIDI(midi_path)
    onset   = np.zeros((num_frames, 1),           dtype=np.float32)
    classes = np.zeros((num_frames, NUM_CLASSES), dtype=np.float32)
    velocity = np.zeros((num_frames, NUM_CLASSES), dtype=np.float32)

    for inst in pm.instruments:
        if not inst.is_drum:
            continue
        for note in inst.notes:
            frame = int(round(note.start * SAMPLE_RATE / HOP_LENGTH))
            if frame >= num_frames:
                continue
            onset[frame, 0] = 1.0
            class_idx = DRUM_MIDI_MAP.get(note.pitch)
            if class_idx is not None:
                classes[frame, class_idx]  = 1.0
                velocity[frame, class_idx] = note.velocity / 127.0

    return onset, classes, velocity


class DrumDataset(Dataset):
    """
    오디오/MIDI 쌍으로부터 프레임 단위 학습 샘플을 생성합니다.
    메모리 절약을 위해 곡 단위로 저장하고 __getitem__에서 프레임을 동적으로 잘라냅니다.
    """
    def __init__(self, pairs: list, context_frames: int = 7):
        import bisect
        self.ctx     = context_frames
        self.recordings = []
        self.cumulative_frames = []
        self.total_frames = 0

        print(f"DrumDataset: {len(pairs)}개 파일 처리 중...")
        for audio_path, midi_path in pairs:
            try:
                mel = audio_to_mel(audio_path)                # [T, 128]
                onset, cls, vel = midi_to_labels(midi_path, len(mel))
                pad = np.zeros((self.ctx, N_MELS), dtype=np.float32)
                mel_padded = np.concatenate([pad, mel, pad], axis=0)  # [T+2*ctx, 128]

                self.recordings.append({
                    'mel': mel_padded,
                    'onset': onset,
                    'cls': cls,
                    'vel': vel,
                    'length': len(mel)
                })
                self.cumulative_frames.append(self.total_frames)
                self.total_frames += len(mel)
            except Exception as e:
                print(f"  ⚠️  건너뜀 {audio_path}: {e}")
        print(f"DrumDataset: 총 {self.total_frames:,}개 샘플")

    def __len__(self):
        return self.total_frames

    def __getitem__(self, idx):
        import bisect
        rec_idx = bisect.bisect_right(self.cumulative_frames, idx) - 1
        rec = self.recordings[rec_idx]

        t = idx - self.cumulative_frames[rec_idx]

        mel_padded = rec['mel']
        frame = mel_padded[t : t + 2 * self.ctx + 1]

        return (
            torch.from_numpy(frame[np.newaxis].copy()),  # [1, 2*ctx+1, 128]
            torch.from_numpy(rec['onset'][t].copy()),      # [1]
            torch.from_numpy(rec['cls'][t].copy()),      # [9]
            torch.from_numpy(rec['vel'][t].copy()),      # [9]
        )
