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
HOP_LENGTH   = 512    # DRUM_FFT_HOP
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

    Returns:
        mel: np.ndarray, shape [num_frames, N_MELS], dtype float32, range [0, 1]
    """
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    mel  = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=20.0, fmax=8000.0, power=2.0,
    )
    mel_db   = librosa.power_to_db(mel, top_db=80)   # [-80, 0]
    mel_norm = (mel_db + 80) / 80                     # [0, 1]
    return mel_norm.T.astype(np.float32)              # [num_frames, N_MELS]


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
            frame = int(note.start * SAMPLE_RATE / HOP_LENGTH)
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

    Args:
        pairs: [(audio_path, midi_path), ...]
        context_frames: 각 프레임 전후로 포함할 컨텍스트 프레임 수.
                        입력 텐서 시간 축 크기 = 2 * context_frames + 1.
    """
    def __init__(self, pairs: list, context_frames: int = 7):
        self.ctx     = context_frames
        self.samples = []
        print(f"DrumDataset: {len(pairs)}개 파일 처리 중...")
        for audio_path, midi_path in pairs:
            try:
                mel = audio_to_mel(audio_path)                # [T, 128]
                onset, cls, vel = midi_to_labels(midi_path, len(mel))
                pad = np.zeros((self.ctx, N_MELS), dtype=np.float32)
                mel_padded = np.concatenate([pad, mel, pad], axis=0)  # [T+2*ctx, 128]
                for t in range(len(mel)):
                    frame = mel_padded[t : t + 2 * self.ctx + 1]      # [2*ctx+1, 128]
                    self.samples.append((
                        frame[np.newaxis].copy(),  # [1, 2*ctx+1, 128]
                        onset[t].copy(),
                        cls[t].copy(),
                        vel[t].copy(),
                    ))
            except Exception as e:
                print(f"  ⚠️  건너뜀 {audio_path}: {e}")
        print(f"DrumDataset: 총 {len(self.samples):,}개 샘플")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame, o, c, v = self.samples[idx]
        return (
            torch.from_numpy(frame),  # [1, 2*ctx+1, 128]
            torch.from_numpy(o),      # [1]
            torch.from_numpy(c),      # [9]
            torch.from_numpy(v),      # [9]
        )
