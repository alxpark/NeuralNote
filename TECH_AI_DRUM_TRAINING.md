# 드럼 AI 모델 학습 및 내보내기 가이드

이 문서는 NeuralNote의 드럼 전용 AI 파이프라인(`DrumFeatures` + `DrumCNN`)에서 사용할 실제 모델 가중치를 **Python으로 학습하고, C++ 런타임에 맞는 형식으로 내보내는** 전체 과정을 설명합니다.

---

## 📐 아키텍처 요약

```
[Raw Audio @ 22050 Hz]
        │
        ▼  drum_features_model.ort  (ONNX Runtime)
[Mel-spectrogram: num_frames × 128 bins]
        │
        ├──▶ mOnsetModel    (drum_onset_model.json)    → onset prob [1]
        ├──▶ mClassModel    (drum_classifier_model.json) → class probs [9]
        └──▶ mVelocityModel (drum_velocity_model.json)  → velocity [9]
```

### C++ 상수 (`DrumConstants.h`)와 Python 파라미터 대응표

| C++ 상수            | 값    | Python 동등값       |
| ------------------- | ----- | ------------------- |
| `DRUM_SAMPLE_RATE`  | 22050 | `sample_rate=22050` |
| `DRUM_FFT_SIZE`     | 2048  | `n_fft=2048`        |
| `DRUM_FFT_HOP`      | 512   | `hop_length=512`    |
| `DRUM_NUM_MEL_BINS` | 128   | `n_mels=128`        |
| `NUM_DRUM_CLASSES`  | 9     | `num_classes=9`     |

---

## 🛠️ Step 0: Python 환경 설정

```bash
# 가상환경 생성
python3 -m venv drum_env
source drum_env/bin/activate

# 필수 패키지 설치
pip install torch torchaudio librosa soundfile numpy onnx onnxruntime
```

> [!NOTE]
> PyTorch 버전은 2.0 이상 권장. Apple Silicon (M1/M2)에서는 `pip install torch --pre --extra-index-url https://download.pytorch.org/whl/nightly/cpu` 사용.

---

## 📦 Step 1: Mel-spectrogram Feature 모델 내보내기

> **학습 불필요** — Mel-spectrogram 변환은 고정 신호 처리이므로 파라미터를 저장하지 않습니다.  
> PyTorch로 모듈을 정의하고 ONNX로 바로 내보냅니다.

### 1-1. 모델 정의 및 내보내기

```python
# export_drum_features.py
import torch
import torchaudio.transforms as T

class DrumMelFeatures(torch.nn.Module):
    """
    오디오 파형 → 128-bin log-Mel 스펙트로그램 변환기.
    DrumConstants.h의 파라미터와 반드시 일치해야 합니다.

    입력 형식:  [1, num_samples, 1]  (DrumFeatures.cpp의 ONNX 입력 텐서)
    출력 형식:  [1, num_frames, 128]
    """
    def __init__(self):
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=22050,    # DRUM_SAMPLE_RATE
            n_fft=2048,           # DRUM_FFT_SIZE
            hop_length=512,       # DRUM_FFT_HOP
            n_mels=128,           # DRUM_NUM_MEL_BINS
            f_min=20.0,
            f_max=8000.0,
            power=2.0,            # 에너지 스펙트로그램
        )
        self.to_db = T.AmplitudeToDB(stype='power', top_db=80)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.squeeze(-1)                # [1, num_samples, 1] → [1, num_samples]
        mel = self.mel(x)                # [1, 128, num_frames]
        mel = self.to_db(mel)            # log scale
        mel = (mel + 80.0) / 80.0       # [−80, 0] → [0, 1] 정규화
        mel = mel.permute(0, 2, 1)      # [1, num_frames, 128]  ← C++ 기대 형식
        return mel


def export_features_model():
    model = DrumMelFeatures()
    model.eval()

    # ONNX 내보내기 (가변 길이 오디오 지원)
    dummy_input = torch.randn(1, 22050 * 5, 1)   # 5초 더미 오디오
    torch.onnx.export(
        model,
        dummy_input,
        "drum_features_model.onnx",
        input_names=["audio"],
        output_names=["mel_spectrogram"],
        dynamic_axes={
            "audio":           {1: "num_samples"},
            "mel_spectrogram": {1: "num_frames"},
        },
        opset_version=12,
        do_constant_folding=True,
    )
    print("✅ drum_features_model.onnx 생성 완료")

    # ORT 최적화 형식으로 변환
    from onnxruntime.tools.convert_onnx_models_to_ort import convert_onnx_models_to_ort
    convert_onnx_models_to_ort(
        "drum_features_model.onnx",
        optimization_style="Fixed",
    )
    print("✅ drum_features_model.ort 생성 완료")


if __name__ == "__main__":
    export_features_model()
```

```bash
python export_drum_features.py
# → drum_features_model.ort 생성됨

# NeuralNote 프로젝트에 복사
cp drum_features_model.ort /path/to/NeuralNote/Lib/ModelData/
```

---

## 🎓 Step 2: DrumCNN 학습

### 2-1. 학습 데이터셋

권장 데이터셋 (무료 공개):

| 데이터셋                                 | 규모     | 다운로드                                                                    |
| ---------------------------------------- | -------- | --------------------------------------------------------------------------- |
| **Groove MIDI Dataset** (Google Magenta) | 13.6시간 | [magenta.tensorflow.org](https://magenta.tensorflow.org/datasets/groove)    |
| **ENST-Drums**                           | 3.5시간  | [telecom-paris.fr](https://perso.telecom-paristech.fr/grichard/ENST-drums/) |
| **MDB-Drums**                            | 23곡     | [GitHub](https://github.com/MDSounds/mdb-drums)                             |

> [!TIP]
> Groove MIDI Dataset이 가장 접근하기 쉽습니다. MIDI 레이블 + WAV 오디오가 시간 정렬되어 제공됩니다.

### 2-2. 데이터 전처리

```python
# dataset.py
import torch
from torch.utils.data import Dataset
import librosa
import numpy as np
import pretty_midi

# 9개 드럼 클래스 MIDI 노트 매핑 (DrumConstants.h의 DRUM_MIDI_MAP과 동일)
DRUM_MIDI_MAP = {36: 0, 38: 1, 42: 2, 46: 3, 41: 4, 43: 5, 45: 6, 49: 7, 51: 8}
# 0=Kick, 1=Snare, 2=Closed HH, 3=Open HH, 4=Low Tom, 5=Mid Tom,
# 6=High Tom, 7=Crash, 8=Ride

SAMPLE_RATE = 22050
HOP_LENGTH  = 512
N_FFT       = 2048
N_MELS      = 128


def audio_to_mel(audio_path: str) -> np.ndarray:
    """오디오 파일 → Mel 스펙트로그램 [num_frames, 128]"""
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=20.0, fmax=8000.0, power=2.0
    )
    mel_db = librosa.power_to_db(mel, top_db=80)
    mel_norm = (mel_db + 80) / 80                   # [0, 1] 정규화
    return mel_norm.T                                # [num_frames, 128]


def midi_to_labels(midi_path: str, num_frames: int) -> tuple:
    """
    MIDI → onset / class / velocity 레이블 생성

    Returns:
        onset_labels:    [num_frames, 1]      - 타격 발생 여부 (0/1)
        class_labels:    [num_frames, 9]      - 드럼 클래스 one-hot
        velocity_labels: [num_frames, 9]      - velocity (0~1)
    """
    pm    = pretty_midi.PrettyMIDI(midi_path)
    onset = np.zeros((num_frames, 1),  dtype=np.float32)
    cls   = np.zeros((num_frames, 9),  dtype=np.float32)
    vel   = np.zeros((num_frames, 9),  dtype=np.float32)

    drum_inst = [i for i in pm.instruments if i.is_drum]
    for inst in drum_inst:
        for note in inst.notes:
            frame = int(note.start * SAMPLE_RATE / HOP_LENGTH)
            if frame >= num_frames:
                continue
            onset[frame, 0] = 1.0
            class_idx = DRUM_MIDI_MAP.get(note.pitch)
            if class_idx is not None:
                cls[frame, class_idx] = 1.0
                vel[frame, class_idx] = note.velocity / 127.0
    return onset, cls, vel


class DrumDataset(Dataset):
    def __init__(self, pairs: list, context_frames: int = 7):
        """
        pairs: [(audio_path, midi_path), ...]
        context_frames: 각 프레임 예측에 사용할 전후 컨텍스트 수
        """
        self.pairs = pairs
        self.ctx   = context_frames
        self.samples = []
        self._build_samples()

    def _build_samples(self):
        for audio_path, midi_path in self.pairs:
            mel = audio_to_mel(audio_path)          # [T, 128]
            onset, cls, vel = midi_to_labels(midi_path, len(mel))
            # 패딩
            pad = np.zeros((self.ctx, 128), dtype=np.float32)
            mel_padded = np.concatenate([pad, mel, pad], axis=0)
            for t in range(len(mel)):
                frame = mel_padded[t:t + 2 * self.ctx + 1]   # [2*ctx+1, 128]
                self.samples.append((
                    frame[np.newaxis],           # [1, 2*ctx+1, 128] → CNN 입력
                    onset[t], cls[t], vel[t]
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame, o, c, v = self.samples[idx]
        return (torch.from_numpy(frame),
                torch.from_numpy(o),
                torch.from_numpy(c),
                torch.from_numpy(v))
```

### 2-3. 모델 정의

```python
# models.py
import torch
import torch.nn as nn


class DrumOnsetCNN(nn.Module):
    """
    DrumCNN.h의 mOnsetModel과 동일한 아키텍처.
    Conv2D(1→8) + ReLU + Conv2D(8→1) + Sigmoid + GlobalAvgPool → [1]
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(3, 3), padding=(1, 1)),   # same padding
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=(3, 3), padding=(1, 1)),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: [batch, 1, time_ctx, 128]
        out = self.net(x)           # [batch, 1, time_ctx, 128]
        return out.mean(dim=(2, 3)) # Global avg pool → [batch, 1]


class DrumClassifierCNN(nn.Module):
    """
    DrumCNN.h의 mClassModel / mVelocityModel과 동일한 아키텍처.
    Conv2D(1→16) + ReLU + Conv2D(16→9) + Sigmoid + GlobalAvgPool → [9]
    """
    def __init__(self, num_classes: int = 9):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(16, num_classes, kernel_size=(3, 3), padding=(1, 1)),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = self.net(x)           # [batch, num_classes, time_ctx, 128]
        return out.mean(dim=(2, 3)) # [batch, num_classes]
```

### 2-4. 학습 루프

```python
# train.py
import torch
from torch.utils.data import DataLoader, random_split
from models import DrumOnsetCNN, DrumClassifierCNN
from dataset import DrumDataset
import glob

# ── 데이터 준비 ────────────────────────────────────────────────────────────
audio_files = sorted(glob.glob("data/groove/**/*.wav", recursive=True))
midi_files  = [f.replace(".wav", ".midi") for f in audio_files]
pairs = list(zip(audio_files, midi_files))

dataset = DrumDataset(pairs, context_frames=7)
train_size = int(0.8 * len(dataset))
val_size   = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_dl = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=4)
val_dl   = DataLoader(val_ds,   batch_size=256, shuffle=False, num_workers=4)

# ── 모델 / 옵티마이저 ──────────────────────────────────────────────────────
onset_model = DrumOnsetCNN()
class_model = DrumClassifierCNN()
vel_model   = DrumClassifierCNN()

onset_opt = torch.optim.Adam(onset_model.parameters(), lr=1e-3)
class_opt = torch.optim.Adam(class_model.parameters(), lr=1e-3)
vel_opt   = torch.optim.Adam(vel_model.parameters(),   lr=1e-3)

bce = torch.nn.BCELoss()
mse = torch.nn.MSELoss()

# ── 학습 함수 ─────────────────────────────────────────────────────────────
def train_epoch(dl):
    onset_model.train(); class_model.train(); vel_model.train()
    total = {"onset": 0, "class": 0, "vel": 0}
    for frames, o_lbl, c_lbl, v_lbl in dl:
        # 1. Onset
        onset_opt.zero_grad()
        loss_o = bce(onset_model(frames), o_lbl)
        loss_o.backward(); onset_opt.step()

        # 2. Classifier
        class_opt.zero_grad()
        loss_c = bce(class_model(frames), c_lbl)
        loss_c.backward(); class_opt.step()

        # 3. Velocity (타격 프레임만 학습)
        vel_opt.zero_grad()
        hit_mask = o_lbl.squeeze(1) > 0.5          # 타격 있는 프레임
        if hit_mask.any():
            loss_v = mse(vel_model(frames[hit_mask]),
                         v_lbl[hit_mask])
            loss_v.backward(); vel_opt.step()
        else:
            loss_v = torch.tensor(0.0)

        total["onset"] += loss_o.item()
        total["class"] += loss_c.item()
        total["vel"]   += loss_v.item()
    n = len(dl)
    return {k: v / n for k, v in total.items()}


# ── 학습 실행 ──────────────────────────────────────────────────────────────
NUM_EPOCHS = 50
for epoch in range(NUM_EPOCHS):
    losses = train_epoch(train_dl)
    print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
          f"onset={losses['onset']:.4f}  "
          f"class={losses['class']:.4f}  "
          f"vel={losses['vel']:.4f}")

    # 최적 모델 저장
    if (epoch + 1) % 10 == 0:
        torch.save(onset_model.state_dict(), f"onset_epoch{epoch+1}.pt")
        torch.save(class_model.state_dict(), f"class_epoch{epoch+1}.pt")
        torch.save(vel_model.state_dict(),   f"vel_epoch{epoch+1}.pt")

print("✅ 학습 완료")
```

---

## 📤 Step 3: RTNeural JSON 형식으로 내보내기

RTNeural의 `parseJson()`은 아래 형식의 JSON을 사용합니다.

### 3-1. 내보내기 스크립트

```python
# export_rtneural.py
import torch
import json
import numpy as np
from models import DrumOnsetCNN, DrumClassifierCNN


def conv2d_layer_to_dict(conv: torch.nn.Conv2d, activation: str) -> dict:
    """
    PyTorch Conv2d → RTNeural JSON 레이어 딕셔너리 변환.

    RTNeural 가중치 배열 형식:
        [kernel_time][out_ch][in_ch][kernel_freq]
    PyTorch 가중치 형식:
        [out_ch, in_ch, kernel_h, kernel_w]
    """
    w = conv.weight.detach().cpu().numpy()          # [out, in, kH, kW]
    w = np.transpose(w, (2, 0, 1, 3)).tolist()     # [kH, out, in, kW]
    b = conv.bias.detach().cpu().numpy().tolist()

    return {
        "type":       "conv2d",
        "activation": activation,
        "shape": {
            "in_channels":       conv.in_channels,
            "out_channels":      conv.out_channels,
            "kernel_size_time":  conv.kernel_size[0],
            "kernel_size_freq":  conv.kernel_size[1],
            "dilation_rate":     conv.dilation[0],
            "stride":            conv.stride[0],
        },
        "weights": w,
        "bias":    b,
    }


def export_onset_model(checkpoint_path: str, out_path: str = "drum_onset_model.json"):
    model = DrumOnsetCNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    doc = {"layers": [
        conv2d_layer_to_dict(model.net[0], "relu"),     # Conv2D(1→8)
        conv2d_layer_to_dict(model.net[2], "sigmoid"),  # Conv2D(8→1)
    ]}
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"✅ {out_path} 생성 완료")


def export_class_model(checkpoint_path: str, out_path: str):
    model = DrumClassifierCNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    doc = {"layers": [
        conv2d_layer_to_dict(model.net[0], "relu"),     # Conv2D(1→16)
        conv2d_layer_to_dict(model.net[2], "sigmoid"),  # Conv2D(16→9)
    ]}
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"✅ {out_path} 생성 완료")


if __name__ == "__main__":
    export_onset_model("onset_epoch50.pt",   "drum_onset_model.json")
    export_class_model("class_epoch50.pt",   "drum_classifier_model.json")
    export_class_model("vel_epoch50.pt",     "drum_velocity_model.json")
```

### 3-2. 출력 파일을 프로젝트에 복사

```bash
python export_rtneural.py

# NeuralNote 프로젝트 ModelData 디렉토리에 복사
cp drum_onset_model.json      /path/to/NeuralNote/Lib/ModelData/
cp drum_classifier_model.json /path/to/NeuralNote/Lib/ModelData/
cp drum_velocity_model.json   /path/to/NeuralNote/Lib/ModelData/
cp drum_features_model.ort    /path/to/NeuralNote/Lib/ModelData/
```

---

## 🔨 Step 4: 재빌드 및 검증

파일을 복사한 후 `build.sh`를 실행하면 CMake가 `GLOB` 패턴으로 JSON/ORT 파일을 자동으로 `BinaryData`에 컴파일합니다.

```bash
cd /path/to/NeuralNote
bash build.sh
```

빌드 시 `TECH_AI_DRUM_CNN.md`의 두 가지 BinaryData 심볼이 자동 해결됩니다:

| BinaryData 심볼                          | 파일                         |
| ---------------------------------------- | ---------------------------- |
| `BinaryData::drum_onset_model_json`      | `drum_onset_model.json`      |
| `BinaryData::drum_classifier_model_json` | `drum_classifier_model.json` |
| `BinaryData::drum_velocity_model_json`   | `drum_velocity_model.json`   |
| `BinaryData::drum_features_model_ort`    | `drum_features_model.ort`    |

> [!IMPORTANT]
> `DrumFeatures.cpp`에서 `features_model_ort` → `drum_features_model_ort`로 한 줄 되돌려 주세요:
>
> ```cpp
> // DrumFeatures.cpp line 20 (실제 모델 적용 시)
> mSession = Ort::Session(
>     mEnv, BinaryData::drum_features_model_ort,
>     BinaryData::drum_features_model_ortSize, mSessionOptions);
> ```

---

## 📊 Step 5: 모델 성능 평가

```python
# evaluate.py — F1 score 기반 onset 감지 평가
import numpy as np
from sklearn.metrics import f1_score, classification_report

def evaluate(model, val_dl, onset_threshold=0.35, class_threshold=0.30):
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for frames, o_lbl, c_lbl, v_lbl in val_dl:
            pred = onset_model(frames) > onset_threshold
            all_pred.extend(pred.numpy().flatten())
            all_true.extend(o_lbl.numpy().flatten())

    f1 = f1_score(all_true, all_pred, average="binary")
    print(f"Onset F1 Score: {f1:.4f}")
    return f1

# 목표 성능 기준:
# - Onset F1 > 0.80  (좋음)
# - Onset F1 > 0.90  (매우 좋음)
# - Class Accuracy > 0.85 (드럼 종류 분류)
```

---

## 🔁 전체 파이프라인 요약

```
1. 데이터 준비
   Groove/ENST/MDB → (audio.wav, drum.midi) 쌍
        │
        ▼
2. 전처리 (dataset.py)
   audio → Mel 스펙트로그램 [T, 128]
   midi  → onset/class/velocity 레이블 [T, 1/9/9]
        │
        ▼
3. 학습 (train.py)
   DrumOnsetCNN    → BCELoss (onset binary detection)
   DrumClassifierCNN → BCELoss (multi-label drum class)
   DrumClassifierCNN → MSELoss (velocity regression)
        │
        ▼
4. 내보내기 (export_rtneural.py + export_drum_features.py)
   → drum_onset_model.json
   → drum_classifier_model.json
   → drum_velocity_model.json
   → drum_features_model.ort
        │
        ▼
5. Lib/ModelData/ 에 복사 후 bash build.sh
   → BinaryData에 자동 포함
   → DrumCNN.cpp의 parseJson()으로 로드
```

---

## 📁 관련 파일

| 파일                                    | 역할                                    |
| --------------------------------------- | --------------------------------------- |
| `Lib/Model/DrumConstants.h`             | 파라미터 상수 정의 (Python과 맞춰야 함) |
| `Lib/Model/DrumFeatures.h/cpp`          | ONNX 기반 Mel 특징 추출                 |
| `Lib/Model/DrumCNN.h/cpp`               | RTNeural 기반 CNN 추론                  |
| `Lib/ModelData/drum_*.json`             | CNN 가중치 (현재 플레이스홀더)          |
| `Lib/ModelData/drum_features_model.ort` | Mel 모델 (현재 CQT 플레이스홀더)        |
| `TECH_AI_DRUM_CNN.md`                   | DrumCNN 아키텍처 문서                   |
