"""
models.py
==========
DrumCNN.h의 세 가지 모델(Onset / Classifier / Velocity)과 동일한
아키텍처의 PyTorch 구현입니다.

※ Conv2D 파라미터는 DrumCNN.h의 Conv2DT 템플릿 파라미터와 반드시 일치해야 합니다.

핵심 설계 원칙:
  - RTNeural은 프레임 1개씩 stateful하게 처리합니다.
  - Dense 레이어 입력은 1개 프레임의 Conv2D 출력만 사용해야 합니다.
    (onset: 1×128=128, classifier: 9×128=1152)
  - 학습 시에는 context_frames(=7) 윈도우를 사용하지만,
    Dense에는 중앙 프레임(index=ctx=7)의 출력만 전달합니다.
  - sigmoid는 forward에서 제거, BCEWithLogitsLoss로 학습합니다.
    export_rtneural.py가 Dense에 "sigmoid" activation을 JSON으로 기록합니다.
"""

import torch
import torch.nn as nn


class DrumOnsetCNN(nn.Module):
    """
    타격 감지 모델 (mOnsetModel에 대응).

    Architecture:
        Conv2D(1→8,  k=3×3, same padding) → ReLU
        Conv2D(8→1,  k=3×3, same padding) → ReLU
        Extract center time step           → [batch, 1 * 128]
        Dense(128→1)                       → (sigmoid은 loss 함수 내부 또는 RTNeural이 처리)

    Input:  [batch, 1, time_ctx=15, 128]
    Output: [batch, 1]  (onset logit per frame)

    RTNeural DenseT 입력 크기: 1 * DRUM_NUM_MEL_BINS = 128  ✓
    """
    def __init__(self, time_frames: int = 15):
        super().__init__()
        self.ctx     = time_frames // 2   # 중앙 인덱스 (=7 when time_frames=15)
        self.conv1   = nn.Conv2d(1, 8, kernel_size=(3, 3), padding=(1, 1))
        self.conv2   = nn.Conv2d(8, 1, kernel_size=(3, 3), padding=(1, 1))
        self.relu    = nn.ReLU()
        # Dense 입력: 중앙 프레임의 채널×freq = 1×128 = 128
        self.dense   = nn.Linear(1 * 128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 1, T, 128]
        x = self.relu(self.conv1(x))       # [batch, 8, T, 128]
        x = self.relu(self.conv2(x))       # [batch, 1, T, 128]
        x = x[:, :, self.ctx, :]           # [batch, 1, 128]  — 중앙 프레임만
        x = x.flatten(1)                   # [batch, 128]
        return self.dense(x)               # [batch, 1]  — logit (no sigmoid)


class DrumClassifierCNN(nn.Module):
    """
    드럼 클래스 분류 또는 velocity 회귀 모델.
    (mClassModel / mVelocityModel 둘 다 이 아키텍처를 사용합니다.)

    Architecture:
        Conv2D(1→16, k=3×3, same padding) → ReLU
        Conv2D(16→9, k=3×3, same padding) → ReLU
        Extract center time step          → [batch, 9 * 128]
        Dense(1152→9)                     → (sigmoid은 loss 함수 내부 또는 RTNeural이 처리)

    Input:  [batch, 1, time_ctx=15, 128]
    Output: [batch, num_classes]

    RTNeural DenseT 입력 크기: NUM_DRUM_CLASSES * DRUM_NUM_MEL_BINS = 9×128 = 1152  ✓
    """
    def __init__(self, num_classes: int = 9, time_frames: int = 15):
        super().__init__()
        self.ctx     = time_frames // 2
        self.conv1   = nn.Conv2d(1,  16,         kernel_size=(3, 3), padding=(1, 1))
        self.conv2   = nn.Conv2d(16, num_classes, kernel_size=(3, 3), padding=(1, 1))
        self.relu    = nn.ReLU()
        # Dense 입력: 중앙 프레임의 채널×freq = num_classes×128
        self.dense   = nn.Linear(num_classes * 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 1, T, 128]
        x = self.relu(self.conv1(x))       # [batch, 16, T, 128]
        x = self.relu(self.conv2(x))       # [batch, num_classes, T, 128]
        x = x[:, :, self.ctx, :]           # [batch, num_classes, 128]  — 중앙 프레임만
        x = x.flatten(1)                   # [batch, num_classes*128]
        return self.dense(x)               # [batch, num_classes]  — logits (no sigmoid)
