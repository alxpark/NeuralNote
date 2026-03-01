"""
models.py
==========
DrumCNN.h의 세 가지 모델(Onset / Classifier / Velocity)과 동일한
아키텍처의 PyTorch 구현입니다.

※ Conv2D 파라미터는 DrumCNN.h의 Conv2DT 템플릿 파라미터와 반드시 일치해야 합니다.
"""

import torch
import torch.nn as nn


class DrumOnsetCNN(nn.Module):
    """
    타격 감지 모델 (mOnsetModel에 대응).

    Architecture:
        Conv2D(1→8,  k=3×3, same padding) → ReLU
        Conv2D(8→1,  k=3×3, same padding) → ReLU
        Flatten                            → [batch, 1 * 15 * 128 = 1920]
        Dense(1920→1)                      → Sigmoid → [batch, 1]

    Input:  [batch, 1, time_ctx=15, 128]
    Output: [batch, 1]  (onset probability per frame)
    """
    def __init__(self, time_frames: int = 15):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8,  kernel_size=(3, 3), padding=(1, 1))
        self.conv2 = nn.Conv2d(8, 1,  kernel_size=(3, 3), padding=(1, 1))
        self.relu    = nn.ReLU()
        self.flatten = nn.Flatten()
        self.dense   = nn.Linear(1 * time_frames * 128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))       # [batch, 8, T, 128]
        x = self.relu(self.conv2(x))       # [batch, 1, T, 128]  (Notice we changed inner act to ReLU)
        x = self.flatten(x)                # [batch, 1*T*128]
        x = self.dense(x)                  # [batch, 1]
        return self.sigmoid(x)             # [batch, 1]


class DrumClassifierCNN(nn.Module):
    """
    드럼 클래스 분류 또는 velocity 회귀 모델.
    (mClassModel / mVelocityModel 둘 다 이 아키텍처를 사용합니다.)

    Architecture:
        Conv2D(1→16, k=3×3, same padding) → ReLU
        Conv2D(16→9, k=3×3, same padding) → ReLU
        Flatten                           → [batch, 9 * 15 * 128 = 17280]
        Dense(17280→9)                    → Sigmoid → [batch, num_classes]

    Input:  [batch, 1, time_ctx=15, 128]
    Output: [batch, num_classes]
    """
    def __init__(self, num_classes: int = 9, time_frames: int = 15):
        super().__init__()
        self.conv1 = nn.Conv2d(1,  16,          kernel_size=(3, 3), padding=(1, 1))
        self.conv2 = nn.Conv2d(16, num_classes,  kernel_size=(3, 3), padding=(1, 1))
        self.relu    = nn.ReLU()
        self.flatten = nn.Flatten()
        self.dense   = nn.Linear(num_classes * time_frames * 128, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))       # [batch, 16, T, 128]
        x = self.relu(self.conv2(x))       # [batch, num_classes, T, 128]
        x = self.flatten(x)                # [batch, num_classes*T*128]
        x = self.dense(x)                  # [batch, num_classes]
        return self.sigmoid(x)             # [batch, num_classes]
