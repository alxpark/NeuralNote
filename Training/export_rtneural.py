"""
export_rtneural.py
==================
학습된 PyTorch 체크포인트를 RTNeural parseJson() 호환 JSON으로 변환합니다.

사용법:
    python export_rtneural.py --checkpoint_dir checkpoints
    cp drum_*_model.json ../Lib/ModelData/

내보낸 파일:
    drum_onset_model.json      → BinaryData::drum_onset_model_json
    drum_classifier_model.json → BinaryData::drum_classifier_model_json
    drum_velocity_model.json   → BinaryData::drum_velocity_model_json
"""

import argparse
import json
import os
import numpy as np
import torch
from models import DrumOnsetCNN, DrumClassifierCNN


def conv2d_to_rtneural(conv: torch.nn.Conv2d, activation: str) -> dict:
    """
    PyTorch Conv2d 레이어 → RTNeural JSON 레이어 딕셔너리.

    RTNeural 가중치 차원 순서: [kernel_time][out_ch][in_ch][kernel_freq]
    PyTorch 가중치 차원 순서: [out_ch, in_ch, kernel_time, kernel_freq]
    """
    with torch.no_grad():
        w = conv.weight.cpu().numpy()           # [out, in, kH, kW]
        w = np.transpose(w, (2, 0, 1, 3))      # [kH, out, in, kW]  ← RTNeural 순서
        b = conv.bias.cpu().numpy()

    return {
        "type": "conv2d",
        "activation": activation,
        "shape": {
            "in_channels":       int(conv.in_channels),
            "out_channels":      int(conv.out_channels),
            "kernel_size_time":  int(conv.kernel_size[0]),
            "kernel_size_freq":  int(conv.kernel_size[1]),
            "dilation_rate":     int(conv.dilation[0]),
            "stride":            int(conv.stride[0]),
        },
        "weights": w.tolist(),
        "bias":    b.tolist(),
    }


def dense_to_rtneural(linear: torch.nn.Linear, activation: str) -> dict:
    """
    PyTorch Linear 레이어 → RTNeural JSON 레이어 딕셔너리.
    
    RTNeural Dense 차원 순서: [in_size, out_size]
    PyTorch Linear 차원 순서: [out_size, in_size]
    """
    with torch.no_grad():
        w = linear.weight.cpu().numpy()  # [out_size, in_size]
        w = np.transpose(w, (1, 0))      # [in_size, out_size]
        b = linear.bias.cpu().numpy()

    return {
        "type": "dense",
        "activation": activation,
        "shape": [
            int(linear.in_features),
            int(linear.out_features)
        ],
        "weights": w.tolist(),
        "bias":    b.tolist(),
    }


def export_onset(checkpoint: str, out_file: str):
    model = DrumOnsetCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    # Dense 입력: 1 * 128 = 128  (RTNeural DenseT<float, 128, 1> 와 일치)
    assert model.dense.in_features == 128, \
        f"Dense 입력 크기 불일치: {model.dense.in_features} (expected 128)"
    doc = {"layers": [
        conv2d_to_rtneural(model.conv1, "relu"),
        conv2d_to_rtneural(model.conv2, "relu"),
        dense_to_rtneural(model.dense, "sigmoid"),  # sigmoid는 RTNeural이 적용
    ]}
    with open(out_file, "w") as f:
        json.dump(doc, f)
    sz = os.path.getsize(out_file) / 1024
    print(f"✅ {out_file}  ({sz:.1f} KB)")


def export_class_or_vel(checkpoint: str, out_file: str):
    model = DrumClassifierCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    # Dense 입력: 9 * 128 = 1152  (RTNeural DenseT<float, 1152, 9> 와 일치)
    assert model.dense.in_features == 9 * 128, \
        f"Dense 입력 크기 불일치: {model.dense.in_features} (expected {9*128})"
    doc = {"layers": [
        conv2d_to_rtneural(model.conv1, "relu"),
        conv2d_to_rtneural(model.conv2, "relu"),
        dense_to_rtneural(model.dense, "sigmoid"),  # sigmoid는 RTNeural이 적용
    ]}
    with open(out_file, "w") as f:
        json.dump(doc, f)
    sz = os.path.getsize(out_file) / 1024
    print(f"✅ {out_file}  ({sz:.1f} KB)")


def main():
    p = argparse.ArgumentParser(description="RTNeural JSON 내보내기")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--out_dir",        default=".")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = args.checkpoint_dir

    export_onset(
        f"{ckpt}/onset_best.pt",
        f"{args.out_dir}/drum_onset_model.json",
    )
    export_class_or_vel(
        f"{ckpt}/class_best.pt",
        f"{args.out_dir}/drum_classifier_model.json",
    )
    export_class_or_vel(
        f"{ckpt}/vel_best.pt",
        f"{args.out_dir}/drum_velocity_model.json",
    )

    print()
    print("다음 단계:")
    print(f"  cp {args.out_dir}/drum_*_model.json ../Lib/ModelData/")
    print("  bash ../build.sh")
    print()
    print("⚠️  DrumFeatures.cpp에서 플레이스홀더를 실제 모델로 교체:")
    print("  BinaryData::features_model_ort → BinaryData::drum_features_model_ort")


if __name__ == "__main__":
    main()
