"""
export_drum_features.py
========================
DrumFeatures용 Mel-spectrogram ONNX 모델 내보내기.
DrumConstants.h의 파라미터와 반드시 일치해야 합니다.

사용법:
    pip install torch torchaudio onnx onnxruntime
    python export_drum_features.py
    cp drum_features_model.ort ../Lib/ModelData/
"""

import torch
import torchaudio.transforms as T


class DrumMelFeatures(torch.nn.Module):
    """
    오디오 파형 → 128-bin log-Mel 스펙트로그램 변환기.

    입력:  [1, num_samples, 1]  (DrumFeatures.cpp ONNX 입력 형식)
    출력:  [1, num_frames, 128]
    """
    def __init__(self):
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=22050,   # DRUM_SAMPLE_RATE
            n_fft=2048,          # DRUM_FFT_SIZE
            hop_length=512,      # DRUM_FFT_HOP
            n_mels=128,          # DRUM_NUM_MEL_BINS
            f_min=20.0,
            f_max=8000.0,
            power=2.0,
        )
        self.to_db = T.AmplitudeToDB(stype='power', top_db=80)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x   = x.squeeze(-1)              # [1, num_samples]
        mel = self.mel(x)                # [1, 128, num_frames]
        mel = self.to_db(mel)            # log scale: [-80, 0]
        mel = (mel + 80.0) / 80.0       # 정규화: [0, 1]
        mel = mel.permute(0, 2, 1)      # [1, num_frames, 128]
        return mel


def main():
    model = DrumMelFeatures()
    model.eval()

    # 5초 더미 입력으로 ONNX 내보내기 (가변 길이 지원)
    dummy = torch.randn(1, 22050 * 5, 1)
    torch.onnx.export(
        model,
        dummy,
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
    print("👉 다음 단계: cp drum_features_model.ort ../Lib/ModelData/")


if __name__ == "__main__":
    main()
