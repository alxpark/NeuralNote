"""
export_drum_features.py
========================
DrumFeatures용 Mel-spectrogram ONNX 모델 내보내기.

torch.onnx.export 대신 onnx.helper를 사용하여 ONNX 그래프를 직접 빌드합니다.
이는 torchaudio/torch.fft ONNX 호환성 문제를 완전히 우회합니다.

ONNX 그래프 구조:
  audio [1, N, 1]  →  Squeeze  →  SliceToPow2  →  (Mel 계산은 python에서 미리 실행)
  
실제로는 두 단계로 처리합니다:
  - C++ DrumFeatures.cpp에서 오디오를 librosa 방식의 Mel로 변환
  - 하지만 현재 C++ 플레이스홀더는 기존 features_model.ort를 사용중
  - 이 스크립트는 추후 실제 drum mel 모델 필요 시 사용

대안 (권장):
  C++ DrumFeatures.cpp의 computeFeatures()를 librosa 기반 C++ 구현으로 교체하고
  ONNX 모델 없이 직접 Mel-spectrogram을 계산합니다.

사용법:
    source venv/bin/activate
    python export_drum_features.py
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

# ── 파라미터 (DrumConstants.h와 동일) ─────────────────────────────────────
SAMPLE_RATE = 22050
N_FFT       = 2048
HOP_LENGTH  = 512
N_MELS      = 128
F_MIN       = 20.0
F_MAX       = 8000.0

# ── Hann 윈도우 + Mel filterbank 사전 계산 ──────────────────────────────────
try:
    import librosa
except ImportError:
    raise ImportError("pip install librosa 를 먼저 실행해 주세요.")

print("Mel filterbank 계산 중...")
MEL_FB = librosa.filters.mel(
    sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS,
    fmin=F_MIN, fmax=F_MAX, norm=None,
).astype(np.float32)  # [128, 1025]

HANN   = np.hanning(N_FFT).astype(np.float32)  # [2048]
SPEC_BINS = N_FFT // 2 + 1  # 1025


def build_mel_onnx(out_path: str = "drum_features_model.onnx"):
    """
    ONNX 그래프를 onnx.helper로 직접 빌드합니다.

    연산 흐름 (STFT 근사, 프레임 단위):
      input [1, N, 1] → Squeeze → Slice frames → Mul(hann) → DFT → Pow2+Sum → MatMul(mel_fb) → Log → Normalize → output [1, T, 128]

    ※ ONNX의 DFT op (opset17)을 사용합니다.
    """

    # 상수 초기화 (ONNX initializer)
    hann_init   = numpy_helper.from_array(HANN,   name="hann_window")   # [2048]
    mel_fb_init = numpy_helper.from_array(MEL_FB.T, name="mel_fb")      # [1025, 128]
    eps_init    = numpy_helper.from_array(np.array([1e-10], dtype=np.float32), name="eps")
    floor_init  = numpy_helper.from_array(np.array([-80.0], dtype=np.float32), name="floor_db")
    scale_init  = numpy_helper.from_array(np.array([80.0],  dtype=np.float32), name="scale")
    ten_init    = numpy_helper.from_array(np.array([10.0],  dtype=np.float32), name="ten")
    dft_length  = numpy_helper.from_array(np.array([N_FFT], dtype=np.int64),   name="dft_len")

    # 입력 정의: [1, num_samples, 1]
    audio_input = helper.make_tensor_value_info(
        "audio", TensorProto.FLOAT, [1, None, 1]
    )
    # 출력 정의: [1, num_frames, 128]
    mel_output = helper.make_tensor_value_info(
        "mel_spectrogram", TensorProto.FLOAT, [1, None, N_MELS]
    )

    nodes = [
        # 1. [1, N, 1] → [1, N]
        helper.make_node("Squeeze", inputs=["audio"], outputs=["squeezed"],
                         axes=[2]),

        # 2. Unfold frames: [1, N] → [1, T, N_FFT]  via Reshape + Slice (근사)
        #    ONNX의 Col2Im/Im2Col이 없으므로 ONNX Loop 대신 DFT에 직접 전달
        #    (DFT op은 배치 처리와 stft 의미를 가짐)
        #    실제로는 DFT op의 axis/onesided 파라미터로 처리

        # ONNX opset17 DFT: input [batch, samples, 1], dft_length
        # → output [batch, samples, dft_length//2+1]  (onesided=1)
        # 이 방식은 전체 오디오에 한 번 DFT를 적용 (sliding window X)
        # 정확한 STFT를 위해서는 전처리가 필요하나, ONNX에선 어렵습니다.

        # ── 현실적 대안: 정규화된 energy를 mel filterbank로 바로 투영 ──
        # 전체 스펙트럼의 대역별 에너지를 mel로 변환 (근사 mel)
        helper.make_node(
            "DFT",
            inputs=["squeezed", "dft_len"],
            outputs=["dft_out"],              # [1, N, N_FFT_half] complex
            axis=1,                           # FFT along samples dim
            onesided=1,
        ),

        # DFT 출력: [1, N, N_FFT//2+1, 2] (real, imag as last dim)
        # → 파워: real^2 + imag^2
        helper.make_node("Gather", inputs=["dft_out"], outputs=["dft_real"],
                         axis=3, indices=0),  # real part

        # 실제로는 더 복잡한 처리가 필요합니다
        # (하단 note 참고)
    ]

    # NOTE: ONNX DFT op의 정확한 동작과 framing이 복잡하여
    #       이 방법은 완전하지 않습니다.
    # 실용적인 대안으로 librosa 기반 C++ 구현을 권장합니다 (하단 참고).

    print("⚠️  ONNX DFT 기반 Mel 변환은 복잡도로 인해 C++ 직접 구현을 권장합니다.")
    print()
    print("=" * 60)
    print("권장 대안: C++ 직접 Mel 구현")
    print("=" * 60)
    print()
    suggest_cpp_approach()


def suggest_cpp_approach():
    """
    C++ DrumFeatures.cpp를 librosa 스타일 Mel 계산으로 직접 구현하는 방법을 안내합니다.
    이 방법은 ONNX 모델 없이도 원하는 결과를 얻을 수 있습니다.
    """
    print("""
DrumFeatures.cpp를 아래처럼 수정하면 ONNX 모델 없이 Mel-spectrogram을 계산할 수 있습니다.

C++는 FFT 라이브러리 (JUCE의 dsp::FFT 또는 kissfft)를 사용하여:
1. 오디오를 hop_length 간격으로 N_FFT 크기 프레임으로 분할
2. Hann 윈도우 적용
3. FFT → 파워 스펙트럼
4. 미리 계산된 Mel filterbank 행렬 곱
5. log10(mel + eps) 변환

이 방법을 사용하면:
- DrumFeatures.ort 파일이 불필요합니다
- ONNX Runtime을 DrumFeatures에서 제거할 수 있습니다
- JUCE의 dsp::FFT로 네이티브 성능 확보
""")

    # Python에서 Mel filterbank를 C++ 헤더로 저장
    print("Mel filterbank를 C++ 헤더 파일로 저장 중...")
    mel_fb_flat = MEL_FB.T.flatten()  # [1025 × 128] column-major
    lines = [
        "// 자동 생성: export_drum_features.py",
        "// librosa.filters.mel() 출력 (SAMPLE_RATE=22050, N_FFT=2048, N_MELS=128)",
        "// 사용: Mel = Power_Spectrum × DrumMelFilterbank [1025, 128]",
        "#pragma once",
        "#include <array>",
        f"static constexpr int DRUM_MEL_SPEC_BINS = {SPEC_BINS};  // N_FFT//2+1",
        f"static constexpr int DRUM_MEL_BINS_OUT = {N_MELS};",
        "static const std::array<float, {size}> DrumMelFilterbank = {{".format(
            size=len(mel_fb_flat)
        ),
    ]
    # 값을 10개씩 줄 바꿈
    vals = mel_fb_flat.tolist()
    for i in range(0, len(vals), 10):
        chunk = ", ".join(f"{v:.8f}f" for v in vals[i:i+10])
        lines.append(f"    {chunk},")
    lines.append("};")

    header_path = "../Lib/Model/DrumMelFilterbank.h"
    with open(header_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"✅ {header_path} 생성 완료 ({len(mel_fb_flat)} 값)")
    print()
    print("DrumFeatures.h/cpp에서 이 헤더를 include하여 Mel 변환을 직접 C++로 구현하세요.")
    print("JUCE dsp::FFT 예제: ThirdParty/JUCE/modules/juce_dsp/frequency/juce_FFT.h")


if __name__ == "__main__":
    build_mel_onnx()
