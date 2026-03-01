#!/usr/bin/env bash
# setup_env.sh
# Training/venv를 생성하고 필요한 패키지를 설치합니다.
#
# 사용법:
#   bash setup_env.sh          # 최초 1회 실행
#   source venv/bin/activate   # 이후 매번 활성화

set -euf -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"

echo "Python 버전: $(python3 --version)"
echo "venv 생성 중: $VENV_DIR"
python3 -m venv "$VENV_DIR"

echo "패키지 설치 중..."
"$VENV_DIR/bin/pip" install --upgrade pip --quiet
"$VENV_DIR/bin/pip" install \
    torch \
    torchaudio \
    onnx \
    onnxruntime \
    onnxscript \
    librosa \
    soundfile \
    pretty_midi \
    numpy \
    scikit-learn \
    --quiet

echo ""
echo "✅ 설치 완료"
echo ""
echo "다음 명령으로 활성화하세요:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "이후 스크립트 실행:"
echo "  python export_drum_features.py"
echo "  python train.py --data_dir data/groove --epochs 50"
echo "  python export_rtneural.py"
