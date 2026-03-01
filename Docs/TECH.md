# NeuralNote - Technology Stack

> **Version**: 1.1.0 | **Language**: C++17 | **Build System**: CMake 3.16+ | **License**: Apache-2.0

---

## 🏗️ Build System & Toolchain

| 항목         | 기술                                               |
| ------------ | -------------------------------------------------- |
| Build System | **CMake** 3.16+                                    |
| C++ Standard | **C++17**                                          |
| macOS Target | 10.11+ (Universal Binary: x86_64 + arm64)          |
| Windows      | **MSVC** (Visual Studio 2022 권장), Static Runtime |
| Linux        | GCC / Clang                                        |
| Code Style   | **clang-format** (`_clang-format` 설정 포함)       |
| LTO          | Link Time Optimization 지원 (기본 ON)              |

---

## 🎵 오디오 프레임워크

### JUCE

- **역할**: 오디오 플러그인 프레임워크의 핵심
- **모듈**: `juce_audio_utils`, `juce_dsp`
- **소스**: Git submodule (`ThirdParty/JUCE`)
- **플러그인 포맷**: AU (macOS), VST3 (전 플랫폼), Standalone
- **기능 제공**:
  - Audio I/O 및 플러그인 호스팅
  - DSP 처리 파이프라인
  - GUI 컴포넌트 시스템
  - MIDI 처리
  - Binary Data 리소스 관리
  - 유닛 테스트 프레임워크

---

## 🧠 머신러닝 / AI

### Spotify Basic Pitch 모델

- **역할**: Audio-to-MIDI 변환의 핵심 ML 모델
- **원본**: [spotify/basic-pitch](https://github.com/spotify/basic-pitch)
- **구조**: CNN 기반 polyphonic 음악 트랜스크립션

### RTNeural

- **역할**: CNN 추론 엔진 (Basic Pitch의 신경망 부분)
- **소스**: Git submodule (`ThirdParty/RTNeural`)
- **라이선스**: BSD-3-Clause
- **특이사항**: NeuralNote 프로젝트에서 2D Convolution 지원을 RTNeural에 기여
- **모델 파일** (`Lib/ModelData/`):
  - `cnn_contour_model.json` — 윤곽 검출 CNN
  - `cnn_note_model.json` — 노트 검출 CNN
  - `cnn_onset_1_model.json` — 온셋 검출 CNN (1단계)
  - `cnn_onset_2_model.json` — 온셋 검출 CNN (2단계)

### ONNX Runtime

- **역할**: CQT (Constant-Q Transform) + Harmonic Stacking 연산
- **버전**: v1.14.1-neuralnote (커스텀 빌드)
- **빌드**: [ort-builder](https://github.com/olilarkin/ort-builder)로 제작된 정적 라이브러리
- **라이선스**: MIT
- **모델 파일**: `features_model.onnx` / `features_model.ort`

---

## 📦 서드파티 라이브러리

| 라이브러리                                               | 용도                        | 라이선스     |
| -------------------------------------------------------- | --------------------------- | ------------ |
| [JUCE](https://juce.com/)                                | 오디오 플러그인 프레임워크  | JUCE Starter |
| [RTNeural](https://github.com/jatinchowdhury18/RTNeural) | 실시간 신경망 추론          | BSD-3-Clause |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | ML 모델 추론 (Feature 추출) | MIT          |
| [minimp3](https://github.com/lieff/minimp3)              | MP3 디코딩                  | CC0-1.0      |
| [basic-pitch](https://github.com/spotify/basic-pitch)    | ML 모델 원본                | Apache-2.0   |
| ASIO (Windows)                                           | 저지연 오디오 드라이버      | Steinberg    |

---

## 🏛️ 프로젝트 아키텍처

```
NeuralNote/
├── NeuralNote/                # 플러그인 앱 소스
│   ├── PluginSources/         # JUCE 플러그인 진입점
│   │   ├── PluginProcessor    # 오디오 프로세서 (DSP 로직)
│   │   ├── PluginEditor       # GUI 에디터
│   │   └── ProcessorBase      # 프로세서 베이스 클래스
│   ├── Source/                # 핵심 비즈니스 로직
│   │   ├── Components/        # UI 컴포넌트 (아래 상세)
│   │   ├── MidiFile/          # MIDI 파일 쓰기
│   │   ├── TranscriptionManager  # 트랜스크립션 관리
│   │   ├── SourceAudioManager    # 소스 오디오 관리
│   │   ├── Player             # 오디오 재생
│   │   ├── SynthController    # 신스 컨트롤
│   │   └── ParameterHelpers   # 플러그인 파라미터
│   └── Assets/                # 리소스 (폰트, 이미지, SVG)
├── Lib/                       # 재사용 가능한 라이브러리
│   ├── Model/                 # Basic Pitch ML 모델 구현
│   │   ├── BasicPitch         # 메인 트랜스크립션 엔진
│   │   ├── BasicPitchCNN      # RTNeural 기반 CNN
│   │   ├── Features           # ONNX Runtime 기반 Feature 추출
│   │   └── Notes              # 노트 이벤트 생성 알고리즘
│   ├── ModelData/             # 모델 가중치 (JSON, ONNX, ORT)
│   ├── Components/            # 공용 UI 위젯 (Knob, Keyboard 등)
│   ├── DSP/                   # DSP 유틸 (Resampler)
│   ├── MidiPostProcessing/    # MIDI 후처리 (NoteOptions)
│   ├── Player/                # 재생 관련
│   └── Utils/                 # AudioUtils, NoteUtils 등
├── ThirdParty/                # 서드파티 의존성
├── Tests/                     # 유닛 테스트
└── Installers/                # 플랫폼별 인스톨러
```

---

## 🎨 UI 시스템

| 컴포넌트                                                                                              | 설명                      |
| ----------------------------------------------------------------------------------------------------- | ------------------------- |
| `NeuralNoteMainView`                                                                                  | 메인 뷰 컨테이너          |
| `PianoRoll`                                                                                           | MIDI 피아노롤 시각화      |
| `AudioRegion`                                                                                         | 오디오 파형 표시          |
| `CombinedAudioMidiRegion`                                                                             | 오디오+MIDI 통합 뷰       |
| `Playhead`                                                                                            | 재생 위치 표시            |
| `MidiFileDrag`                                                                                        | MIDI 드래그&드롭 내보내기 |
| `NeuralNoteLNF`                                                                                       | 커스텀 Look & Feel        |
| `UpdateCheck`                                                                                         | 업데이트 확인             |
| `Keyboard`                                                                                            | 피아노 키보드 위젯        |
| `Knob`                                                                                                | 커스텀 노브 컨트롤        |
| Views: `TranscriptionOptionsView`, `NoteOptionsView`, `TimeQuantizeOptionsView`, `VisualizationPanel` | 설정 패널들               |

- **폰트**: Montserrat (Regular, SemiBold, Bold)
- **아이콘**: SVG 포맷 (play, pause, record, mute 등)
- **배경**: background.png 커스텀 배경 이미지

---

## 🔊 오디오 처리 파이프라인

```mermaid
graph LR
    A[Audio Input] --> B[Resampler<br/>22050Hz 다운샘플링]
    B --> C[ONNX Runtime<br/>CQT + Harmonic Stacking]
    C --> D[RTNeural CNN<br/>4-stage 추론]
    D --> E[Note Events<br/>Posteriorgram → MIDI]
    E --> F[MIDI Post-Processing<br/>Scale Quantize / Time Quantize]
    F --> G[MIDI Output<br/>파일 내보내기 / 실시간 출력]
```

- **지원 입력 포맷**: WAV, AIFF, FLAC, MP3 (minimp3), OGG (Vorbis)
- **트랜스크립션**: Polyphonic, Pitch Bend 지원
- **MIDI 출력**: NEEDS_MIDI_OUTPUT=TRUE

---

## 🧪 테스트

| 항목          | 기술                                           |
| ------------- | ---------------------------------------------- |
| 프레임워크    | JUCE UnitTest                                  |
| 테스트 대상   | CNN 추론, Feature 추출, 노트 이벤트 생성, 성능 |
| 테스트 데이터 | Python 스크립트로 생성 (`gen_note_events.py`)  |
| 빌드          | `BUILD_UNIT_TESTS=ON` CMake 옵션               |

---

## 📦 배포 & 패키징

| 플랫폼      | 인스톨러                                                               | 코드 서명                        |
| ----------- | ---------------------------------------------------------------------- | -------------------------------- |
| **macOS**   | [Packages](http://s.sudre.free.fr/Software/Packages/about.html) (.pkg) | ✅ Apple Developer 인증서 + 공증 |
| **Windows** | [Inno Setup](https://jrsoftware.org/isinfo.php)                        | ❌ 미서명                        |
| **Linux**   | Raw Binary 배포 (VST3 + Standalone)                                    | —                                |

- **macOS Hardened Runtime**: 활성화
- **마이크 권한**: 활성화 (실시간 녹음 지원)
- **Entitlements**: `entitlements.plist` 포함

---

## 🔧 주요 빌드 옵션

```cmake
option(UniversalBinary "Build universal binary for mac" OFF)
option(RTNeural_Release "Debug 모드에서도 RTNeural만 Release로 빌드" OFF)
option(LTO "Link Time Optimization 활성화" ON)
option(BUILD_UNIT_TESTS "유닛 테스트 빌드" OFF)
```
