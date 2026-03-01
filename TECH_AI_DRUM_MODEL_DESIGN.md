# 드럼 AI 모델 재설계 (Drum AI Model Redesign)

NeuralNote의 기존 BasicPitch (선율 악기 전용) AI 파이프라인을 **드럼/타악기에 최적화된 병렬 파이프라인**으로 확장합니다. 기존 코드를 유지하면서, 새로운 드럼 전용 모델 클래스를 추가하여 두 모드(Pitched / Drum)를 동시에 지원하도록 합니다.

> [!IMPORTANT]
> **학습된 가중치 파일 없음**: 이 구현은 **모델 아키텍처(코드 구조)**만 생성합니다. 실제 드럼 학습 데이터(킥/스네어/하이햇 등의 라벨링 데이터)로 학습된 `.json` 가중치 파일은 별도의 Python 학습 파이프라인에서 생성해야 합니다. 현재 구현에서는 **플레이스홀더 가중치**를 사용합니다.

> [!WARNING]
> **기존 BasicPitch 코드 수정 최소화**: 기존 선율 악기 코드(`BasicPitch*`, `Features*`, `Notes*`)는 수정하지 않고, 드럼 전용 클래스를 새로 생성하는 전략입니다. `TranscriptionManager`만 모드 전환 로직을 추가합니다.

---

## 📋 변경 사항 요약

### 드럼 상수 정의

#### [NEW] `DrumConstants.h`

기존 `BasicPitchConstants.h`에 대응하는 드럼 전용 상수 파일:

```cpp
// 드럼 킷 클래스 (General MIDI 드럼맵 기반)
static constexpr int NUM_DRUM_CLASSES = 9;
// Kick(36), Snare(38), ClosedHH(42), OpenHH(46),
// LowTom(41), MidTom(43), HighTom(45), Crash(49), Ride(51)

static constexpr int DRUM_MIDI_MAP[9] = {36, 38, 42, 46, 41, 43, 45, 49, 51};

// 특징 추출 관련
static constexpr int DRUM_NUM_MEL_BINS = 128;      // Mel 주파수 빈 수
static constexpr int DRUM_NUM_HARMONICS = 1;        // 드럼은 Harmonic stacking 불필요
static constexpr int DRUM_SAMPLE_RATE = 22050;
static constexpr int DRUM_FFT_HOP = 256;
static constexpr int DRUM_FFT_SIZE = 2048;
```

---

### 드럼 특징 추출기

#### [NEW] `DrumFeatures.h` / `DrumFeatures.cpp`

기존 `Features` 클래스(CQT + Harmonic Stacking)를 대체하는 **Mel-Spectrogram 기반 특징 추출기**:

- 드럼 소리는 배음 구조가 불규칙하므로, CQT 대신 **Mel-spectrogram**이 더 적합
- ONNX Runtime으로 `drum_features_model.ort`를 로딩하여 Mel-spectrogram 연산
- 입력: raw audio `[1, N, 1]` → 출력: `[1, frames, 128]` (128 Mel bins)

---

### 드럼 CNN 모델

#### [NEW] `DrumCNN.h` / `DrumCNN.cpp`

기존 `BasicPitchCNN`의 4모델 구조를 드럼에 맞게 **3모델**로 재설계:

**① `mDrumOnset` (타격 감지 모델)**

- 입력: `[128, 1]` (1프레임 Mel-spectrogram)
- 출력: `[1]` (이 순간 타격이 발생했는가? 0~1 확률)
- RTNeural Conv2D + Sigmoid

**② `mDrumClassifier` (악기 분류 모델)**

- 입력: `[128, 1]` (1프레임 Mel-spectrogram)
- 출력: `[9]` (9개 드럼 클래스 각각의 확률)
- RTNeural Conv2D + Softmax

**③ `mDrumVelocity` (강도 예측 모델)**

- 입력: `[128, 1]` (1프레임 Mel-spectrogram)
- 출력: `[9]` (9개 드럼 클래스 각각의 velocity 0~1)
- RTNeural Conv2D + Sigmoid (회귀 방식)

플레이스홀더 가중치 JSON 파일 3개 생성:

- `drum_onset_model.json`
- `drum_classifier_model.json`
- `drum_velocity_model.json`

---

### 드럼 이벤트 후처리

#### [NEW] `DrumNotes.h` / `DrumNotes.cpp`

기존 `Notes` 클래스의 드럼 전용 버전. 드럼의 특성상:

- **피치 벤드 불필요** (드럼은 음높이가 없음)
- **Contour 불필요**
- **Velocity 출력 추가** (Notes::Event에 velocity 정보 포함)
- `DrumEvent` 구조체: `{startTime, startFrame, drumClass, midiNote, velocity}`
- 드럼 타격은 대부분 "순간적" 이므로 endTime은 고정 길이(~50ms)

핵심 로직:

1. Onset PG에서 로컬 피크 탐색 (타격 감지)
2. 해당 프레임의 Classification PG에서 최대 확률 드럼 클래스 선택
3. Velocity PG에서 해당 드럼 클래스의 강도 읽기
4. MIDI 노트 매핑 (General MIDI 드럼맵)

---

### 드럼 파이프라인 오케스트레이터

#### [NEW] `DrumPitch.h` / `DrumPitch.cpp`

기존 `BasicPitch` 클래스에 대응하는 드럼 전용 오케스트레이터:

- `DrumFeatures` → `DrumCNN` → `DrumNotes` 순서로 파이프라인 실행
- `transcribeToMIDI(float* inAudio, int inNumSamples)` 인터페이스 유지
- 출력을 `Notes::Event` 형식으로 변환하여 기존 MIDI 내보내기/피아노 롤과 호환

---

### 빌드 시스템 업데이트

#### [MODIFY] `CMakeLists.txt`

- `DrumCNN.cpp`를 `BasicPitchCNN`과 동일하게 별도 static 라이브러리로 빌드
- 새 드럼 모델 가중치 JSON 파일을 binary data에 포함
- 새 소스파일들이 자동으로 GLOB에 의해 포함됨 (추가 작업 최소)

---

### 플러그인 통합

#### [MODIFY] `TranscriptionManager.h` / `TranscriptionManager.cpp`

- `DrumPitch` 인스턴스 추가
- 모드 전환 (`Pitched` / `Drum`) 지원을 위한 enum 추가
- `_runModel()` 내부에서 현재 모드에 따라 `mBasicPitch` 또는 `mDrumPitch` 호출

---

### 테스트

#### [NEW] `drum_cnn_test.h`

기존 `cnn_test.h` 패턴을 따르는 드럼 CNN 단위 테스트:

- DrumCNN 인스턴스 생성 및 reset 확인
- 제로 입력에 대한 추론 실행 확인
- 출력 차원 검증 (onset: 1, classification: 9, velocity: 9)

#### [MODIFY] `Tests.cpp`

- `drum_cnn_test()` 함수 호출 추가

---

## 🔍 검증 계획

### Automated Tests

1. **빌드 컴파일 확인**:

   ```bash
   cd /Users/alexp/Workspace/NeuralNote
   cmake -B build -DBUILD_UNIT_TESTS=ON
   cmake --build build --target NeuralNote 2>&1 | tail -20
   ```

2. **드럼 CNN 단위 테스트**:
   ```bash
   cmake --build build --target UnitTests
   ./build/Tests/UnitTests_artefacts/Debug/UnitTests
   ```

### Manual Verification

> [!NOTE]
> 실제 드럼 오디오 트랜스크립션의 정확도 테스트는 학습된 가중치 파일이 준비된 후에만 가능합니다. 현재 단계에서는 **아키텍처의 빌드 가능 여부**와 **데이터 흐름의 올바른 형태(shape) 검증**에 집중합니다.

- 플러그인을 Standalone 모드로 빌드하여 실행
- 드럼 모드 전환이 크래시 없이 동작하는지 확인
