# DrumNotes / DrumPitch: 이벤트 추출 및 파이프라인

이 문서는 드럼 AI 파이프라인의 **후처리(Post-processing)** 단계인 `DrumNotes`와 **전체 오케스트레이터** 역할의 `DrumPitch` 클래스의 기술적 설계를 설명합니다.

---

## 🎯 역할 분담

| 클래스      | 역할                        | 입력                | 출력                   |
| ----------- | --------------------------- | ------------------- | ---------------------- |
| `DrumNotes` | CNN 결과 → 드럼 이벤트 변환 | 3개의 Posteriorgram | `vector<Notes::Event>` |
| `DrumPitch` | 전체 파이프라인 실행        | Raw audio           | `vector<Notes::Event>` |

---

## 🔍 DrumNotes: 후처리 알고리즘

### 기존 Notes 클래스 대비 달라진 점

```
Notes (선율 악기)                   DrumNotes (드럼)
──────────────────────────          ──────────────────────────
입력: NotesPG, OnsetsPG, ContoursPG  입력: OnsetPG, ClassPG, VelocityPG
알고리즘: 에너지 드롭 기반 음표 길이  알고리즘: 로컬 피크 + 클래스 임계값
출력: 음높이+길이가 있는 음표         출력: 순간 타격 + 고정 길이 이벤트
pitch-bend 추출 있음                pitch-bend 없음
melodiaTrick 적용                  적용 안 함 (드럼은 폴리포닉 타격)
```

### 알고리즘 단계 (프레임 단위 순회)

```
for frameIdx in [0, numFrames):

  1. [타격 감지] onsetPG[frameIdx][0] >= onsetThreshold?
        NO → 건너뜀

  2. [로컬 최대값 확인] 이전/다음 프레임보다 이 프레임의 onset이 가장 큰가?
        NO (옆 프레임이 더 크면) → 건너뜀 (중복 방지)

  3. [클래스별 처리] for classIdx in [0, NUM_DRUM_CLASSES):
        a. classPG[frameIdx][classIdx] >= classThreshold?
              NO → 건너뜀
        b. frameIdx - lastHitFrame[classIdx] >= minHitGapFrames?
              NO → 건너뜀 (너무 빠른 연타 억제)
        c. velocityPG[frameIdx][classIdx] → MIDI velocity 변환
        d. Notes::Event 생성 및 리스트에 추가
        e. lastHitFrame[classIdx] = frameIdx 업데이트

  4. Events 시간순 정렬 (Notes::sortEvents 재사용)
```

### Velocity 변환

```
rawVelocity (0.0 ~ 1.0)
   × DRUM_VELOCITY_SCALE (127.0)
   → round → clamp [DRUM_VELOCITY_MIN(10), 127]
   = MIDI Velocity (10 ~ 127)
```

> [!TIP]
> **Ghost note 보존**: `DRUM_VELOCITY_MIN = 10` 설정으로, 아주 약한 타격(고스트 노트)도 최소 velocity 10으로 보존됩니다. 이 값은 `DrumNotes::ConvertParams`를 통해 런타임에 변경 가능합니다.

---

## 🏗️ DrumPitch: 파이프라인 오케스트레이터

### 전체 흐름

```
Raw Audio [N samples, 22050 Hz]
         │
         ▼
 DrumFeatures::computeFeatures()
         │  drum_features_model.ort (ONNX)
         ▼
 Mel-spectrogram [num_frames × 128]
         │
         ▼  ──── 프레임 루프 ────────────────────────────────────
 DrumCNN::frameInference(frame[128])
    ├── mOnsetModel    → onsetPG[frameIdx][0]
    ├── mClassModel    → classPG[frameIdx][9]
    └── mVelocityModel → velocityPG[frameIdx][9]
         │  ──────────────────────────────────────────────────────
         ▼
 DrumNotes::convert(onsetPG, classPG, velocityPG)
         │
         ▼
 vector<Notes::Event>  (MIDI 이벤트 리스트)
         │
         ▼
 MIDI 파일 저장 / 피아노 롤 렌더링
```

### `updateMIDI()` 빠른 재처리

```
setParameters(threshold, classThreshold) 호출
         │
         ▼  ← Feature 계산 없음, CNN 없음
DrumNotes::convert(기존 PG 재사용)
         │
         ▼
갱신된 Notes::Event 리스트
```

`BasicPitch::updateMIDI()`와 동일한 패턴으로, UI에서 파라미터를 조절할 때마다 CNN을 다시 돌리지 않고 빠르게 후처리만 재실행합니다.

### `Notes::Event` 호환성 유지

DrumNotes는 `Notes::Event` 구조체를 그대로 사용합니다:

| 필드                    | 드럼 해석                                            |
| ----------------------- | ---------------------------------------------------- |
| `pitch`                 | General MIDI 드럼 노트 번호 (36=Kick, 38=Snare, ...) |
| `startTime` / `endTime` | 타격 시각 ~ 타격+50ms                                |
| `amplitude`             | MIDI velocity (0~1로 정규화)                         |
| `bends`                 | 빈 배열 (드럼은 pitch-bend 없음)                     |

이 덕분에 기존 `MidiFileWriter`, `PianoRoll`, `TranscriptionManager` 코드를 **수정 없이** 드럼 이벤트를 출력할 수 있습니다.

---

## 🔗 연관 파일

| 파일                         | 역할                       |
| ---------------------------- | -------------------------- |
| `DrumConstants.h`            | 임계값, MIDI 맵, 상수 정의 |
| `DrumCNN.h/cpp`              | 3-model CNN 추론           |
| `DrumFeatures.h/cpp`         | Mel-spectrogram 특징 추출  |
| `TranscriptionManager.h/cpp` | 다음 단계: 모드 전환 통합  |
