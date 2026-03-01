# DrumCNN: 드럼 타격 인식 신경망

이 문서는 드럼/타악기 트랜스크립션 파이프라인의 핵심 추론 엔진인 `DrumCNN` 클래스의 기술적 설계를 설명합니다.

---

## 🎯 목적과 역할

`DrumCNN`은 기존 `BasicPitchCNN`(선율 악기용, 4모델 구조)을 드럼 전용으로 재설계한 클래스입니다.  
단일 Mel-스펙트로그램 프레임 `[128 bins]`을 입력받아 **3개의 병렬 CNN 모델**을 동시에 통과시켜 세 가지 기본 질문에 답합니다:

| 모델             | 질문                        | 출력 크기             |
| ---------------- | --------------------------- | --------------------- |
| `mOnsetModel`    | **지금 타격이 발생했는가?** | `[1]` (0~1 확률)      |
| `mClassModel`    | **어떤 드럼 파트인가?**     | `[9]` (9 클래스 확률) |
| `mVelocityModel` | **얼마나 세게 쳤는가?**     | `[9]` (0~1 velocity)  |

---

## 🏗️ 아키텍처 상세

### 기존 BasicPitchCNN 대비 달라진 점

```
BasicPitchCNN (선율 악기)           DrumCNN (드럼)
──────────────────────────          ──────────────────────
입력: [264 CQT bins × 8 harmonics]  입력: [128 Mel bins]
모델 수: 4개 (순차적)               모델 수: 3개 (병렬)
출력: Contour[264], Notes[88],      출력: Onset[1], Class[9], Velocity[9]
      Onsets[88]
Lookahead 필요 (순차 의존성)        Lookahead 불필요 (완전 병렬)
```

### 모델 구조 (3모델 공통 패턴)

```
[Input: 128 Mel bins]
        │
        ▼
┌─────────────────────────────┐
│ Conv2D (1→16/32 ch, 3×3/5×5)│  ← 공간적 패턴 학습
│ + ReLU                      │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Conv2D (16/32→out_ch, 1×1)  │  ← 채널 압축 (projection)
│ + Sigmoid                   │  ← 확률/강도값 (0~1)
└─────────────────────────────┘
        │
        ▼
[Output: 1 or 9 values]
```

### 모델별 하이퍼파라미터

|                       | Onset                | Classifier      | Velocity        |
| --------------------- | -------------------- | --------------- | --------------- |
| **1st Conv channels** | 1→16                 | 1→32            | 1→32            |
| **1st Conv kernel**   | 3×3                  | 5×5             | 5×5             |
| **2nd Conv channels** | 16→1                 | 32→9            | 32→9            |
| **출력 크기**         | 1                    | 9               | 9               |
| **최종 활성화**       | Sigmoid              | Sigmoid         | Sigmoid         |
| **학습 목적**         | 이진분류 (타격/무음) | 다중레이블 분류 | 회귀 (velocity) |

> [!NOTE]
> **Classifier vs Velocity**: 두 모델의 아키텍처는 동일하지만 **학습 데이터의 타겟값이 다릅니다**.
>
> - Classifier: 타겟 = 드럼 클래스 원-핫 레이블 (0 or 1)
> - Velocity: 타겟 = 실제 MIDI velocity를 0~1로 정규화한 연속값

---

## 📊 데이터 흐름

```
DrumFeatures::computeFeatures()
        │
        │  [num_frames, 128] → 프레임 단위로 슬라이스
        ▼
DrumCNN::frameInference(inData[128])
        │
        ├── mOnsetModel.forward()    → outOnset[1]
        ├── mClassModel.forward()    → outClass[9]
        └── mVelocityModel.forward() → outVelocity[9]
        │
        ▼  (전체 시퀀스 완료 후)
mOnsetPG  [num_frames, 1]           → 타격 위치 지도
mClassPG  [num_frames, 9]           → 드럼 클래스 지도
mVelocPG  [num_frames, 9]           → velocity 지도
        │
        ▼
DrumNotes::convert() → DrumEvent 리스트 → MIDI 출력
```

---

## ⚡ 실시간 특성

BasicPitchCNN은 모델 간 **순차 의존성** (Contour → Note → Onset 2단계)으로 인해 `Lookahead` 버퍼링이 필요했습니다.  
DrumCNN의 3모델은 **완전히 독립적으로** 같은 입력 프레임에 병렬 실행되므로:

- `Lookahead = 0` (추가 지연 없음)
- 각 모델의 내부 RTNeural 상태(Conv2D 리셉티브 필드)만 `reset()` 호출로 초기화
- CoreAudio 리얼타임 스레드에서 안전하게 실행 가능

---

## 🔧 가중치 파일

| 파일                         | 위치             | 상태            |
| ---------------------------- | ---------------- | --------------- |
| `drum_onset_model.json`      | `Lib/ModelData/` | ⚠️ 플레이스홀더 |
| `drum_classifier_model.json` | `Lib/ModelData/` | ⚠️ 플레이스홀더 |
| `drum_velocity_model.json`   | `Lib/ModelData/` | ⚠️ 플레이스홀더 |

> [!IMPORTANT]
> 현재 JSON 파일들은 아키텍처 명세만 포함한 **플레이스홀더**입니다.  
> 실제 가중치는 Python 학습 파이프라인(Keras/PyTorch)에서 훈련 후 RTNeural 호환 JSON 형식으로 내보내야 합니다.
>
> **권장 학습 데이터**: ENST-Drums, MDB-Drums, Groove MIDI Dataset (Google Magenta)

---

## 🔗 연관 파일

| 파일                 | 역할                             |
| -------------------- | -------------------------------- |
| `DrumConstants.h`    | 상수 정의 (클래스 수, 임계값 등) |
| `DrumFeatures.h/cpp` | 입력 Mel-spectrogram 생성        |
| `DrumNotes.h/cpp`    | 출력 PG → DrumEvent 변환         |
| `DrumPitch.h/cpp`    | 전체 파이프라인 오케스트레이터   |
