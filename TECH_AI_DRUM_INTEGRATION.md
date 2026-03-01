# DrumPitch 플러그인 통합: TranscriptionManager 모드 전환

이 문서는 드럼 AI 파이프라인(`DrumPitch`)을 NeuralNote 플러그인에 통합하는 방법과, 빌드 시스템 변경 사항을 설명합니다.

---

## 🎯 목적

드럼 모드와 선율 악기(Pitched) 모드를 **런타임에 전환 가능**하게 합니다.  
두 파이프라인은 완전히 독립적으로 유지되며, 모드 전환 시 서로의 상태를 오염시키지 않습니다.

---

## 🏗️ 통합 설계

### TranscriptionMode enum

```cpp
enum class TranscriptionMode {
    Pitched, // Default: BasicPitch CNN (선율 악기)
    Drum     // DrumPitch CNN (드럼/타악기)
};
```

### TranscriptionManager 변경 요약

| 항목                      | 변경 내용                                       |
| ------------------------- | ----------------------------------------------- |
| `#include`                | `DrumPitch.h` 추가                              |
| `mDrumPitch`              | `DrumPitch` 인스턴스 추가                       |
| `mTranscriptionMode`      | 현재 모드 상태 변수                             |
| `setTranscriptionMode()`  | 모드 전환 + 양측 reset                          |
| `_runModel()`             | 모드에 따라 BasicPitch 또는 DrumPitch 실행 분기 |
| `_updateTranscription()`  | 모드에 따라 updateMIDI() 분기                   |
| `_updatePostProcessing()` | 드럼: key-snap 생략, 시간 퀀타이즈만 적용       |
| `clear()`                 | 양측 모두 `reset()` 호출                        |

### 파라미터 재사용 전략

현재 플러그인 UI의 파라미터를 드럼 모드에서 다음과 같이 재활용합니다:

| 기존 파라미터                                 | Pitched 용도          | Drum 모드 재사용                                |
| --------------------------------------------- | --------------------- | ----------------------------------------------- |
| `NoteSensitivityId`                           | 음표 감도 (0.05~0.95) | **Onset Threshold** (타격 감도)                 |
| `SplitSensitivityId`                          | 음표 분리 감도        | **Class Threshold** (드럼 클래스 활성화 임계값) |
| `EnableTimeQuantizationId` + `TimeDivisionId` | 박자 퀀타이즈         | 동일하게 드럼 타격 박자 정렬에 사용             |

> [!NOTE]
> `EnableNoteQuantizationId` (Key Snap) 파라미터는 드럼 모드에서 **무시**됩니다.  
> 드럼은 음높이가 없으므로 스케일/키 기반 음표 보정이 의미가 없습니다.

---

## 🔧 빌드 시스템 변경 (CMakeLists.txt)

### DrumCNN 별도 Static 라이브러리

`BasicPitchCNN`과 동일하게, `DrumCNN.cpp`를 별도의 static 라이브러리로 분리하여 빌드합니다.  
이유: RTNeural의 템플릿을 여러 번 인스턴스화하면 컴파일이 매우 느려지기 때문에 빌드 타입에 관계없이 `-O3`로 컴파일 가능하게 분리합니다.

```cmake
add_library(DrumCNN STATIC Lib/Model/DrumCNN.cpp)
target_include_directories(DrumCNN PRIVATE ThirdParty/RTNeural Lib/Model)
# Debug 빌드에서도 RTNeural_Release 옵션 시 -O3 적용
target_link_libraries(DrumCNN PUBLIC RTNeural bin_data)
```

### Binary Data 자동 포함

`Lib/ModelData/*.json` GLOB 패턴이 이미 드럼 모델 JSON을 포함합니다:

- `drum_onset_model.json`
- `drum_classifier_model.json`
- `drum_velocity_model.json`

CMake 재실행 시 자동으로 BinaryData에 컴파일됩니다.

### 링킹

```cmake
target_link_libraries(${BaseTargetName}
    PRIVATE
    BasicPitchCNN  # 기존
    DrumCNN        # 신규 추가
    onnxruntime
    bin_data
    ...)
```

---

## 🔄 모드 전환 흐름

```
UI Button: "Drum Mode" 클릭
         │
         ▼
transcriptionManager.setTranscriptionMode(TranscriptionMode::Drum)
         │
         ├── mBasicPitch.reset()   ← 기존 모델 상태 클리어
         ├── mDrumPitch.reset()    ← 드럼 모델 상태 클리어
         └── mTranscriptionMode = Drum

새 오디오 녹음 후 트랜스크립션 요청
         │
         ▼
_runModel()
         │
         ├── [Drum mode] mDrumPitch.transcribeToMIDI()
         │                   → DrumFeatures → DrumCNN → DrumNotes
         │                   → time quantize만 적용
         │
         └── [Pitched mode] mBasicPitch.transcribeToMIDI()  (기존 유지)
                            → Features → BasicPitchCNN → Notes
                            → key snap + time quantize 적용
```

---

## 🔗 연관 파일

| 파일                       | 변경 여부                              |
| -------------------------- | -------------------------------------- |
| `TranscriptionManager.h`   | ✅ 수정 (DrumPitch include, enum, API) |
| `TranscriptionManager.cpp` | ✅ 수정 (4개 메서드 모드 분기)         |
| `CMakeLists.txt`           | ✅ 수정 (DrumCNN 라이브러리 추가)      |
| `DrumPitch.h/cpp`          | ✅ 신규 (이전 단계)                    |
