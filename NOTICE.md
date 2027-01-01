# Voice Studio Lite 구성 요소

- 실시간 출력용 [Resonavi Audio 0.1.0-preview.3](https://github.com/ResonaviLabs/resonavi-audio/releases/tag/v0.1.0-preview.3)의 Windows x64 DLL을 전체판 및 업데이트 ZIP에 포함합니다. Copyright (c) 2027 Resonavi Labs. 재배포 시 [MIT 라이선스와 저작권 고지](audio/LICENSE)를 유지해야 합니다.
- 선택 사항인 Resonavi Voice SDK 프리뷰 1·2·3은 별도로 배포합니다. SDK를 재배포할 때는 해당 버전의 라이선스와 제3자 고지를 함께 유지해야 합니다.

- 실행용 ZIP에 포함된 공식 Windows CPython 3.11.9와 표준 라이브러리에는 `.runtime/python/LICENSE.txt` 및 동봉 Tcl/Tk 고지가 적용됩니다. 배포 출처와 파일 정보는 ZIP 안의 `.runtime/PYTHON_RUNTIME.json`에 있습니다.
- RVC의 원저작권 및 MIT 이용 허가 문구는 [converter/rvc/LICENSE](converter/rvc/LICENSE)에 있습니다. [변환기 출처와 공용 모델 안내](converter/NOTICE.md)를 확인하시기 바랍니다. RVC 추론은 Voice Studio Mobile의 분할 ONNX 규격과 호환됩니다.
- Lite 실행 환경은 첫 실행 시 NumPy, python-sounddevice, ONNX Runtime DirectML 및 그 의존성을 설치합니다. `.pth` 파일을 열면 변환 전용 환경에서 CPU용 PyTorch, ONNX, ONNX Runtime 등을 설치합니다. 각 구성 요소의 라이선스는 설치된 패키지의 고지를 따릅니다.
- [Project Beatrice](https://prj-beatrice.com/) 플러그인과 모델은 별도입니다. 사용자가 앱에서 공식 Windows ZIP 설치를 선택하면 원본에 포함된 고지를 유지한 채 설치합니다. JVS 모델은 허가 없는 영리 이용이 제한됩니다. [Beatrice 2 이용 안내](beatrice_engine/README.md)를 확인하시기 바랍니다.
- 피치 추출용 [AstraF0 0.1.0](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478)은 공식 체크포인트를 ONNX로 변환한 모델입니다. Copyright (c) 2026 AstraF0 contributors. [MIT 라이선스와 고지](assets/pitch/astraf0/LICENSE) 및 [원본과 변환 파일 정보](assets/pitch/astraf0/manifest.json)를 함께 제공합니다. 재배포 시 이 고지를 유지해야 합니다.
- 입력 잡음 제거에는 [FastEnhancer Tiny 48 kHz](https://github.com/aask1357/fastenhancer/releases/tag/onnx-48khz-v1)를 사용합니다. Copyright (c) 2025 AHN Sung Hwan. 공식 저장소의 [MIT 라이선스와 저작권 고지](assets/denoise/fastenhancer/LICENSE), [모델 출처 및 검증 정보](assets/denoise/fastenhancer/manifest.json)를 함께 제공합니다. 재배포할 때에도 이 고지를 유지해야 합니다.
- 배포 ZIP에는 사용자 설정, 목소리 변환용 모델, 변환 캐시, 녹음이나 가상 오디오 드라이버가 들어 있지 않습니다. 사용 권한이 있는 모델과 음성만 사용해야 합니다.

## Resonavi Audio

The full and update ZIPs include the Windows x64 DLL from [Resonavi Audio 0.1.0-preview.3](https://github.com/ResonaviLabs/resonavi-audio/releases/tag/v0.1.0-preview.3). Copyright (c) 2027 Resonavi Labs. Retain the [MIT license and copyright notice](audio/LICENSE) when redistributing it.

## Optional Resonavi Voice SDK

Lite can load the separately supplied Resonavi Voice SDK [Preview 3](https://github.com/ResonaviLabs/resonavi-voice/releases/tag/v0.1.0-preview.3), [Preview 2](https://github.com/ResonaviLabs/resonavi-voice/releases/tag/v0.1.0-preview.2) and [Preview 1](https://github.com/ResonaviLabs/resonavi-voice/releases/tag/v0.1.0-preview.1). Its DLL, plugins and common models are distributed in the SDK packages. Retain the SDK's LICENSE, NOTICE.md and third-party notices with those files. The Lite releases do not bundle the SDK, speaker checkpoints, personal settings or recordings.
