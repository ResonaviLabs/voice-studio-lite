# Beatrice 2 연결

Voice Studio는 Windows용 **Beatrice 2.0.0-rc.3** VST3 플러그인을 직접 불러옵니다. 모델 변환이나 별도 VST 호스트 설치는 필요하지 않습니다. 이 폴더에는 플러그인과 음성 모델이 들어 있지 않습니다.

## Lite 0.3 설치

왼쪽 **Beatrice 2**에서 안내와 이용 조건을 확인하고 **공식 팩 설치**를 선택합니다. 서버가 앱의 다운로드를 거절하면 [Project Beatrice 공식 사이트](https://prj-beatrice.com/)에서 Windows 2.0.0-rc.3 ZIP을 직접 받은 뒤 **ZIP 가져오기**로 불러옵니다. 앱이 공식 ZIP의 SHA-256을 확인하고 JVS 모델과 VST3를 설치합니다. 이미 설치했다면 **설치 관리**에서 JVS 모델을 다시 선택할 수 있습니다.

## 직접 설치하거나 다른 모델을 사용할 때

1. [Project Beatrice 공식 사이트](https://prj-beatrice.com/)에서 **Ver. 2.0.0-rc.3 → Windows**를 선택합니다.
2. 받은 ZIP 전체를 Voice Studio의 `models/` 폴더에 풉니다. 폴더 구조와 파일 이름을 그대로 유지합니다.
3. Lite에서는 **모델 열기**로 팩 안의 `.toml`을 선택합니다. 커뮤니티판에서는 모델 목록의 **↻**를 누르고 모델을 고릅니다. 화자 목록에서 원하는 목소리를 선택합니다. 모델이나 화자를 바꿀 때는 변환을 멈춥니다.

기본 모델 압축을 푼 뒤의 구조입니다.

```text
models/
  beatrice_2.0.0-rc.3/
    beatrice_2.0.0-rc.3.vst3/
      Contents/
        x86_64-win/
          beatrice_2.0.0-rc.3.vst3
    beatrice_paraphernalia_jvs/
      beatrice_paraphernalia_jvs.toml
      phone_extractor.bin
      pitch_estimator.bin
      waveform_generator.bin
      speaker_embeddings.bin
      embedding_setter.bin
```

다른 Beatrice 2 모델은 `models/` 안에 하나씩 별도 폴더로 풉니다. 모델 설정 파일 이름은 달라도 됩니다. 지원하는 TOML 버전은 `2.0.0-rc.0`, `2.0.0-beta.1`, `2.0.0-alpha.2`입니다. 베타와 알파 모델은 `embedding_setter.bin` 대신 `formant_shift_embeddings.bin`이 필요합니다. 실제 합성 시험은 공식 ZIP의 **JVS 2.0.0-rc.0** 모델로 했습니다.

플러그인을 따로 설치한 경우 `%CommonProgramFiles%\VST3` 안의 같은 플러그인도 인식합니다. 다른 경로라면 `VOICE_STUDIO_BEATRICE_VST3` 환경 변수에 `.vst3` 폴더 또는 그 안의 바이너리 경로를 지정합니다. 환경 변수 설정이 자동 검색보다 우선합니다.

## 이용 조건

- 공식 ZIP에 포함된 JVS 모델은 [JVS corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus)와 [JVS-MuSiC](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_music)의 조건을 따릅니다. 모델 설명은 허가 없는 영리 이용을 금지합니다.
- [공식 모델 1의 이용 약관과 다운로드](https://prj-beatrice.com/2.0.0-rc.0-official-model-1-terms.html)는 별도입니다. 약관을 직접 확인하고 동의한 경우에만 모델을 다운로드합니다. 모델 파일 재배포가 금지되며 변환 음성에는 화자별 조건이 적용됩니다.
- 배포할 때는 플러그인과 모델을 제외합니다. Lite는 사용자가 공식 팩 설치를 선택했을 때만 원본 ZIP 다운로드를 시도합니다. 이용 약관에 대신 동의하지 않습니다.

## 개발자용 API

Windows 10/11 x64, AVX2 CPU, 64비트 Python 3.11 이상과 NumPy가 필요합니다. 커뮤니티판에서 Python 3.10을 쓰는 경우 `tomli`를 추가하면 됩니다. 플러그인은 CPU에서 실행됩니다. VST3는 이 프로세스에서 실행되므로 출처를 신뢰할 수 있는 모델만 사용해야 합니다. 모델 검색은 플러그인을 실행하지 않습니다. 플러그인을 열기 전에 공식 Windows rc.3 바이너리의 SHA-256을 확인합니다. 다른 빌드나 버전은 호환성 검증 후에만 지원할 수 있습니다.

```python
from pathlib import Path
import numpy as np
from beatrice_engine import list_models, list_voices, open_model

models = list_models(Path("models"))
if not models:
    raise FileNotFoundError("No complete Beatrice model in models/")
print(list_voices(models[0]))
with open_model(models[0], sample_rate=48000, voice=0) as engine:
    print(engine.latency_samples)
    pcm = np.zeros(480, dtype=np.float32)
    converted = engine.process(pcm, pitch=0.0, formant=0.0)
```

- `voice`는 0부터 시작합니다. 음성 스트림마다 한 번 열고 연속된 블록을 같은 객체에 순서대로 넣습니다. 마지막에는 `close()`를 호출하거나 위처럼 `with`를 씁니다.
- 입출력은 길이가 같은 1차원 `float32` 모노 배열입니다. 기준 레벨은 ±1입니다. 지원 샘플레이트는 16, 24, 32, 44.1, 48, 88.2, 96 kHz입니다. 블록 크기는 자유롭게 정할 수 있으며 48 kHz에서 480샘플이 10 ms입니다.
- `pitch` 범위는 ±24반음, `formant` 범위는 ±2반음입니다. 플러그인 내부 단위는 각각 1/8반음과 1/2반음입니다. `latency_samples`는 플러그인이 보고한 지연이며 오디오 장치나 버퍼 지연은 별도입니다.
- 잘못된 모델과 입력은 `ValueError`, 누락된 플러그인이나 파일은 `FileNotFoundError`, 시스템 호환성이나 VST 처리 오류는 `RuntimeError` 또는 `OSError`를 발생시킵니다.

개발 환경에서 실제 모델을 포함해 검사할 때는 앱 폴더에서 PowerShell로 실행합니다. 테스트에는 마이크와 오디오 장치가 필요하지 않습니다.

```powershell
$env:BEATRICE_TEST_JVS = (Resolve-Path .\models\beatrice_2.0.0-rc.3\beatrice_paraphernalia_jvs).Path
python -m unittest -v beatrice_engine.test_engine
```

모델과 플러그인이 없으면 환경 변수를 지정하지 않고 검색 검사만 실행할 수 있습니다. 연동에 사용한 인터페이스는 [Beatrice VST](https://github.com/prj-beatrice/beatrice-vst)와 [Steinberg VST3 플러그인 인터페이스](https://github.com/steinbergmedia/vst3_pluginterfaces)에서 확인할 수 있습니다.
