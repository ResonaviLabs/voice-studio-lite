# Voice Studio Lite 0.5.1 Preview

**English** · [한국어](README.ko.md)

Voice Studio Lite converts microphone audio in real time on **Windows 10/11 x64**. Choose the default ONNX engine, connect Resonavi Voice SDK for direct RVC inference, or install Beatrice 2 from the app. Lite runs independently of [Voice Studio Community](https://github.com/ResonaviLabs/voice-studio-community) and keeps its own settings.

**[Download for Windows x64](https://github.com/ResonaviLabs/voice-studio-lite/releases/download/v0.5.1-preview/VoiceStudio-Lite-v0.5.1-preview.zip)** · [Update ZIP](https://github.com/ResonaviLabs/voice-studio-lite/releases/download/v0.5.1-preview/VoiceStudio-Lite-v0.5.1-preview-update.zip) · [Release notes and SHA-256 checksums](https://github.com/ResonaviLabs/voice-studio-lite/releases/tag/v0.5.1-preview)

Lite 0.5.1 includes [Resonavi Audio Preview 3](https://github.com/ResonaviLabs/resonavi-audio/releases/tag/v0.1.0-preview.3). After a long input interruption, Lite resets the expected arrival time and Audio restores its startup reserve if playback resumes without a backlog. Cancelling during output setup prevents the microphone from starting. Device failures retain their original error code, and the next status update counts any rejected output block.

Earlier measurements cover [Lite 0.5.0 playback](docs/OUTPUT.md) and [Lite 0.4.0 ONNX and SDK inference](docs/SDK_COMPARISON.md).

<a id="처음-실행하기"></a>

## Quick start

1. Extract the **full ZIP** to a short, writable path such as `D:\VoiceLite`. Run **`Voice Studio Lite.bat`**. The first launch needs internet access to install packages. The full ZIP includes Python and runs without a separate CUDA installation.
2. Under **내 목소리 모델** (voice model), choose an engine. For [RVC v2](#rvc-v2), click **모델 열기** and select a trusted `.pth` or split ONNX model. If you have no model, try the [Beatrice 2 installer](#beatrice-2). The ZIP contains no speaker models.
3. Click **성능 검사** (benchmark). Lite processes synthetic audio without opening the microphone or playback devices and saves the results in `reports/`.
4. Check **마이크 입력** (microphone) and **변환 출력** (converted output). Start with WASAPI shared mode at 48 kHz. If the devices fail to open, try MME. Click **변환 시작** (start conversion).
5. For Discord, send Lite's output to the playback endpoint of an installed virtual cable and select its recording endpoint as the Discord input. For example, use **CABLE Input** in Lite and **CABLE Output** in Discord. The ZIP does not include a cable driver. Use headphones for monitoring.

**Updating from Lite 0.1.0–0.5.0**

Close Lite and back up the installation. Copy the contents of the update ZIP's `VoiceStudio-Lite` folder into the folder that contains `Voice Studio Lite.bat`. Keep `.cache`, `.venv` and `models` in place. This patch updates Lite and its bundled Audio DLL. If you use the optional Voice SDK, update it separately.

## RVC v2

### Connect Resonavi Voice SDK

1. Extract the [Resonavi Voice Preview 3](https://github.com/ResonaviLabs/resonavi-voice/releases/tag/v0.1.0-preview.3) Windows x64 package to a new folder. **Native** supports native CPU and DirectX 12. **Full** adds CUDA, DirectML and ONNX CPU. Both require an x86-64-v3 CPU. CUDA requires an NVIDIA driver compatible with CUDA 12.8.
2. Select **RVC · SDK → 폴더 선택** (choose folder). Point to the SDK root containing `SHA256SUMS` and `bin`. You can reuse an existing SDK or extract it into `sdk/` beside the Lite launcher. Lite saves the selected path locally. Choose **SDK 연결** to change it.
3. Open your model, select an SDK device and block size and click **성능 검사**. Select the same block length on both engines for a comparison.

**CUDA memory fix** — Lite still accepts Voice Previews 1 and 2. To get the memory fix, download **Voice Preview 3 Full** and select its folder using **SDK 연결**. The fix addresses RAM growth when one process repeatedly opens and closes CUDA models. The SDK keeps the synthesis module and cuBLAS loaded until that process exits. Lite already runs each stream or benchmark in a separate worker, so the impact may be small.

The SDK reads speaker 0 directly from supported 32 or 48 kHz RVC v2 F0 models. It accepts uncompressed `torch.save` ZIPs up to 256 MiB with a subset of protocol 2 tensors. This skips the initial ONNX export. Opening a split ONNX pair selects **RVC · ONNX**. If a checkpoint or device is unsupported, return to **RVC · ONNX**. These settings stay outside your model files.

- CUDA supports 20, 40 and 50 ms blocks. Other SDK routes also support 60, 120, 160 and 240 ms. The SDK uses 120 ms of lookahead at 50 ms and 40 ms at other sizes. Account for this when comparing latency.
- Stop SDK conversion to change formant. Pitch, gain and gate remain live. SDK CUDA allows content mode switching without the extra GPU preparation option.
- Lite applies input gain, FastEnhancer Tiny, gate and output gain once each. Denoising uses Python ONNX Runtime when enabled.

### RVC · ONNX

This is the default path. Automatic per-stage device selection and CPU economy mode apply to this engine.

| Model | How to open it |
| --- | --- |
| RVC v2 `.pth` | Select a 32 or 48 kHz inference model with pitch (F0). Lite uses speaker 0. |
| Split ONNX | Put the Voice Studio Mobile–style `.enc.onnx` and `.dec.onnx` pair in the same folder and select either file. For 32 kHz, include the matching `model.json`. Lite assumes 48 kHz if it is missing. |

Lite does not support RVC v1, 40 kHz models, training checkpoints, retrieval indexes or model blending. Open only trusted models you have permission to use.

The first time you benchmark or convert a `.pth` file, a separate CPU environment exports it to ONNX. Lite compares outputs at two input lengths and caches the result by the original file's SHA-256. It rebuilds damaged exports and repeats the export if the source or conversion format changes. Split ONNX models skip converter setup. The live engine runs without loading PyTorch.

Allow about **310 MiB** for the base installation, **704 MiB** for the optional `.pth` converter and extra space for each model's cache. The first RVC run downloads about **709 MiB** of shared analysis models with RMVPE or **360 MiB** with AstraF0. Lite reuses existing files and keeps them when you switch trackers. Memory use depends on the model and hardware.

## Beatrice 2

Beatrice 2 runs on a CPU with AVX2 support and uses its own models and pitch tracker.

1. Select **Beatrice 2**. The installer opens on first use. Reopen it through **설치 관리** (manage installation).
2. Review the [JVS terms and installation layout](beatrice_engine/README.md). Select **공식 팩 설치** to download the official [Project Beatrice](https://prj-beatrice.com/) Windows 2.0.0-rc.3 ZIP (about 41 MB). If the download fails, get the same Windows ZIP from **공식 사이트** and select **ZIP 가져오기**. Leave the ZIP intact.
3. Lite verifies the ZIP's SHA-256 and installs the VST3 plug-in and JVS pack under `models/`. It reuses this installation and needs no separate VST host or RVC download.
4. Choose one of 100 JVS speakers under **화자**. Use **화자 선택** to search by name or number and save favorites. Stop conversion before changing speakers or models. Start with a **20 ms** block and AI denoising off.
5. For another Beatrice 2 model, install the plug-in first. Leave the model folder intact and open its `.toml` through **모델 열기**. ZIP import accepts only the original Windows rc.3 archive.

Commercial use of JVS voices is restricted without permission. Other models have their own terms. The plug-in and voices are separate downloads.

## Audio and live controls

Lite processes **input gain → AI denoising → microphone gate → conversion → output gain**.

| Control | What to adjust |
| --- | --- |
| **목소리** (voice) | Adjust input and output gain separately. Reduce input gain if audio clips. Pitch and formant shifts use semitones. Double-click a slider to reset it, or select **초기화** to reset the current tab. |
| **AI 잡음 제거** (AI denoising) | [FastEnhancer Tiny](https://github.com/aask1357/fastenhancer/releases/tag/onnx-48khz-v1) uses one CPU thread. Stop conversion to switch it on or off. Adjust strength live from the default 75% to 40–60% if breaths or word endings disappear. |
| **마이크 게이트** (gate) | Works independently of AI denoising. −90 dB disables it. Try −55 dB in a quiet room. Lower the threshold if whispers get cut off. For noise during speech, try AI denoising. |
| **모니터링** (monitoring) | Choose headphones on a device separate from the main output, or select **사용 안 함** to disable monitoring. The monitor starts at −12 dB. Its gain and disconnection do not affect the main output. |

AI denoising starts off, so Lite skips loading the model and adds no denoising delay. When enabled, it adds 1,024 samples at 48 kHz (about **21.3 ms**) at any strength. The gate uses 5 ms windows with a 50 ms hold and a 60 ms fade. It adds no extra audio block.

The bottom status indicators open the corresponding settings. **다크 모드** (dark mode) works during conversion. The value in ms at the top shows the selected audio block size.

### Live output

Both ZIPs include Resonavi Audio. For ONNX, SDK and Beatrice 2, Lite uses it by default on a **48 kHz mono or stereo WASAPI output**. It estimates when the next block will arrive and adjusts the playback reserve. Microphone capture and the headphone monitor still use PortAudio. You can use this feature without installing the Voice SDK.

During conversion the status line identifies **Resonavi Audio** or **기존 출력** (legacy) with the reason. Lite uses the existing PortAudio path on the selected device for MME, other mix formats, duplicate or unmatched WASAPI names, or if the verified DLL cannot open the output. A lost output during conversion stops the stream. Check the device and restart conversion.

To compare with legacy output, close Lite and run these commands in PowerShell from its installation folder. Launch normally from Explorer to return to automatic selection.

```powershell
$env:RESONAVI_LITE_OUTPUT = 'legacy'
& '.\Voice Studio Lite.bat'
```

### Output volume by model

On the **Voice** tab, **모델별 출력 음량** automatically remembers the last output gain for each RVC model file and each speaker in a Beatrice 2 pack. A model without saved settings starts with your previous shared output level, or 0 dB on a fresh installation.

Use **저장** to name the current level. Select a name and use **불러오기** to recall it during conversion. **삭제** removes the selected preset and keeps the current level. Presets leave pitch, input gain, denoising, gate, monitoring and audio devices unchanged.

## Performance and latency

Start RVC · ONNX at **240 ms**. If processing finishes comfortably within each block, try **160 → 120 → 80 ms**. Shorter context and transitions can change pronunciation and tone.

| Reading | Meaning |
| --- | --- |
| **중앙값 / P95** | Median and 95th-percentile processing time. If P95 approaches the block size, increase the block size and test again. |
| **기한 초과** | Number of blocks that took longer to process than their duration. |
| **버퍼** | Audio remaining in the main playback queue just before the last output block was added. |
| **출력 부족** | Main playback shortages. Each continuous queue shortage counts once. Legacy mode also counts PortAudio underflow flags. |
| **누락** | Capture overflow events and discarded playback blocks. |

The benchmark measures 40 consecutive blocks after warm-up. It includes the current effects and speech settings, uses the original ContentVec mode and excludes device I/O and monitoring. The `effects` section records denoising strength, added delay and average processing cost. If the test signal goes silent, lower the gate threshold or denoising strength.

End-to-end latency includes collecting one input block, engine lookahead or waveform alignment, playback reserve and device and cable delay. Resonavi Audio adjusts the reserve with a 10 ms minimum rounded up to a device period and a 40 ms maximum. Legacy mode sets 10–60 ms based on block size and initial processing time. The queue reading alone cannot measure end-to-end latency. Heat and gaming load can change results.

### ONNX CPU and GPU selection

- **자동** (automatic) compares the CPU with GPUs that Windows exposes through [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). Intel Iris Xe, UHD, AMD Radeon and NVIDIA support depends on DirectX 12, the driver and model operations. Some operations may run on the CPU.
- Lite measures content extraction, pitch tracking, encoding and synthesis separately. It uses one warm-up and the median of four runs per stage. It checks output shape, finite values and relative RMS error within 3% of the CPU result. Automatic mode switches only when a candidate cuts processing time by more than 5%. Listen to the result as well.
- Lite saves the device selection on first use and after a benchmark. It reuses the selection for the same model and block size. Initial setup can take time. Retest after driver or power changes.
- A manually selected GPU runs every stage that passes, even if slower. Failed stages fall back to CPU. AstraF0 always runs on CPU. If automatic selection crashes, choose **CPU 전용** (CPU only).

### Older PCs

Select **연산 장치 → CPU 절약 · 구형 PC** (CPU economy) for RVC, turn off AI denoising and benchmark at **240 ms**. This skips GPU initialization and comparisons. If deadlines keep slipping, try **360 ms**. Larger blocks add latency. A median above the block duration indicates that this device and model cannot keep up reliably. If available, compare automatic GPU selection or Beatrice 2 at 20 ms.

Economy mode reduces past context from 320 to 120 ms and crossfade from 30 to 20 ms. It synthesizes only the span needed for the current formant shift, which may change the tone at joins. Automatic and CPU-only modes retain the original settings.

During live ONNX conversion, Lite can skip inference when the input, retained history and overlap are all exactly zero. It resumes with the first nonzero block. A noisy microphone may prevent this unless the gate is active. Benchmarks always run inference.

### Startup errors

For ONNX Runtime DLL errors, review the [Windows installation guide](https://onnxruntime.ai/docs/install/) and install or repair the [Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). If core dependencies work but ONNX Runtime fails to load, Beatrice 2 can run with AI denoising off. On older Windows builds, check the OS version and hardware support if [AVX2 detection](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-isprocessorfeaturepresent) fails.

## RVC pitch and intonation

Stop conversion and open **음역 · 억양 → 피치 추출기** (range and intonation → pitch tracker), or click the pitch indicator under the model card. Choose **RMVPE** (default) or **AstraF0**. Both estimate pitch every 10 ms and use the same pitch controls. You can switch without retraining or re-exporting the voice model.

AstraF0 uses a bundled ONNX model on one CPU thread. The other RVC stages retain their device selections. Compare trackers with the same model, block size and device. Look for `pitch_method`, median, P95 and missed deadlines in each report. Listen for differences in soft speech and phrase endings.

- **억양 넓히기** expands intervals above 120 Hz. Set it to 1× if speech sounds exaggerated.
- Low and high guards compress pitch excursions beyond their thresholds. At 2×, they halve the excess interval in semitones. For unmodified singing intervals, leave all three ratios at 1×.
- **숨·자음 유지** is on by default. It leaves gaps longer than 40 ms unpitched.

## RVC experiments

Lite shares these settings across RVC models and saves them locally when you start a benchmark or conversion, or close the app. Beatrice 2 hides both tabs.

### Speech controls

Under **발화 실험**, try one control at a time while repeating the same sentence. All three start at 0%. Return one to 0% to disable it or use **초기화** to turn off all three. Both trackers reuse existing audio, pitch and confidence data without an additional model or buffer.

| Control | Effect |
| --- | --- |
| 적응형 무성음 보존 | Uses level and high-frequency energy to avoid adding pitch to short breaths or consonants. |
| 말끝 자연화 | Fills fewer pitch gaps as the voice fades and relaxes low-pitch protection by up to 0.6 semitones. |
| 미세 억양 보존 | Accentuates small changes in stable pitch by up to 0.12 semitones. Reduce it if the voice wavers. |

### Streaming ContentVec

Change **발음 추출** (content extraction) before or during conversion. This leaves the pitch tracker unchanged. Lite can reuse ONNX speech features at 20 ms intervals.

| Mode | Computation |
| --- | --- |
| 기존 (original) | Recomputes the full window for every block. |
| 균형 (balanced) | Updates the recent window and refreshes the full window every four blocks. |
| 속도 (fast) | Recomputes the recent window and keeps reusing earlier features. |
| 음질 (quality) | Refreshes the full window every two blocks. |

After near-silence or an audio interruption, Lite clears the cache and analyzes the next onset with full context. Select **기존** if articulation changes or missed deadlines increase. Unsupported configurations use the original mode for the current session and retry your saved preference next time.

The CPU reuses the same ONNX session. For DirectML content extraction, enable **GPU 실험 준비 (추가 메모리 사용)** before starting. Lite prepares an extra short-window session before opening the microphone and frees it when conversion stops. The option starts off each time you open Lite. If GPU memory runs low or setup fails, leave it off and use the original mode.

## Run from source

GitHub's source archives omit the portable interpreter and audio DLL. Install 64-bit Python 3.11 for Windows with Tcl/Tk, then run these commands in PowerShell from the project directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_audio.py
.\.venv\Scripts\python.exe lite_app.py
```

`setup_audio.py` verifies the release ZIP and DLL against pinned SHA-256 values and installs only `audio/resonavi_audio.dll`. For offline setup, add `--archive .\Resonavi-Audio-0.1.0-preview.3-win-x64.zip`. Skip this step for PortAudio only.

## Local files and privacy

- The model list includes recent files and the `models/` directory. Lite opens external models in place. After adding a model or device, select **오디오 연결 → 새로고침**.
- Lite restores each engine's last model and block size, RVC device preferences and Beatrice speakers and favorites. The engines share audio devices, gain, pitch and noise settings. Lite keeps settings and conversion caches under `.cache/`.
- **결과 폴더** opens `reports/`. Reports include OS, CPU and GPU details, processing devices, timing and memory. They omit recordings, model names and paths, and audio device names. Lite does not upload them automatically.
- Share the original distribution ZIP. A used installation can contain personal settings and models. See [component notices](NOTICE.md) and [converter and shared model sources](converter/NOTICE.md) for attribution and redistribution terms.
