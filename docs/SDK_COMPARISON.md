# Lite 0.4.0 Preview · RVC engine comparison

[한국어](SDK_COMPARISON.ko.md) · [Setup](../README.md) · [Resonavi Voice SDK Preview 1](https://github.com/ResonaviLabs/resonavi-voice/releases/tag/v0.1.0-preview.1)

On this RTX 5070 Ti, **SDK CUDA cut median processing time by 49% and worker RAM by 60% at 40 ms**. The virtual microphone still received audio in about 202 ms with either engine. Try the shorter SDK block if latency matters. Keep ONNX available for compatibility and compare a familiar recording before switching.

## Processing one block

Each adjacent pair used the same block length. The two 60 ms baselines are separate runs. The SDK supports several backends, including ONNX Runtime via DirectML. The CUDA comparison changes both the engine and the GPU backend.

| Engine | Block (ms) | Median (ms) | p95 (ms) | CPU | RAM (MiB) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| ONNX DirectML | 40 | 11.42 | 12.79 | 1.83% | 1,208 | 1,067 |
| SDK CUDA | 40 | 5.79 | 6.32 | 0.11% | 486 | 886 |
| ONNX CPU | 240 | 175.93 | 187.45 | 26.44% | 958 | — |
| SDK CPU | 240 | 92.96 | 106.20 | 17.71% | 749 | — |
| ONNX DirectML | 60 | 11.76 | 12.51 | 1.23% | 1,209 | 1,068 |
| SDK DirectML | 60 | 10.72 | 11.35 | 0.27% | 1,246 | 1,085 |
| ONNX DirectML | 60 | 11.88 | 12.88 | 1.21% | 1,217 | 1,068 |
| SDK DirectX 12 | 60 | 27.25 | 28.16 | 0.09% | 177 | 678 |

No measured block exceeded its processing budget. Native SDK CPU reduced median time by 47%. SDK DirectX 12 used the least RAM and took over twice as long as ONNX DirectML on this GPU.

- Windows x64, Core i5-12600K, RTX 5070 Ti. One 48 kHz RVC v2 F0 voice, speaker 0, cached ONNX export and its source checkpoint. Both used RMVPE, original content features, neutral pitch and formant, −3 dB output and no noise reduction. CUDA used shared GPU buffers. Lite kept its normal engine-specific context and fades.
- Each pair ran in A/B/B/A order with fresh workers, eight warm-up blocks, reset, then the same 9.6 s mono recording at real-time pace. The pooled sample counts per engine were 480, 320 and 80 at 40, 60 and 240 ms. Processing covers the conversion and effects chain. It excludes model loading, first export, warm-up, device I/O and queue waits.
- CPU is the worker's share of total logical CPU capacity. RAM and VRAM are the mean of the two per-run medians for working set and dedicated GPU memory. They exclude the UI. These are steady-state measurements. Peak and shared GPU memory can differ.

## Delay to the virtual microphone

| Series | Engine and block (ms) | Run 1 (ms) | Run 2 (ms) | Mean of medians (ms) |
|---|---|---:|---:|---:|
| A | VB-CABLE | 65.1 | 78.1 | 71.6 |
| A | ONNX DirectML 40 | 205.7 | 199.1 | 202.4 |
| A | SDK CUDA 40 | 197.6 | 206.6 | 202.1 |
| A | ONNX DirectML 60 | 231.6 | 219.1 | 225.4 |
| A | SDK DirectX 12 60 | 253.9 | 246.4 | 250.2 |
| B | ONNX DirectML 60 | 217.9 | 222.7 | 220.3 |
| B | SDK DirectML 60 | 226.2 | 235.6 | 230.9 |
| B | SDK CUDA 40 | 212.3 | 214.7 | 213.5 |
| B | SDK CUDA 20 | 180.5 | 188.1 | 184.3 |

Series A shows why a faster worker need not reduce audible delay. The order of the two 40 ms results reversed on the second run. Buffering and device timing matter. In series B, reducing CUDA blocks from 40 to 20 ms saved about 29 ms but increased the busiest GPU engine's utilization from 12% to 24%.

Each series ran in both orders. We fed low-level synthetic markers on a 10 ms clock into Lite's audio loop and measured receipt at the actual WASAPI VB-CABLE capture endpoint at 48 kHz. The test includes input packet accumulation, inference, output queues and cable transport. It excludes physical microphone capture, voice chat and networking. All 288 markers were detected in 18 runs, with no reported drops or underruns. Direct cable timing gives context only. Its output schedule differs from Lite's.

## What changed in the recording?

At 40 ms, SDK CUDA and ONNX DirectML produced similar loudness and timing but distinct waveforms. Each engine reproduced its own samples exactly across both runs.

- After aligning the amplitude envelopes by 8 ms, correlation was 0.993. Overall RMS changed by −0.012 dB and 3–6.5 kHz energy by −1.33 dB on CUDA. The alignment offset describes these files only.
- We estimated pitch again on the first pair of converted outputs using CPU RMVPE. Active windows were 40 ms long with a 10 ms hop, within 40 dB of each signal's strongest window. Median absolute difference was 0.11 semitones across 483 jointly voiced frames. The 95th percentile reached 12.06 semitones. Voicing decisions differed on 4.7% of 593 active frames.
- In 53 frames with an 11–13 semitone difference, ONNX was closer to the pitch estimate of the aligned input in 49. Even with a salience threshold of 0.5 on both outputs, 24 of 337 frames were about an octave apart. The estimates can themselves make octave errors. These overlapping frames do not represent independent words or a listening score.
- A separate one-pass check of SDK CUDA at 20 ms against the 40 ms ONNX reference gave 0.990 envelope correlation and −2.41 dB in the 3–6.5 kHz band. Try 40 ms first if consonants sound softer.

This is one recording, one voice model and one machine. A longer streaming test, listening comparisons across several voices and hardware checks on Intel and AMD GPUs are still needed before considering a change to the default. The recording and speaker weights remain private.
