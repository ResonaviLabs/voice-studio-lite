# Voice Studio Lite 0.5.0-preview

[한국어](OUTPUT.ko.md) · [Per-run data](OUTPUT.csv) · [Setup](../README.md)

These measurements used Lite 0.5.0 with Resonavi Audio Preview 2 and the Voice Preview 1 inference DLL. Lite 0.5.1 includes a newer audio library.

With Resonavi Audio, median latency to the virtual microphone in the normal trials fell by 13.3 ms in 40 ms mode and 23.6 ms in 50 ms mode. Under stress, underrun warnings totaled 38 on the legacy path and 0 on the new path. Dips inside the received marker cores totaled 9 ms and 0 ms respectively.

## Virtual microphone measurements

Times are in ms. CPU and GPU figures are percentages. The deficit columns show output queue underrun events and total missing time. The last column sums received signal dips lasting at least 3 ms in the marker cores.

| Load | Block | Output | Matched | Median | p95 | Work median | CPU | GPU | RAM MiB | Underruns | Deficit ms | Dips ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 40 | PortAudio | 32/32 | 210.0 | 213.9 | 5.44 | 0.283 | 12.12 | 498.2 | 0 | 0.00 | 0 |
| Normal | 40 | New | 32/32 | 196.7 | 201.8 | 5.44 | 0.180 | 12.15 | 497.6 | 0 | 0.00 | 0 |
| Normal | 50 | PortAudio | 32/32 | 305.0 | 311.1 | 5.48 | 0.289 | 9.78 | 498.4 | 0 | 0.00 | 0 |
| Normal | 50 | New | 32/32 | 281.4 | 291.2 | 5.54 | 0.192 | 9.81 | 497.8 | 0 | 0.00 | 0 |
| Stress | 40 | PortAudio | 32/32 | 212.0 | 221.6 | 5.34 | 0.307 | 12.11 | 498.3 | 13 | 48.65 | 9 |
| Stress | 40 | New | 32/32 | 193.3 | 204.2 | 5.51 | 0.210 | 12.15 | 497.4 | 0 | 0.00 | 0 |
| Stress | 50 | PortAudio | 32/32 | 305.6 | 313.6 | 5.49 | 0.259 | 9.78 | 498.2 | 25 | 33.08 | 0 |
| Stress | 50 | New | 32/32 | 293.1 | 307.2 | 5.61 | 0.241 | 9.83 | 497.7 | 0 | 0.00 | 0 |

## Method

- Windows x64, Core i5-12600K, RTX 5070 Ti, the same 48 kHz RVC v2 model, Voice SDK shared CUDA buffers and RMVPE. Denoising and monitoring were off. Block / lookahead settings were 40 / 40 ms and 50 / 120 ms. Compare legacy PortAudio / WASAPI shared output with Resonavi Audio within each mode.
- The test used the Lite conversion worker and production output path. Synthetic 10 ms packets replaced the microphone. A receiver matched signal envelopes on the 48 kHz stereo VB-CABLE capture endpoint. Transmitted peaks were capped at 0.0004. Results include input accumulation, inference, playback and virtual cable time. Physical microphones, chat clients and network transport were outside this test.
- Two runs per condition reversed output order. Each sent 16 markers in 9.6 seconds followed by 1.2 seconds of tail processing. Stress trials requested 16, 20 and 24 ms delays in rotation before inference on each marker's midpoint block. Work medians exclude injected delays.
- Median and p95 pool detected markers across runs. Resource figures are medians of per-run readings. CPU is the sender share of logical processors, GPU the busiest sender WDDM engine, RAM its working set. The receiver and UI are excluded.
- Exclude 45 ms at each end of each marker. Count dips when 1 ms RMS stays at least 20 dB below the core median for at least 3 ms. Gaps near edges or between markers can go undetected. Longer sessions, speech and other devices need separate tests.

Lite legacy warnings include PortAudio underflow flags. Missing time counts only frames unavailable in the software queue. Trials used the optional Voice SDK. The default ONNX inference path was outside this comparison.

The first 50 ms trial of the new output timed out while saving the receiver log. We excluded that incomplete capture and repeated it with a longer log-save timeout. Audio settings stayed the same.
