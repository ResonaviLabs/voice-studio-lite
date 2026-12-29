"""FastEnhancer Tiny input stage, adapted from Voice Studio Community.

One worker owns an instance. At 48 kHz the model has 512 samples of overlap
delay. Emitting the previous hop adds 512 more and accommodates any block size.
Strength zero retains this delay so changing the blend never shifts the audio.
"""
from pathlib import Path
import hashlib

import numpy as np


MODEL = Path(__file__).resolve().parent / "assets/denoise/fastenhancer/fastenhancer_t.onnx"
SHA256 = "1993a3f58ae95d959123b3d28779c2800e0f016d6f4e1177f1213144f301b89c"
_HOP = 512
_FADE = 480  # 10 ms across calls, even for very small input blocks


class NoiseReducer:
    sample_rate = 48000
    latency_samples = 2 * _HOP

    def __init__(self):
        import onnxruntime as ort

        data = MODEL.read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("FastEnhancer Tiny 모델 검증 실패. 배포 파일을 다시 압축 해제하세요.")
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        self._states = {i.name: i.shape for i in self._session.get_inputs() if i.name.startswith("cache_in_")}
        self._outputs = ["wav_out", *(name.replace("_in_", "_out_") for name in self._states)]
        self.reset()
        self._run_hop()  # warm up before opening audio
        self.reset()

    def reset(self):
        """Clear partial input, queued output, model state, and blend history."""
        if self._session is None:
            raise RuntimeError("FastEnhancer Tiny가 종료되었습니다.")
        self._feed = {name: np.zeros(shape, np.float32) for name, shape in self._states.items()}
        self._feed["wav_in"] = np.zeros((1, _HOP), np.float32)
        self._previous = np.zeros(_HOP, np.float32)
        self._position = 0
        self._dry = np.zeros(self.latency_samples, np.float32)
        self._target = None
        self._ramp = np.empty(0, np.float32)

    def _run_hop(self):
        result = self._session.run(self._outputs, self._feed)
        self._previous = result[0][0]
        if not np.isfinite(self._previous).all():
            raise RuntimeError("FastEnhancer Tiny 출력이 올바르지 않습니다.")
        self._feed.update(zip(self._states, result[1:]))

    def process(self, pcm: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Return as many mono float32 samples as supplied. Keep state between calls."""
        if self._session is None:
            raise RuntimeError("FastEnhancer Tiny가 종료되었습니다.")
        if isinstance(strength, (bool, np.bool_)) or not isinstance(
            strength, (float, int, np.floating, np.integer)
        ) or not 0 <= strength <= 1:
            raise ValueError("잡음 제거 강도는 0부터 1까지 설정할 수 있습니다.")
        pcm = np.asarray(pcm, np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("잡음 제거에는 유한한 값의 48 kHz 모노 입력이 필요합니다.")
        if not pcm.size:
            return pcm.copy()

        # Fill the next model input as the previous output is consumed. No
        # per-callback padding and no growth of either queue during a long run.
        wet = np.empty_like(pcm)
        samples = np.clip(pcm, -1., 1.)
        start = 0
        while start < len(samples):
            pos = self._position
            count = min(_HOP - pos, len(samples) - start)
            self._feed["wav_in"][0, pos:pos + count] = samples[start:start + count]
            wet[start:start + count] = self._previous[pos:pos + count]
            start += count
            self._position += count
            if self._position == _HOP:
                self._run_hop()
                self._position = 0

        level = float(strength)
        if self._target is None:
            self._target = level
        if level != self._target:
            self._ramp = np.linspace(self._last, level, _FADE + 1, dtype=np.float32)[1:]
            self._target = level
        if level == 1 and not self._ramp.size and pcm.size >= self.latency_samples:
            self._dry[:] = pcm[-self.latency_samples:]
            self._last = level
            return wet
        history = np.concatenate((self._dry, pcm))
        self._dry[:] = history[-self.latency_samples:]
        dry = history[:pcm.size]
        mix = np.float32(level)
        if self._ramp.size:
            n = min(self._ramp.size, pcm.size)
            mix = np.full(pcm.size, level, np.float32)
            mix[:n] = self._ramp[:n]
            self._ramp = self._ramp[n:]
            self._last = float(mix[-1])
        else:
            self._last = level
        return dry * (1 - mix) + wet * mix

    def close(self):
        self._session = None
        self._feed.clear()
