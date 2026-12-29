"""Rolling RVC v2 feature reuse with the unmodified common-v1 ONNX model.

Lite has a much shorter history than desktop. Cache the encoder's final
20 ms frames, not the internal transformer K/V (not ONNX outputs). Refresh
the new speech, SOLA region and a margin on the left. Time axes are 10 ms.
"""
from collections import deque

import numpy as np
from live_controls import CONTENT_PROFILES as PROFILES


class ContentCache:
    def __init__(self, window, step, tail, economy):
        self.window = window
        self.step = step
        self.phases = 1 + step % 2
        self.shift = step * self.phases // 2
        # The Lite UI uses 20 ms-aligned blocks. Keep both grids for other
        # hosts with 10 ms-aligned odd hops, including a frame for the FIR.
        short = max(step * self.phases + 4, tail + (5 if economy else 8))
        self.short = short + short % 2
        self.enabled = self.short < window
        self.error = "" if self.enabled else "분석 구간이 짧아서 기존 방식을 사용해요."
        self.requested = self.active = "original"
        self._states = deque(maxlen=self.phases)
        self.clear()

    def clear(self):
        """Invalidate all computed frames, retaining the user's selection."""
        self._states.clear()
        self._age = 0
        self._quiet = True

    def status(self):
        return dict(available=self.enabled, enabled_profiles=list(PROFILES) if self.enabled else ["original"],
                    active=self.active, requested=self.requested, error=self.error)

    def request(self, name):
        if name not in PROFILES or (not self.enabled and name != "original"):
            raise ValueError("현재 사용할 수 없는 발음 추출 방식이에요.")
        self.requested = name

    def _disable(self):
        self.clear()
        self.enabled = False
        self.active = self.requested = "original"
        self.error = "짧은 발음 분석에 실패해 기존 방식으로 돌아왔어요."

    def _ready(self, runner):
        ready = getattr(runner, "content_ready", None)
        if ready is None:
            return True
        try:
            return ready(self.short)
        except Exception:
            self._disable()
            return False

    def extract(self, audio, runner, full):
        if self.requested != self.active:
            if self.requested == "original" or self._ready(runner):
                self.active = self.requested
                self.clear()
        if self.active == "original":
            return full("hubert", audio=audio)
        # Low room noise can keep a rolling cache alive through a long pause.
        # Analyze the full signal both in quiet and on the next onset. Never
        # zero or gate the input here, including whispered speech.
        recent = audio[0, -max(3200, self.step * 160):]
        quiet = np.dot(recent, recent) <= recent.size * 1e-6
        if quiet or self._quiet:
            self.clear()
        self._quiet = quiet
        # One new full window per grid every two or four grid cycles.
        period = {"balanced": 4, "quality": 2, "fast": 0}[self.active]
        refresh = len(self._states) < self.phases or (period and (self._age // self.phases) % period == 0)
        self._age += 1
        if refresh:
            features = full("hubert", audio=audio)
        else:
            try:
                short = getattr(runner, "short_content", None)
                suffix = audio[:, -self.short * 160:]
                updated = short(suffix) if short else full("hubert", audio=suffix)
                count = self.short // 2 - 1
                if updated.shape != (1, count, 768) or not np.isfinite(updated).all():
                    raise FloatingPointError("Unexpected short ContentVec output")
                prefix = (self.window - self.short) // 2
                old = self._states[0][:, self.shift:self.shift + prefix, :]
                features = np.concatenate((old, updated), axis=1)
                if features.shape != (1, self.window // 2 - 1, 768):
                    raise ValueError("Discontinuous ContentVec timeline")
            except Exception:
                self._disable()
                return full("hubert", audio=audio)
        self._states.append(features)
        return features

