"""48 kHz mono input FX for both inference engines; never opens audio devices."""
import time
import numpy as np

from live_controls import Controls


class MicGate:
    """5 ms RMS windows, 3 dB hysteresis, 50 ms hold and 60 ms release."""
    hop = 240

    def __init__(self):
        self._ramp = np.arange(1, self.hop+1, dtype=np.float32) / self.hop
        self.hold = self.gain = 0

    def apply(self, x, db):
        if db <= -90:
            self.hold, self.gain = 0, 1.
            return x
        frames = x.reshape(-1, self.hop)
        powers = np.mean(frames*frames, axis=1)
        threshold = 10.**(db/10.)
        out = np.empty_like(frames)
        for i, power in enumerate(powers):
            if power >= threshold * (.5 if self.hold else 1.):
                self.hold = 10
                goal = 1.
            elif self.hold:
                self.hold -= 1
                goal = 1.
            else:
                goal = max(0., self.gain - 1./12.)
            if goal != self.gain:
                out[i] = frames[i]*(self.gain + (goal-self.gain)*self._ramp)
            elif goal:
                out[i] = frames[i]
            else:
                out[i].fill(0)
            self.gain = goal
        return out.reshape(-1)


class VoiceChain:
    def __init__(self, engine, *, rvc, denoise=False):
        self.engine = engine
        self.rvc = rvc
        self.noise = None
        self.gate = MicGate()
        self.last_pitch = None
        self.noise_ms = self.total_noise_ms = 0.
        self.blocks = 0
        if denoise:
            from lite_noise import NoiseReducer
            self.noise = NoiseReducer()

    @property
    def delay_ms(self):
        return self.noise.latency_samples / 48 if self.noise else 0.

    def close(self):
        try:
            if self.noise is not None:
                self.noise.close()
                self.noise = None
        finally:
            if self.engine is not None and (not self.rvc or getattr(self.engine, "is_sdk", False) is True):
                engine, self.engine = self.engine, None
                engine.close()

    def process(self, x, controls: Controls):
        if controls.input_db:
            x = np.clip(x * np.float32(10**(controls.input_db/20.)), -1., 1.)
        if self.noise is not None:
            begin = time.perf_counter()
            x = self.noise.process(x, controls.strength/100.)
            self.noise_ms = (time.perf_counter()-begin)*1000
            self.total_noise_ms += self.noise_ms
        self.blocks += 1
        x = self.gate.apply(x, controls.gate_db)
        if self.rvc:
            pitch = controls.pitch_settings()
            if pitch != self.last_pitch:
                self.engine.configure_pitch(**pitch)
                self.last_pitch = pitch
        y = self.engine.process(x, controls.pitch, controls.formant)
        if controls.output_db:
            y = y * np.float32(10**(controls.output_db/20.))
        return y

    def report(self, controls):
        return dict(noise="FastEnhancer Tiny" if self.noise else "off",
                    noise_strength_pct=controls.strength if self.noise else 0,
                    noise_delay_ms=round(self.delay_ms, 2),
                    noise_mean_ms=round(self.total_noise_ms/max(1, self.blocks), 3),
                    input_db=controls.input_db, gate_db=controls.gate_db,
                    pitch_settings=controls.pitch_settings() if self.rvc else None)
