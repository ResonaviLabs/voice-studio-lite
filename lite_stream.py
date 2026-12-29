"""Fixed-block, device-independent RVC streaming for the mobile split ONNX models.

The runner accepts (stage, feeds) and returns the first model output. Input and
output PCM are mono at 48 kHz. All time dimensions below use 10 ms frames.
"""
from math import ceil, isfinite

import numpy as np

from pitch_shape import fill_unvoiced, shape_pitch
from lite_content import ContentCache
from lite_natural import natural_pitch


_HOP = 480
_CENTS = np.pad(20 * np.arange(360) + 1997.3794084376191, 4)
_MEL_LOW, _MEL_HIGH = np.log1p(np.array([50., 1100.]) / 700.)
_MAX_FORMANT = 2.
_DEC_CONTEXT = 10
_ECONOMY_CONTEXT = 8  # Decoder frames of left context, measured at its native rate.
_SEARCH = 1


def _lowpass(cutoff, offsets, radius):
    """Windowed sinc at arbitrary fractional offsets, normalised for unity DC."""
    window = np.i0(7.5 * np.sqrt(np.maximum(0., 1 - (offsets / radius) ** 2)))
    taps = np.sinc(cutoff * offsets) * window
    return (taps / taps.sum(axis=-1, keepdims=True)).astype(np.float32)


_DECIMATE = _lowpass(.95 / 3, np.arange(-60, 61), 60)


class _Restore48:
    """One resampling pass for both native decoder rate and formant shift."""

    def __init__(self, hop, frames):
        self.hop = hop
        self.length = frames * _HOP
        if hop == _HOP:
            return
        # Every 10 ms repeats the same fractional delays. Cache only one
        # frame's filter bank and apply it to every frame in the tail.
        cutoff = .95 * min(1., _HOP / hop)
        self.radius = ceil(14 / cutoff)
        index, phase = divmod(np.arange(_HOP) * hop, _HOP)
        self.indices = np.arange(-frames, 0)[:, None] * hop + index
        offsets = np.arange(-self.radius, self.radius + 1) - phase[:, None] / _HOP
        self.taps = _lowpass(cutoff, offsets, self.radius)

    def __call__(self, pcm):
        if self.hop == _HOP:
            return pcm[-self.length:].copy()
        padded = np.pad(pcm, self.radius)
        windows = np.lib.stride_tricks.sliding_window_view(padded, self.taps.shape[1])
        return np.einsum("ijk,jk->ij", windows[self.indices], self.taps).reshape(-1)


def _decode_pitch(salience):
    """RMVPE local nine-bin centroid in cents, with 0 Hz for unvoiced frames."""
    peak = salience.argmax(1)
    idx = peak[:, None] + np.arange(9)
    weights = np.take_along_axis(np.pad(salience, ((0, 0), (4, 4))), idx, 1)
    cents = (weights * _CENTS[idx]).sum(1) / np.maximum(weights.sum(1), 1e-8)
    return np.where(weights[:, 4] > .03, 10 * np.exp2(cents / 1200), 0.)


def _fill_pitch(f0, unvoiced_keep=True):
    """Lite normally bridges only tracker gaps of at most 40 ms."""
    return fill_unvoiced(f0, max_gap=4 if unvoiced_keep else None)


def _sola_offset(head, previous):
    """Normalised cross-correlation, testing all shifts through the next 10 ms."""
    n = previous.size
    area = head[:n + _SEARCH * _HOP]
    energy = np.cumsum(np.r_[0., area * area], dtype=np.float64)
    score = np.correlate(area, previous, "valid") / np.sqrt(energy[n:] - energy[:-n] + 1e-8)
    return int(score.argmax())


def _rms(pcm):
    power = np.mean(pcm.reshape(-1, _HOP) ** 2, axis=1, dtype=np.float64)
    return np.sqrt(np.convolve(np.pad(power, 2), np.full(4, .25), "valid"))


def _frames(ms):
    if ms < 0 or ms % 10:
        raise ValueError("Durations must be nonnegative multiples of 10 ms")
    return int(ms // 10)


class LiteStream:
    """One instance per stream. Call reset after a discontinuity or calibration.

    Pitch and formant are semitones. The extra audio held for alignment is
    fade_ms to fade_ms + 10 ms (zero with fade disabled). Context is historical.
    Economy mode requires a dynamic CPU decoder. Other feeds stay fixed.
    """

    def __init__(self, run, rate=48000, block_ms=240, context_ms=320, fade_ms=30, seed=0,
                 economy=False, pitch_method="rmvpe", decoder_context=None):
        if rate not in (32000, 48000):
            raise ValueError("Expected a 32 kHz or 48 kHz split RVC model")
        if pitch_method not in ("rmvpe", "astraf0"):
            raise ValueError("Unknown pitch tracker")
        self.pitch_method = pitch_method
        self.run = run
        self.economy = bool(economy)
        self.skip_silence = False
        self.rate = int(rate)
        self._hop = self.rate // 100
        self._seed = seed
        self._block = _frames(block_ms)
        fade = _frames(fade_ms)
        if self._block < 2 or fade > self._block:
            raise ValueError("Require block_ms >= 20 and fade_ms <= block_ms")
        self.block_samples = self._block * _HOP
        self._tail = self._block + fade + (_SEARCH if fade else 0)
        window = max(4, _frames(context_ms) + self._tail)
        self.window_frames = window + window % 2  # HuBERT's stride is 20 ms
        self.content = ContentCache(self.window_frames, self._block, self._tail, self.economy)
        # RMVPE adds a centred STFT frame, then pads to a multiple of 32.
        self.pitch_frames = min(self.window_frames, ceil((self._block + 5) / 32) * 32 - 1)
        self.decoder_frames = ceil((self._tail + _DEC_CONTEXT) * 2 ** (_MAX_FORMANT / 12))
        # Keep the original excitation window even for shorter decodes. Its
        # length determines the RNG state seen by the NEXT encoder block.
        if decoder_context is not None and (type(decoder_context) is not int or
                                             not 1 <= decoder_context <= _ECONOMY_CONTEXT):
            raise ValueError("Expected 1 to 8 decoder context frames")
        self.decoder_context = decoder_context
        self._max_source_hop = round(self._hop * 2 ** (_MAX_FORMANT / 12))
        self._fade_in = np.sin(np.linspace(0, np.pi / 2, fade * _HOP)) ** 2
        self._fade_in = self._fade_in.astype(np.float32)
        self._restore = None
        # An unconfigured stream retains the original Lite breath handling.
        self.configure_pitch(unvoiced_keep=True)
        self.reset()

    def configure_pitch(self, *, intonation_ratio=1., low_pitch_knee=120., low_pitch_ratio=1.,
                        high_pitch_knee=260., high_pitch_ratio=1., unvoiced_keep=False,
                        uv=0., ending=0., micro=0.):
        """Replace the live pitch controls together, retaining the raw F0 cache.

        Community's unvoiced_keep switch preserves rests longer than 40 ms
        when enabled and fills all available gaps when disabled.
        """
        if not (1 <= intonation_ratio <= 1.5 and 80 <= low_pitch_knee <= 200
                and 180 <= high_pitch_knee <= 450 and 1 <= low_pitch_ratio <= 4
                and 1 <= high_pitch_ratio <= 4 and all(0 <= v <= 100 for v in (uv, ending, micro))):
            raise ValueError("Pitch control outside its supported range")
        self._pitch_controls = (bool(unvoiced_keep), dict(
            low_knee_hz=low_pitch_knee, low_ratio=low_pitch_ratio,
            high_knee_hz=high_pitch_knee, high_ratio=high_pitch_ratio, expand=intonation_ratio),
            (uv / 100., ending / 100., micro / 100.) if uv or ending or micro else None)

    def prepare_content_gpu(self, enabled):
        """Called once by the worker before opening a microphone."""
        if not self.content.enabled or self.run.routes["hubert"] is None:
            return
        if not enabled:
            self.content.enabled = False
            self.content.error = "변환을 멈추고 GPU 실험 준비를 켜세요."
            return
        try:
            self.run.prepare_short(self.content.short)
        except Exception:
            self.content.enabled = False
            self.content.error = "GPU 실험 준비에 실패해 기존 방식으로 시작해요."

    def set_content_profile(self, profile):
        self.content.request(profile)

    def content_status(self):
        return self.content.status()

    def reset(self):
        self.content.clear()
        self._history = np.zeros(self.window_frames * _HOP, np.float32)
        self._f0 = np.zeros(self.window_frames, np.float64)
        self._confidence = np.zeros(self.window_frames, np.float32)
        self._rng = np.random.default_rng(self._seed)
        self._phase = 0.
        self._previous = None
        self.last_offset = 0
        self.skipped_last = False
        self._primed_for_idle = False

    def _infer(self, stage, **feeds):
        out = np.asarray(self.run(stage, feeds), dtype=np.float32)
        if not np.isfinite(out).all():
            raise FloatingPointError(f"{stage} produced non-finite audio or features")
        return out

    def extract_pitch(self, x16, *, skip=0, with_confidence=False):
        """Raw, unshifted Hz. Both estimators see the same rolling 16 kHz window."""
        k = self.pitch_frames
        if x16.shape != (1, k * 160):
            raise ValueError("Unexpected pitch input length")
        if self.pitch_method == "astraf0":
            from lite_astra import magnitude, decode
            output = self._infer("astraf0", magnitude=magnitude(x16))
            pitch = decode(output, k)[skip:]
            return (pitch, output[0, skip:k, 1]) if with_confidence else pitch
        salience = self._infer("rmvpe", audio=x16)
        if salience.ndim != 3 or salience.shape[0] != 1 or salience.shape[1] < k or salience.shape[2] != 360:
            raise ValueError("Expected RMVPE salience [1, frames, 360]")
        bins = salience[0, skip:k]
        pitch = _decode_pitch(bins)
        return (pitch, bins.max(1)) if with_confidence else pitch

    def _analyze(self, key):
        # Downsample the whole window so the FIR sees both sides of block seams.
        x16 = np.convolve(self._history, _DECIMATE, "same")[::3].copy()[None, :]
        features = self.content.extract(x16, self.run, self._infer)
        t = self.window_frames
        if features.ndim != 3 or features.shape[0] != 1 or not features.shape[1] or features.shape[2] != 768:
            raise ValueError("Expected HuBERT features [1, frames, 768]")
        indices = np.minimum(np.arange(t) // 2, features.shape[1] - 1)
        phone = np.take(features, indices, axis=1)
        k = self.pitch_frames
        skip = 3 if k < t else 0
        raw, confidence = self.extract_pitch(x16[:, -k * 160:], skip=skip, with_confidence=True)
        # Reuse older raw (unshifted) pitch. The first three local estimates
        # lack history, and the extra STFT frame lacks right context.
        self._f0[:-self._block] = self._f0[self._block:]
        self._f0[t - k + skip:] = raw
        self._confidence[:-self._block] = self._confidence[self._block:]
        self._confidence[t - k + skip:] = confidence
        keep, shape, experiments = self._pitch_controls
        # Always recompute from raw history. Changing a guard, pitch or formant
        # never applies the previous block's transformation a second time.
        filled = _fill_pitch(self._f0, keep)
        if experiments is None:
            hz = shape_pitch(filled, **shape) * key
        else:
            hz = natural_pitch(self._f0, filled, self._confidence, x16[0], shape, *experiments) * key
        mel = (np.log1p(hz / 700) - _MEL_LOW) * 254 / (_MEL_HIGH - _MEL_LOW) + 1
        pitch = np.clip(np.rint(mel), 1, 255).astype(np.int64)[None, :]
        noise = self._rng.standard_normal((1, 192, t), dtype=np.float32)
        z = self._infer("enc", phone=phone, pitch=pitch, noise=noise)
        if z.shape != (1, 192, t):
            raise ValueError("Expected RVC encoder output [1, 192, frames]")
        return z, hz

    def _decode(self, z, hz, source_hop):
        # Anchor interpolation at the newest sample. Even when the user moves
        # the formant slider, decoder shapes stay fixed for GPU sessions.
        d = self.decoder_frames
        pos = self.window_frames + (np.arange(-d, 0) + .5) * self._hop / source_hop
        loc = np.clip(pos - .5, 0, self.window_frames - 1)
        lo = loc.astype(np.intp)
        hi = np.minimum(lo + 1, self.window_frames - 1)
        w = (loc - lo).astype(np.float32)
        latent = z[..., lo] * (1 - w) + z[..., hi] * w
        latent[..., pos < 0] = 0
        f0 = np.repeat(np.where(pos < 0, 0., hz[pos.clip(min=0).astype(np.intp)]), self._hop)
        # Carry cycles at the start of the emitted tail, independent of how
        # much decoder context the current formant setting uses.
        phase = np.cumsum(f0 / self.rate)
        start = phase.size - self._tail * source_hop
        phase += self._phase - phase[start - 1]
        self._phase = phase[start + self._block * source_hop - 1] % 1.
        voiced = f0 > 0
        noise = self._rng.standard_normal(f0.size, dtype=np.float32)
        sine = .1 * np.sin(2 * np.pi * phase) * voiced + noise * np.where(voiced, .003, .1 / 3)
        if self.economy or self.decoder_context is not None:
            # DirectML needs one fixed length at every formant setting.
            # Economy uses the dynamic CPU session, so it can trim further.
            limit = source_hop if self.economy else self._max_source_hop
            d = (self._tail * limit + self._hop - 1) // self._hop
            d += self.decoder_context or _ECONOMY_CONTEXT
            latent = latent[..., -d:]
            sine = sine[-d * self._hop:]
        audio = self._infer("dec", z=np.ascontiguousarray(latent),
                            sine=sine.astype(np.float32)[None, :, None])
        if audio.shape != (1, 1, d * self._hop):
            raise ValueError("Decoder length disagrees with the model sample rate")
        if self._restore is None or self._restore.hop != source_hop:
            self._restore = _Restore48(source_hop, self._tail)
        return self._restore(audio[0, 0])

    def process(self, x, pitch=0., formant=0.):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (self.block_samples,):
            raise ValueError(f"Expected {self.block_samples} mono samples at 48 kHz")
        if not isfinite(pitch) or not -48 <= pitch <= 48 or not -_MAX_FORMANT <= formant <= _MAX_FORMANT:
            raise ValueError("Pitch must be within ±48 and formant within ±2 semitones")
        b = self.block_samples
        # Only the part of history that survives this step is still audible.
        # Always process one real block after enabling or restarting to prime
        # playback. A single nonzero sample wakes the model immediately.
        if (self.skip_silence and self._primed_for_idle and not x.any()
                and not self._history[b:].any()
                and (self._previous is None or not self._previous.any())):
            if not self.skipped_last:
                self.reset()
                self._primed_for_idle = True
                self.skipped_last = True
            return np.zeros(b, np.float32)
        self.skipped_last = False
        self._history[:-b] = self._history[b:]
        self._history[-b:] = np.where(np.isfinite(x), np.clip(x, -1., 1.), 0.)
        source_hop = round(self._hop * 2 ** (formant / 12))
        z, hz = self._analyze(2 ** (pitch / 12) * self._hop / source_hop)
        y = self._decode(z, hz, source_hop)
        # Match the input's 40 ms loudness envelope before crossfading so
        # both sides of the seam retain their respective gains.
        gains = _rms(self._history[-y.size:]) / np.maximum(_rms(y), .001)
        y *= np.interp(np.arange(y.size), np.arange(gains.size) * _HOP, np.minimum(gains, 8))
        n = self._fade_in.size
        if self._previous is not None:
            self.last_offset = _sola_offset(y, self._previous)
            y = y[self.last_offset:]
            y[:n] = y[:n] * self._fade_in + self._previous * (1 - self._fade_in)
        if n:
            self._previous = y[b:b + n].copy()
        self._primed_for_idle = self.skip_silence
        return np.clip(y[:b], -1., 1.)
