"""Voice Studio's three F0 experiments on Lite's existing 10 ms pitch history."""
import numpy as np

from pitch_shape import shape_pitch

_HANN = np.hanning(160)


def _unit(x):
    return np.clip(x, 0., 1.)


def _context(x, left, right):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (left, right), mode="edge"), left + right + 1)


def _micro(raw, confidence):
    # Only recover fine deviations inside stable voiced regions. Reject a
    # window with missing pitch, weak evidence or a jump over 110 cents.
    cents = 1200 * np.log2(np.maximum(raw, 1.))
    w = _context(cents, 4, 4)
    good = _context((raw > 55) & (confidence >= .08), 4, 4).all(1)
    good &= np.abs(np.diff(w, axis=1)).max(1) < 110
    good[:4] = good[-4:] = False
    fast = (w[:, 3] + 2*w[:, 4] + w[:, 5]) * .25
    return np.where(good, np.clip(.42 * (fast - w.mean(1)), -12., 12.), 0.)


def natural_pitch(raw, pitch, confidence, audio, guards, uv, ending, micro):
    """Use existing samples only. Neither the raw contour nor audio is edited."""
    fade = None
    if uv or ending:
        # F0 is centred at 160 * frame_index. Align the energy windows to
        # these centres and keep the rightmost half-frame out of the analysis.
        frames = np.pad(audio, (80, 0), mode="edge")[:-80].reshape(len(raw), 160)
        db = 10 * np.log10(np.mean(frames * frames, axis=1) + 1.e-12)
        peak = _context(db, 10, 0).max(1)
        candidate = (raw <= 0) & (pitch > 0)
        protect = np.zeros_like(candidate)
        if uv and candidate.any():
            # Run the small FFT only for gaps the ordinary filler would voice.
            spec = np.abs(np.fft.rfft(frames[candidate] * _HANN, axis=1))**2
            bright = spec[:, 25:].sum(1) / (spec.sum(1) + 1.e-12)
            score = np.maximum(_unit((bright-.06)/.32), _unit((peak[candidate]-db[candidate]-8.)/18.))
            score = np.maximum(score, _unit((-db[candidate]-53.)/14.))
            score *= 1. - .32*_unit(confidence[candidate]/.12)
            protect[candidate] = score >= 1. - .7*uv
        if ending:
            ahead = _context(db, 0, 5)[:, 1:].max(1)
            fade = (_unit((peak-db-2.)/10.) * _unit((peak-ahead-3.)/10.)
                    * _unit((peak+64.)/12.))
            protect |= candidate & (fade >= 1. - .65*ending)
        if protect.any():
            pitch = pitch.copy()
            pitch[protect] = 0.

    if micro:
        pitch = pitch * np.exp2(micro * _micro(raw, confidence) / 1200.)
    shaped = shape_pitch(pitch, **guards)
    if ending and guards["low_ratio"] > 1 and fade.any():
        # Relax only the upward push of the low guard, by at most 60 cents.
        plain = shape_pitch(pitch, **{**guards, "low_ratio": 1.})
        relax = (shaped > plain) & (plain > 0) & (fade > 0)
        if relax.any():
            cents = 1200 * np.log2(shaped[relax]/plain[relax])
            shaped[relax] *= np.exp2(-np.minimum(cents, 60.) * ending * fade[relax]/1200.)
    return shaped
