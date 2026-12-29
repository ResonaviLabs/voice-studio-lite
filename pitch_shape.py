"""NumPy pitch controls shared with Voice Studio Community's infer/pitch_shape.py."""
import numpy as np


def fill_unvoiced(f0, max_gap=None):
    """Interpolate missing pitches, leaving runs longer than max_gap unvoiced.

    A missing limit fills every gap with the nearest available voiced contour.
    The input may be the stream's raw pitch history and is never edited.
    """
    f0 = np.asarray(f0)
    voiced = f0 > 0
    if voiced.all() or not voiced.any():
        return f0
    gaps = np.flatnonzero(~voiced)
    if max_gap is not None:
        edges = np.diff(np.r_[0, (~voiced).astype(np.int8), 0])
        lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        gaps = gaps[np.repeat(lengths, lengths) <= max_gap]
        if not gaps.size:
            return f0
    filled = f0.copy()
    filled[gaps] = np.interp(gaps, np.flatnonzero(voiced), f0[voiced])
    return filled


def shape_pitch(f0, low_knee_hz=120., low_ratio=1., high_knee_hz=260., high_ratio=1.,
                center_hz=120., expand=1.):
    """Expand rises above the center, then compress excursions past each knee.

    All ratios operate on semitone intervals before the RVC key shift. A guard
    ratio of two keeps half the excursion. Zero Hz remains unvoiced.
    """
    low_on = low_ratio > 1 and low_knee_hz > 0
    high_on = high_ratio > 1 and high_knee_hz > 0
    expand_on = expand != 1 and center_hz > 0
    if not (low_on or high_on or expand_on):
        return f0
    shaped = np.array(f0, dtype=np.float64, copy=True)
    if expand_on:
        up = shaped > center_hz
        shaped[up] = center_hz * np.exp2(np.log2(shaped[up] / center_hz) * expand)
    if low_on:
        low = (shaped > 0) & (shaped < low_knee_hz)
        shaped[low] = low_knee_hz * np.exp2(np.log2(shaped[low] / low_knee_hz) / low_ratio)
    if high_on:
        high = shaped > high_knee_hz
        shaped[high] = high_knee_hz * np.exp2(np.log2(shaped[high] / high_knee_hz) / high_ratio)
    return shaped
