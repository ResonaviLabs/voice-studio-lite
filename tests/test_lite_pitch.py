"""Pitch guard and breath handling regression tests using synthetic F0."""
import unittest
from unittest.mock import patch

import numpy as np

from lite_stream import LiteStream
from pitch_shape import fill_unvoiced, shape_pitch


def _run(name, feeds):
    if name == "hubert":
        return np.ones((1, 29, 768), np.float32)
    if name == "rmvpe":
        return np.zeros((1, 32, 360), np.float32)
    if name == "enc":
        return feeds["noise"]
    if name == "dec":
        return feeds["sine"].transpose(0, 2, 1)
    raise AssertionError(name)


class TestPitch(unittest.TestCase):
    def test_guards_in_semitones(self):
        f0 = np.array([0., 60., 120., 180., 240., 480.])
        original = f0.copy()
        self.assertIs(shape_pitch(f0), f0)
        shaped = shape_pitch(f0, low_ratio=2, high_knee_hz=240, high_ratio=4)
        np.testing.assert_allclose(shaped, [0, 120 / np.sqrt(2), 120, 180, 240, 240 * 2 ** .25])
        np.testing.assert_array_equal(f0, original)

    def test_intonation_expands_only_rises_before_guard(self):
        f0 = np.array([0., 95., 120., 180., 240., 480.])
        shaped = shape_pitch(f0, high_knee_hz=240, high_ratio=2, expand=1.5)
        np.testing.assert_allclose(shaped, [0, 95, 120, 180 * np.sqrt(1.5), 240 * 2 ** .25, 480])

    def test_gap_limit_including_boundary_runs(self):
        f0 = np.array([0., 100, 0, 0, 0, 0, 150, 0, 0, 0, 0, 0, 210, 0])
        original = f0.copy()
        kept = fill_unvoiced(f0, 4)
        np.testing.assert_allclose(kept, [100, 100, 110, 120, 130, 140, 150, 0, 0, 0, 0, 0, 210, 210])
        filled = fill_unvoiced(f0)
        np.testing.assert_allclose(filled[7:12], [160, 170, 180, 190, 200])
        np.testing.assert_array_equal(f0, original)
        self.assertFalse(fill_unvoiced(np.zeros(6)).any())

    def test_live_guards_reuse_unshaped_history_and_apply_before_key(self):
        stream = LiteStream(_run)
        stream.configure_pitch(intonation_ratio=1.5, unvoiced_keep=True)
        with patch("lite_stream._decode_pitch", return_value=np.full(28, 240.)):
            _, first = stream._analyze(2.)
        np.testing.assert_allclose(first[-28:], 2 * 120 * 2 ** 1.5)
        stream.configure_pitch(low_pitch_ratio=2, high_pitch_knee=180,
                               high_pitch_ratio=2, unvoiced_keep=True)
        with patch("lite_stream._decode_pitch", return_value=np.full(28, 60.)):
            _, second = stream._analyze(.5)
        # 24 retained frames are re-shaped from 240 Hz, independent of the
        # first block's expansion and key shift. The newest 28 have 60 Hz.
        np.testing.assert_allclose(second[8:32], .5 * np.sqrt(180 * 240))
        np.testing.assert_allclose(second[32:], .5 * np.sqrt(60 * 120))
        np.testing.assert_allclose(stream._f0[8:32], 240)
        np.testing.assert_allclose(stream._f0[32:], 60)

    def test_lite_default_and_community_switch(self):
        stream = LiteStream(_run)
        contour = np.full(28, 155.)
        contour[8:13] = 0.
        x = np.full(stream.block_samples, .1, np.float32)
        with patch("lite_stream._decode_pitch", return_value=contour):
            default = stream.process(x)
            stream.configure_pitch(unvoiced_keep=True)
            stream.reset()
            np.testing.assert_array_equal(default, stream.process(x))
            stream.configure_pitch(unvoiced_keep=False)
            stream.reset()
            filled = stream.process(x)
            self.assertFalse(np.array_equal(filled, default))
            self.assertTrue(np.isfinite(filled).all())

    def test_community_limits(self):
        stream = LiteStream(_run)
        stream.configure_pitch(intonation_ratio=1.5, low_pitch_ratio=4, high_pitch_ratio=4,
                               low_pitch_knee=80, high_pitch_knee=450)
        for key, invalid in (("intonation_ratio", 1.51), ("low_pitch_ratio", 0.9),
                             ("low_pitch_knee", 79), ("high_pitch_ratio", np.nan),
                             ("high_pitch_knee", 451)):
            with self.subTest(name=key), self.assertRaises(ValueError):
                stream.configure_pitch(**{key: invalid})


if __name__ == "__main__":
    unittest.main()
