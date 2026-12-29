"""Synthetic contours and PCM exercise live speech controls without devices."""
import unittest

import numpy as np

from lite_natural import natural_pitch
from lite_stream import LiteStream
from pitch_shape import fill_unvoiced, shape_pitch


class NaturalTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full(36, 100.)
        self.confidence = np.ones(self.raw.size)
        self.frames = np.full((self.raw.size, 160), .1, dtype=np.float32)

    def run_shape(self, uv=0., ending=0., micro=0., low_ratio=1.):
        raw = self.raw.copy()
        filled = fill_unvoiced(raw, 4)
        audio = np.pad(self.frames.flatten()[80:], (0, 80), mode="edge")
        y = natural_pitch(raw, filled, self.confidence, audio, {"low_ratio": low_ratio},
                          uv, ending, micro)
        np.testing.assert_array_equal(raw, self.raw)
        return y

    def test_short_consonant_and_pause_vs_tracker_dropout(self):
        self.raw[[8, 14, 22]] = 0.
        self.confidence[[8, 14, 22]] = 0.
        self.frames[8] = .1 * np.sin(2 * np.pi * np.arange(160) * 4000 / 16000)
        self.frames[22] = 0.
        np.testing.assert_allclose(self.run_shape(), 100.)
        self.assertEqual(list(self.run_shape(uv=1.)[[8, 14, 22]]), [0., 100., 0.])

    def test_falling_level_relaxes_only_guarded_tail_and_avoids_filling(self):
        self.frames[12] = .001
        self.frames[23:] = .001
        self.raw[24] = 0.
        base = self.run_shape(low_ratio=3)
        y = self.run_shape(ending=1., low_ratio=3.)
        self.assertEqual(base[12], y[12])
        self.assertEqual(y[24], 0.)
        self.assertAlmostEqual(1200 * np.log2(base[23]/y[23]), 60.)
        self.assertAlmostEqual(self.run_shape(ending=1.)[23], 100.)

    def test_micro_requires_confidence_and_never_invents_notes(self):
        np.testing.assert_allclose(self.run_shape(micro=1.), self.raw)
        self.raw *= np.exp2(.055 * np.sin(np.arange(len(self.raw)) * .7))
        self.confidence[14] = .07
        self.raw[25] *= 2
        y = self.run_shape(micro=1.)
        np.testing.assert_array_equal(y[10:19], self.raw[10:19])
        np.testing.assert_array_equal(y[21:30], self.raw[21:30])
        delta = abs(1200*np.log2(y/self.raw))
        self.assertGreater(delta.max(), 1)
        self.assertLessEqual(delta.max(), 12.00001)

    def test_tracker_confidence_cache_and_on_off_restore(self):
        def runner(stage, feeds):
            if stage == "hubert":
                return np.zeros((1, 29, 768), "f")
            if stage == "enc":
                return feeds["noise"]
            if stage == "astraf0":
                y = np.zeros((1, 32, 2), "f")
                y[..., 0] = 145 + 3 * np.sin(np.arange(32))
                y[..., 1] = .9
                return y
            if stage == "rmvpe":
                sal = np.zeros((1, 32, 360), "f")
                sal[0, np.arange(32), 115 + (np.arange(32) % 4)] = .9
                return sal
            self.fail(stage)

        for method in ("rmvpe", "astraf0"):
            stream = LiteStream(runner, pitch_method=method)
            for name in ("uv", "ending", "micro"):
                for value in (-1, 101, np.inf, np.nan):
                    with self.assertRaises(ValueError):
                        stream.configure_pitch(**{name: value})
            stream.configure_pitch(micro=100, ending=100, uv=100, unvoiced_keep=True)
            _, hz = stream._analyze(1.)
            self.assertFalse(np.array_equal(hz[-20:], stream._f0[-20:]))
            np.testing.assert_allclose(stream._confidence[-28:], .9)
            stream.configure_pitch(unvoiced_keep=True)
            _, hz = stream._analyze(1.)
            np.testing.assert_array_equal(hz, shape_pitch(fill_unvoiced(stream._f0, 4)))
            stream.reset()
            self.assertFalse(stream._confidence.any())
