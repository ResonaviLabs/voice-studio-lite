"""Device-free checks for the dynamic CPU decoder and exact-silence idle path."""
from math import ceil
import unittest

import numpy as np

from lite_stream import LiteStream


class LocalRunner:
    """Model with a seven-frame receptive field and observable decoder feeds."""

    def __init__(self):
        self.calls = []

    def __call__(self, name, feeds):
        self.calls.append(name)
        if name == "hubert":
            return np.zeros((1, feeds["audio"].size // 320 - 1, 768), np.float32)
        if name == "rmvpe":
            k = feeds["audio"].size // 160 + 1
            scores = np.zeros((1, k, 360), np.float32)
            scores[0, np.arange(k), 110 + np.arange(k) % 64] = .92
            scores[0, 5:11] = 0
            return scores
        if name == "enc":
            self.pitch = feeds["pitch"]
            return feeds["noise"]
        if name == "dec":
            self.z, self.sine = feeds["z"], feeds["sine"]
            z = self.z[0, 0]
            sine = self.sine[0, :, 0]
            hop = sine.size // z.size
            latent = np.convolve(z, np.arange(8, dtype=np.float32) * .002, "full")[:z.size]
            out = np.repeat(latent, hop) + sine + .07 * np.pad(sine, (7 * hop, 0))[:sine.size]
            return out[None, None, :]
        raise AssertionError(name)


class TestEconomyStream(unittest.TestCase):
    def test_only_decoder_feed_changes_across_live_controls(self):
        rng = np.random.default_rng(6)
        for rate in (32000, 48000):
            for block in (120, 240, 400):
                options = dict(rate=rate, block_ms=block, context_ms=120, fade_ms=20)
                full, short = LocalRunner(), LocalRunner()
                baseline = LiteStream(full, **options)
                economy = LiteStream(short, economy=True, **options)
                hop = rate // 100
                tail = block // 10 + 3
                for pitch, formant in ((0, 0), (-4, -2), (7, .5), (12, 2), (3, -1.5), (0, 0)):
                    with self.subTest(rate=rate, block=block, pitch=pitch, formant=formant):
                        x = .035 * rng.standard_normal(baseline.block_samples, dtype=np.float32)
                        reference = baseline.process(x, pitch, formant)
                        result = economy.process(x, pitch, formant)
                        frames = ceil(tail * round(hop * 2 ** (formant / 12)) / hop) + 8
                        self.assertEqual(short.z.shape, (1, 192, frames))
                        self.assertEqual(short.sine.shape, (1, frames * hop, 1))
                        self.assertTrue(short.z.flags.c_contiguous and short.sine.flags.c_contiguous)
                        self.assertLess(frames, full.z.shape[2])
                        np.testing.assert_array_equal(short.pitch, full.pitch)
                        np.testing.assert_array_equal(short.z, full.z[..., -frames:])
                        np.testing.assert_array_equal(short.sine, full.sine[:, -frames * hop:])
                        np.testing.assert_array_equal(result, reference)
                        self.assertEqual(baseline._phase, economy._phase)
                        self.assertEqual(baseline.last_offset, economy.last_offset)

    def test_idle_requires_opt_in_and_primes_on_first_block(self):
        for economy in (True, False):
            runner = LocalRunner()
            stream = LiteStream(runner, economy=economy)
            zero = np.zeros(stream.block_samples, np.float32)
            self.assertFalse(stream.skip_silence)
            self.assertFalse(stream.skipped_last)
            stream.process(zero)
            stream.process(zero)
            self.assertEqual(len(runner.calls), 8)
            stream.skip_silence = True
            stream.process(zero)
            self.assertFalse(stream.skipped_last)
            runner.calls.clear()
            for _ in range(3):
                y = stream.process(zero)
                self.assertTrue(stream.skipped_last)
                self.assertEqual(y.dtype, np.float32)
                np.testing.assert_array_equal(y, zero)
            self.assertFalse(runner.calls)
            stream.reset()
            self.assertFalse(stream.skipped_last)
            stream.process(zero)
            self.assertFalse(stream.skipped_last)
            self.assertEqual(runner.calls, ["hubert", "rmvpe", "enc", "dec"])

    def test_flush_context_then_resume_without_stale_pitch(self):
        runner = LocalRunner()
        stream = LiteStream(runner, economy=True, block_ms=120, context_ms=120, fade_ms=20)
        stream.skip_silence = True
        stream.configure_pitch(intonation_ratio=1.2, unvoiced_keep=True)
        zero = np.zeros(stream.block_samples, np.float32)
        x = np.full_like(zero, .05)
        first = stream.process(x, pitch=3, formant=-.5)
        # The analysis window is 280 ms. Its final 40 ms of speech still
        # affects the second silent block and is gone on the third.
        for _ in range(2):
            stream.process(zero)
            self.assertFalse(stream.skipped_last)
        self.assertEqual(len(runner.calls), 12)
        stream.process(zero)
        self.assertTrue(stream.skipped_last)
        self.assertEqual(len(runner.calls), 12)
        self.assertFalse(stream._f0.any())
        self.assertEqual(stream._phase, 0.)
        restarted = stream.process(x, pitch=3, formant=-.5)
        self.assertFalse(stream.skipped_last)
        np.testing.assert_array_equal(restarted, first)

    def test_nonzero_overlap_cannot_be_skipped(self):
        runner = LocalRunner()
        stream = LiteStream(runner, economy=True)
        stream.skip_silence = True
        zero = np.zeros(stream.block_samples, np.float32)
        stream.process(zero)
        stream._previous[0] = 1e-10
        y = stream.process(zero)
        self.assertFalse(stream.skipped_last)
        self.assertNotEqual(y[0], 0)
        self.assertEqual(len(runner.calls), 8)
        stream.process(zero)
        self.assertTrue(stream.skipped_last)

    def test_one_quiet_sample_wakes_immediately_without_overlap(self):
        runner = LocalRunner()
        stream = LiteStream(runner, economy=True, block_ms=120, context_ms=0, fade_ms=0)
        stream.skip_silence = True
        x = np.zeros(stream.block_samples, np.float32)
        stream.process(x)
        stream.process(x)
        self.assertTrue(stream.skipped_last)
        runner.calls.clear()
        x[-1] = 1e-10
        stream.process(x)
        self.assertFalse(stream.skipped_last)
        self.assertEqual(runner.calls, ["hubert", "rmvpe", "enc", "dec"])


if __name__ == "__main__":
    unittest.main()
