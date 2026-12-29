"""Offline FastEnhancer Tiny checks with synthetic input only."""
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from lite_noise import MODEL, SHA256, NoiseReducer


def vowel_probe():
    """A changing fundamental, three formant bands and four vowel pulses."""
    t = np.arange(48000) / 48000
    f0 = 118 + 35 * t + 9 * np.sin(2 * np.pi * 3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 48000
    x = np.zeros_like(t)
    for k in range(1, 32):
        bands = sum(np.exp(-((k * f0 - center) / width)**2)
                    for center, width in [(570, 140), (1420, 170), (2520, 230)])
        x += np.sin(k * phase) * (.02 + bands) / k
    x *= (.5 - .5 * np.cos(2 * np.pi * 4 * t))**.55
    return (x * .05 / np.sqrt(np.mean(x * x))).astype(np.float32)


class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.reducer = NoiseReducer()
        self.addCleanup(self.reducer.close)

    def test_pinned_files_and_single_thread(self):
        manifest = json.loads(MODEL.with_name("manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["files"]), {MODEL.name, "LICENSE"})
        self.assertEqual(manifest["files"][MODEL.name]["sha256"], SHA256)
        for name, info in manifest["files"].items():
            self.assertEqual(hashlib.sha256(MODEL.with_name(name).read_bytes()).hexdigest(), info["sha256"])
        self.assertEqual(self.reducer._session.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(self.reducer._session.get_session_options().intra_op_num_threads, 1)
        with patch("lite_noise.SHA256", "0" * 64), self.assertRaises(ValueError):
            NoiseReducer()

    def test_mixed_and_dry_audio_align_with_measured_wet_delay(self):
        r = self.reducer
        self.assertEqual(r.latency_samples, 1024)
        clean = vowel_probe()
        signal = np.pad(clean, (0, r.latency_samples))
        wet = r.process(signal)
        corr = np.fft.irfft(np.fft.rfft(wet, 131072) * np.fft.rfft(clean, 131072).conj(), 131072)
        self.assertEqual(int(corr.argmax()), r.latency_samples)
        r.reset()
        dry = r.process(signal, 0)
        np.testing.assert_array_equal(dry, np.pad(clean, (r.latency_samples, 0)))
        r.reset()
        mixed = r.process(signal, .75)
        self.assertEqual(mixed.dtype, np.float32)
        np.testing.assert_allclose(mixed, dry * .25 + wet * .75, atol=1e-7)

    def test_stationary_noise_before_and_after_voiced_input(self):
        clean = vowel_probe()
        rng = np.random.default_rng(42)
        noisy = np.pad(clean, (48000, 48000)) + rng.normal(0, .015, 144000).astype(np.float32)
        r = self.reducer
        wet = r.process(np.pad(noisy, (0, r.latency_samples)))[r.latency_samples:]
        self.assertTrue(np.isfinite(wet).all())
        self.assertGreater(np.std(wet[48000:96000]), .01)
        for region in (slice(24000, 46000), slice(-24000, None)):
            self.assertLess(np.std(wet[region]), .25 * np.std(noisy[region]))

    def test_uneven_blocks_reset_and_live_strength_ramp(self):
        r = self.reducer
        x = np.random.default_rng(47).normal(0, .03, 15057).astype(np.float32)
        original = x.copy()
        chunks = [1, 17, 1031, 1451, 1555, 1679, 1680, 1875, 6144]

        def process_split(stream, strength):
            return np.concatenate([r.process(piece, strength) for piece in np.split(stream, chunks)])

        wet = r.process(x)
        r.reset()
        np.testing.assert_array_equal(process_split(x, 1), wet)
        r.reset()
        dry = r.process(x, 0)
        r.reset()
        split = np.concatenate((r.process(x[:3555], 1), process_split(x[3555:], 0)))
        np.testing.assert_array_equal(split[:3555], wet[:3555])
        fade = np.linspace(1, 0, 481, dtype=np.float32)[1:]
        region = slice(3555, 3555 + 480)
        np.testing.assert_allclose(split[region], dry[region] * (1 - fade) + wet[region] * fade, atol=1e-7)
        np.testing.assert_array_equal(split[region.stop:], dry[region.stop:])
        np.testing.assert_array_equal(x, original)

    def test_empty_invalid_and_closed(self):
        r = self.reducer
        self.assertEqual(r.process(np.empty(0, np.float32)).size, 0)
        for bad in (np.nan, np.inf, -1, 1.1, "1", True):
            with self.assertRaises(ValueError):
                r.process(np.zeros(5), bad)
        for bad in ([np.nan], [np.inf], np.zeros((32, 2))):
            with self.assertRaises(ValueError):
                r.process(bad)
        r.close()
        r.close()
        with self.assertRaises(RuntimeError):
            r.process(np.zeros(50))
