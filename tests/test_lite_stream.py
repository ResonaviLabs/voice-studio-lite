"""Device-free stream tests. Optional real models use VOICE_LITE_TEST_MODEL
(file prefix before .enc.onnx/.dec.onnx), VOICE_LITE_COMMON (directory),
and VOICE_LITE_TEST_RATE (default 48000).
"""
import os
from pathlib import Path
import unittest

import numpy as np

from lite_stream import LiteStream, _decode_pitch, _fill_pitch, _sola_offset


class FakeRunner:
    """Constant F0, pass decoder excitation through to make pitch measurable."""

    def __init__(self):
        self.calls = []
        self.inputs = {}

    def __call__(self, name, feeds):
        self.calls.append(name)
        self.inputs[name] = feeds
        if name == "hubert":
            frames = feeds["audio"].size // 320 - 1
            return np.broadcast_to(np.arange(frames)[None, :, None], (1, frames, 768))
        if name == "rmvpe":
            scores = np.zeros((1, feeds["audio"].size // 160 + 1, 360), np.float32)
            scores[:, :, 100] = 1.
            return scores
        if name == "enc":
            return feeds["noise"]
        if name == "dec":
            return feeds["sine"].transpose(0, 2, 1)
        raise AssertionError(name)


def tone(samples, hz=211):
    return (.1 * np.cos(2 * np.pi * np.arange(samples) * hz / 48000)).astype(np.float32)


class TestLiteStream(unittest.TestCase):
    def test_default_feeds_fixed_even_on_silence(self):
        model = FakeRunner()
        stream = LiteStream(model)
        expected = {
            "hubert": {"audio": (1, 9600)},
            "rmvpe": {"audio": (1, 4960)},
            "enc": {"phone": (1, 60, 768), "pitch": (1, 60), "noise": (1, 192, 60)},
            "dec": {"z": (1, 192, 43), "sine": (1, 43 * 480, 1)},
        }
        for formant in (0, 2, -2):
            model.calls.clear()
            y = stream.process(np.zeros(11520, np.float32), formant=formant)
            np.testing.assert_array_equal(y, np.zeros(11520, np.float32))
            self.assertEqual(model.calls, list(expected))
            for stage, inputs in expected.items():
                self.assertEqual(inputs.keys(), model.inputs[stage].keys())
                for name, shape in inputs.items():
                    a = model.inputs[stage][name]
                    self.assertEqual(a.shape, shape)
                    self.assertEqual(a.dtype, np.int64 if name == "pitch" else np.float32)
                    self.assertTrue(a.flags.c_contiguous)
            phone = model.inputs["enc"]["phone"]
            np.testing.assert_array_equal(phone[0, -6:, 0], [27, 27, 28, 28, 28, 28])

    def test_native_rate_pitch_and_formant_compensation(self):
        for rate in (32000, 48000):
            model = FakeRunner()
            stream = LiteStream(model, rate=rate)
            for shift, formant in [(0, -2), (12, 2), (0, .5), (-5, -.5)]:
                with self.subTest(rate=rate, pitch=shift, formant=formant):
                    y = stream.process(tone(stream.block_samples), pitch=shift, formant=formant)
                    self.assertEqual(y.shape, (11520,))
                    self.assertEqual(y.dtype, np.float32)
                    self.assertTrue(np.isfinite(y).all())
                    self.assertLessEqual(np.abs(y).max(), 1.)
                    self.assertLessEqual(stream.last_offset, 480)
                    self.assertEqual(model.inputs["dec"]["sine"].size, 43 * (rate // 100))
                    spectrum = abs(np.fft.rfft(y[2400:] * np.hanning(len(y) - 2400), n=48000))
                    target = 10 * 2 ** ((1997.37940844 + 20 * 100) / 1200 + shift / 12)
                    self.assertAlmostEqual(spectrum.argmax(), target, delta=1)

    def test_history_lowpass_and_reset(self):
        model = FakeRunner()
        stream = LiteStream(model)
        x = tone(stream.block_samples, 1200)
        initial = stream.process(x)
        prev = model.inputs["hubert"]["audio"][0].copy()
        self.assertGreater(np.std(prev[-3000:]), .06)
        self.assertFalse(prev[:5200].any())
        stream.process(tone(stream.block_samples, 12000))
        current = model.inputs["hubert"]["audio"][0]
        self.assertLess(np.std(current[-3000:-150]), .0001)
        np.testing.assert_allclose(current[100:5600], prev[3940:9440], atol=1e-6)
        stream.reset()
        np.testing.assert_array_equal(stream.process(x), initial)

    def test_sola_and_pitch_helpers(self):
        head = np.random.default_rng(4).normal(size=1440 + 480).astype(np.float32)
        self.assertEqual(_sola_offset(head, head[217:217 + 1440] * .5), 217)
        self.assertEqual(_sola_offset(head, np.zeros(1440)), 0)
        with np.errstate(all="raise"):
            self.assertFalse(_decode_pitch(np.zeros((12, 360))).any())
        f0 = np.array([100., 0., 0., 130., 0., 0., 0., 0., 0., 90.])
        np.testing.assert_array_equal(_fill_pitch(f0), [100, 110, 120, 130, 0, 0, 0, 0, 0, 90])
        self.assertEqual(f0[1], 0)

    def test_small_window_and_invalid_input(self):
        stream = LiteStream(FakeRunner(), block_ms=20, context_ms=0, fade_ms=0)
        bad = np.resize(np.array([np.nan, np.inf, -np.inf], np.float32), 960)
        for _ in range(2):
            np.testing.assert_array_equal(stream.process(bad), np.zeros_like(bad))
        self.assertTrue(np.isnan(bad[0]))
        with self.assertRaises(ValueError):
            stream.process(bad[:, None])
        with self.assertRaises(ValueError):
            stream.process(bad, formant=2.1)
        for options in ({"rate": 44100}, {"block_ms": 95}, {"fade_ms": 250}, {"context_ms": -10}):
            with self.assertRaises(ValueError):
                LiteStream(FakeRunner(), **options)
        stream = LiteStream(lambda stage, inputs: np.array([np.nan]))
        with self.assertRaisesRegex(FloatingPointError, "hubert"):
            stream.process(tone(stream.block_samples))

    @unittest.skipUnless(os.getenv("VOICE_LITE_TEST_MODEL"), "No local test model configured")
    def test_local_cpu_models(self):
        import onnxruntime as ort

        prefix = os.environ["VOICE_LITE_TEST_MODEL"]
        common = Path(os.getenv("VOICE_LITE_COMMON", Path(prefix).parent))
        files = {"hubert": common / "hubert.onnx", "rmvpe": common / "rmvpe.onnx",
                 "enc": prefix + ".enc.onnx", "dec": prefix + ".dec.onnx"}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sessions = {n: ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])
                    for n, p in files.items()}
        stream = LiteStream(lambda n, feeds: sessions[n].run(None, feeds)[0],
                            rate=int(os.getenv("VOICE_LITE_TEST_RATE", "48000")))
        for formant in (0, 0, -2, 2):
            x = tone(stream.block_samples)
            y = stream.process(x, pitch=5, formant=formant)
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(y.dtype, np.float32)
            self.assertTrue(np.isfinite(y).all())
            self.assertGreater(np.std(y), .001)


if __name__ == "__main__":
    unittest.main()
