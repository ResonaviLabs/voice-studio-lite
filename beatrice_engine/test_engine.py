"""Run from the app root with python -m unittest beatrice_engine.test_engine."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from beatrice_engine import list_models, list_voices, open_model


class Discovery(unittest.TestCase):
    def test_model_pack_and_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "테스트"
            folder.mkdir()
            (root / "unrelated.toml").write_text("[unrelated]")
            (root / "broken.toml").write_text("[")
            path = folder / "pack.toml"
            metadata = """
                [model]
                version = "2.0.0-rc.0"
                name = "Test"
                description = ""
                [voice.0]
                name = "A"
                description = ""
                average_pitch = 50.0
                [voice.0.portrait]
                path = ""
                description = ""
            """
            path.write_text(metadata)
            for blob in ("phone_extractor", "pitch_estimator", "speaker_embeddings",
                         "waveform_generator"):
                (folder / f"{blob}.bin").write_bytes(b"a")
            self.assertEqual(list_models(root), [])
            (folder / "embedding_setter.bin").write_bytes(b"a")
            self.assertEqual(list_models(root), [path])
            self.assertEqual(list_voices(path), ["A"])
            with self.assertRaises(ValueError):
                open_model(path, voice=1)
            with self.assertRaises(ValueError):
                open_model(path, sample_rate=0)
            with patch.dict(os.environ, {"VOICE_STUDIO_BEATRICE_VST3": str(root)}):
                with self.assertRaises(FileNotFoundError):
                    open_model(path)
            fake = folder / "fake.vst3"
            fake.write_bytes(b"not a plugin")
            with patch.dict(os.environ, {"VOICE_STUDIO_BEATRICE_VST3": str(fake)}):
                with self.assertRaises(RuntimeError):
                    open_model(path)
            for invalid in (metadata.replace("voice.0", "voice.1"),
                            metadata.replace("2.0.0-rc.0", "3.0"),
                            metadata.replace("50.0", "nan")):
                path.write_text(invalid)
                self.assertEqual(list_models(root), [])


@unittest.skipUnless(os.environ.get("BEATRICE_TEST_JVS"), "Set BEATRICE_TEST_JVS to extracted JVS folder")
class RealVST(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path, = list_models(Path(os.environ["BEATRICE_TEST_JVS"]))

    def test_stream(self):
        self.assertEqual(len(list_voices(self.path)), 100)
        for rate in (44100, 48000):
            with self.subTest(rate=rate), open_model(self.path, rate) as m:
                self.assertTrue(0 < m.latency_samples < rate // 10)
                self.assertEqual(m.process(np.zeros(0)).shape, (0,))
                self.assertFalse(m.process(np.zeros(rate)).any())
                with self.assertRaises(ValueError):
                    m.process(np.zeros((32, 2)))
                with self.assertRaises(ValueError):
                    m.process([np.nan])
                with self.assertRaises(ValueError):
                    m.process([0.0], pitch=25)
                with self.assertRaises(ValueError):
                    m.process([0.0], formant=3)
                x = (0.2 * np.sin(2 * np.pi * 180 * np.arange(rate) / rate)).astype(np.float32)
                for pitch in (-4, 0, 4):
                    y = np.concatenate([m.process(x[i:i+479], pitch=pitch)
                                        for i in range(0, len(x), 479)])
                    self.assertEqual(y.shape, x.shape)
                    self.assertEqual(y.dtype, np.float32)
                    self.assertTrue(np.isfinite(y).all())
                    peak = np.argmax(np.abs(np.fft.rfft(y)))
                    self.assertAlmostEqual(peak, 180 * 2 ** (pitch / 12), delta=2)
                tail = m.process(np.zeros(rate // 5))
                self.assertTrue(tail[:m.latency_samples].any())
                self.assertFalse(tail[-100:].any())
            m.close()
            with self.assertRaises(RuntimeError):
                m.process(x)

    def test_independent_voices(self):
        x = (0.2 * np.sin(2 * np.pi * 180 * np.arange(24000) / 48000)).astype(np.float32)
        with open_model(self.path, voice=0) as first, open_model(self.path, voice=99) as other:
            baseline = first.process(x)
            alternate = other.process(x)
            self.assertTrue(np.std(baseline - alternate) > 0.001)
            first.close()
            self.assertTrue(np.std(other.process(x, formant=-2)) > 0.001)
        with open_model(self.path) as shifted:
            self.assertTrue(np.std(shifted.process(x, formant=2) - baseline) > 0.001)
