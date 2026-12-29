"""No network, voice data, audio device or PyTorch required."""

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import lite_models as models


def fake_export(python, args, progress):
    out = args[-1]
    (out / "voice.enc.onnx").write_bytes(b"enc")
    (out / "voice.dec.onnx").write_bytes(b"dec")
    (out / "model.json").write_text('{"sample_rate":32000,"hop_length":320}')


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name).resolve()
        self.cache = self.root / "cache"
        self.source = self.root / "모델 1.pth"
        self.source.write_bytes(b"pth")
        self.messages = []
        env = patch.dict(os.environ, {"VOICE_LITE_CONVERTER_PYTHON": sys.executable,
                                      "VOICE_LITE_COMMON": ""})
        env.start()
        self.addCleanup(env.stop)

    def prepare(self, path=None):
        return models.prepare_voice(path or self.source, self.cache, self.messages.append)

    def test_name_independent_hash_and_content_invalidation(self):
        with patch.object(models, "_run", side_effect=fake_export) as calls:
            first = self.prepare()
            self.assertEqual(first[2], 32000)
            other = self.root / "renamed.pth"
            self.source.rename(other)
            with patch.object(models, "_converter_python", side_effect=AssertionError):
                self.assertEqual(first, self.prepare(other))
            other.write_bytes(b"new")
            self.assertNotEqual(first, self.prepare(other))
            self.assertEqual(calls.call_count, 2)

    def test_broken_cache_is_rebuilt(self):
        with patch.object(models, "_run", side_effect=fake_export) as calls:
            enc, dec, _ = self.prepare()
            dec.write_bytes(b"bad")
            self.prepare()
            self.assertEqual(dec.read_bytes(), b"dec")
            enc.unlink()
            self.prepare()
            self.assertEqual(calls.call_count, 3)

    def test_interrupted_export_is_not_published(self):
        def failed(*args):
            fake_export(*args)
            raise RuntimeError("interrupted")

        with patch.object(models, "_run", side_effect=failed):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.prepare()
        self.assertFalse(list(self.cache.rglob("*.onnx")))

    def test_moving_source_during_export(self):
        def change(*args):
            fake_export(*args)
            self.source.write_bytes(b"modified")

        with patch.object(models, "_run", side_effect=change):
            with self.assertRaises(RuntimeError):
                self.prepare()
        self.assertFalse(list(self.cache.rglob("sha256.json")))

    def test_preconverted_pair_and_geometry(self):
        fake_export(None, [self.root], None)
        enc, dec = self.root / "voice.enc.onnx", self.root / "voice.dec.onnx"
        info = self.root / "model.json"
        with patch.object(models, "_converter_python", side_effect=AssertionError):
            self.assertEqual(self.prepare(enc), (enc, dec, 32000))
            self.assertEqual(self.prepare(dec), (enc, dec, 32000))
            for data in ({"sample_rate": 32000, "hop_length": 480},
                         {"sample_rate": 40000}, {"format_version": 2, "sample_rate": 48000}):
                info.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    self.prepare(enc)
            info.unlink()
            self.assertEqual(self.prepare(dec), (enc, dec, 48000))
            enc.unlink()
            with self.assertRaises(ValueError):
                self.prepare(dec)
        self.assertFalse(self.cache.exists())

    def test_automatic_converter_environment_is_separate(self):
        os.environ.pop("VOICE_LITE_CONVERTER_PYTHON")
        calls = []

        def install(python, args, progress):
            calls.append(args)
            if "venv" in args:
                env = args[-1]
                exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                exe.parent.mkdir(parents=True)
                exe.touch()
                (env / "pyvenv.cfg").write_text(f"home = {python.parent}", encoding="utf-8")

        with patch.object(models, "_run", side_effect=install):
            python = models._converter_python(self.cache, self.messages.append)
            self.assertTrue(python.is_relative_to(self.cache))
            self.assertEqual(python, models._converter_python(self.cache, self.messages.append))
            self.assertEqual(sum("pip" in args for args in calls), 1)

    def test_common_download_is_verified_and_reused(self):
        data = {"hubert.onnx": b"features", "rmvpe.onnx": b"pitch"}
        specs = {name: (len(b), hashlib.sha256(b).hexdigest()) for name, b in data.items()}
        with patch.object(models, "COMMON", specs), patch.object(
            models.urllib.request, "urlopen", side_effect=[BytesIO(b) for b in data.values()]
        ) as get:
            h, r = models.prepare_common(self.cache, self.messages.append)
            self.assertEqual((h.read_bytes(), r.read_bytes()), tuple(data.values()))
            models.prepare_common(self.cache, self.messages.append)
            os.environ["VOICE_LITE_COMMON"] = str(h.parent)
            self.assertEqual(models.prepare_common(self.root), (h, r))
            r.write_bytes(b"other")
            with self.assertRaises(ValueError):
                models.prepare_common(self.root)
            self.assertEqual(get.call_count, 2)

    def test_bad_download_does_not_replace_existing_file(self):
        target = self.root / "hubert.onnx"
        target.write_bytes(b"preserved")
        with patch.object(models.urllib.request, "urlopen", return_value=BytesIO(b"wrong")):
            with self.assertRaises(ValueError):
                models._download(target, 5, "0" * 64, self.messages.append)
        self.assertEqual(target.read_bytes(), b"preserved")


if __name__ == "__main__":
    unittest.main()
