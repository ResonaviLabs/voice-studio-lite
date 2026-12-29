"""Real public AstraF0 ONNX and offline pipeline checks. No audio devices."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lite_astra import MODEL, SHA256, decode, magnitude
from lite_engine import Router, session
from lite_models import prepare_common
from lite_stream import LiteStream


class AstraF0Tests(unittest.TestCase):
    def test_assets_and_offline_common(self):
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(), SHA256)
        manifest = json.loads(MODEL.with_name("manifest.json").read_text())
        self.assertEqual(manifest["sha256"], SHA256)
        common = {"hubert.onnx": (3, hashlib.sha256(b"abc").hexdigest()), "rmvpe.onnx": (1, "bad")}
        with TemporaryDirectory() as path, patch("lite_models.COMMON", common), patch.dict(
                os.environ, {"VOICE_LITE_COMMON": path}), patch("lite_models._download") as download:
            hubert = Path(path) / "hubert.onnx"
            hubert.write_bytes(b"abc")
            self.assertEqual(prepare_common(path, pitch_method="astraf0"), (hubert, MODEL))
            with self.assertRaises(ValueError):
                prepare_common(path)
            with patch("lite_astra.SHA256", "invalid"), self.assertRaises(ValueError):
                prepare_common(path, pitch_method="astraf0")
            download.assert_not_called()

    def test_centred_frame_and_threshold(self):
        a = np.zeros((1, 31*160), "f")
        self.assertEqual(magnitude(a).shape, (1, 32, 513))
        data = np.array([[[141,.06], [200,.061], [222,.9]]], "f")
        np.testing.assert_array_equal(decode(data, 2), [0,200])
        with self.assertRaises(ValueError):
            decode(data, 3)
        with self.assertRaises(ValueError):
            LiteStream(None,pitch_method="broken")

    def test_real_pitch_with_dynamic_frame_sizes(self):
        ort = session(MODEL, {}, None, threads=1)
        def run(stage, feeds):
            self.assertEqual(stage, "astraf0")
            return ort.run(None, feeds)[0]
        for block in (60, 160, 240, 300, 360, 400):
            engine = LiteStream(run, block_ms=block, context_ms=120, fade_ms=20,
                                economy=True, pitch_method="astraf0")
            frames = engine.pitch_frames
            wave = np.arange(frames * 160)/16000
            f0 = engine.extract_pitch(np.zeros((1, len(wave)), "f"))
            self.assertFalse(f0.any())
            for freq in (95., 180., 320.):
                phase = 2*np.pi*freq*wave
                tone = (.2*np.sin(phase) + .08*np.sin(phase*2) + .05*np.sin(phase*3)).astype("f")
                hz = engine.extract_pitch(tone[None, :])
                self.assertEqual(hz.shape, (frames,))
                self.assertLess(abs(np.median(hz[4:-4])-freq), freq*.02)

    def test_router_cache_and_cpu_on_gpu_mode(self):
        with TemporaryDirectory() as folder, patch("lite_engine.adapters") as adapters:
            adapters.return_value = [type("GPU", (), {"name":"Test", "index":0})]
            def route(method):
                files = {"hubert": Path(__file__), method: MODEL if method == "astraf0" else Path(__file__)}
                return Router(files, "0", Path(folder), 240, False, lambda _: None)
            target = route("astraf0")
            self.assertNotEqual(target.file, route("rmvpe").file)
            data = magnitude(np.zeros((1,31*160),"f"))
            result = target("astraf0", {"magnitude": data})
            self.assertEqual(result.shape, (1,32,2))
            self.assertIsNone(target.routes["astraf0"])
            self.assertEqual(target.sessions["astraf0"].get_session_options().intra_op_num_threads,1)
            target.routes["hubert"] = 0
            target.remember()
            self.assertEqual(route("astraf0").saved, target.routes)
            self.assertFalse(route("rmvpe").saved)
