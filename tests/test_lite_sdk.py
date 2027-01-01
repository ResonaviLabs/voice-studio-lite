"""Exercise the SDK ownership, validation and control boundary without any model or device."""
import ctypes as c
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

import lite_sdk as sdk
from lite_effects import VoiceChain
from live_controls import Controls


class Stub:
    """Emulate the ABI via ctypes pointers, including ABI 1's default -3 dB gain."""
    def __init__(self):
        self.closed = self.resets = 0
        self.controls = []
        self.bad_format = False
        self.failed = False

    def rv_default_config(self, cfg):
        cfg._obj.size = c.sizeof(cfg._obj)
        cfg._obj.abi = cfg._obj.shared = 1

    def rv_default_controls(self, p):
        p._obj.output_db10 = -30
        p._obj.gate_db = -90
        p._obj.strength = 100

    def rv_open(self, cfg, handle, error, size):
        self.cfg = cfg._obj
        handle._obj.value = 1
        return 0

    def rv_get_info(self, handle, dest, error, size):
        result = dest._obj
        result.sample_rate = 24000 if self.bad_format else 48000
        result.model_rate = 32000
        result.block_ms = (50, 40, 40, 20, 60, 120, 160, 240)[self.cfg.speed]
        result.block_samples = 48 * result.block_ms
        result.shared_active = self.cfg.backend == 0 and self.cfg.tracker == 0
        result.lookahead_ms = 120 if result.block_ms == 50 else 40
        result.crossfade_ms = min(result.block_ms, 40)
        return 0

    def rv_set_controls(self, handle, p, error, size):
        self.controls.append(sdk._Controls.from_buffer_copy(p._obj))
        return 0

    def rv_process(self, handle, x, y, n, error, size):
        if self.failed:
            error.value = b"inference failed"
            return 3
        c.memmove(y, x, 4*n)
        return 0

    def rv_reset(self, handle, error, size):
        self.resets += 1
        return 0

    def rv_close(self, handle):
        self.closed += 1


class SDKTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "한글 모델.pth"
        self.model.touch()
        self.lib = Stub()

    def stream(self, mode="sdk:cpu", block=120, **opts):
        with patch.object(sdk, "_check_platform"), patch.object(sdk, "_verify"), \
                patch.object(sdk, "_load", return_value=self.lib):
            stream = sdk.SdkStream(self.model, mode, block, progress=lambda _: None,
                                   sdk_root=self.root, **opts)
        self.addCleanup(stream.close)
        return stream

    def test_manifest_pinned_before_loading(self):
        files = [sdk._DLL, "bin/assets/models/content.f32", "bin/assets/models/pitch.bin",
                 "bin/assets/native/dxchain.dll"]
        root = self.root / "sdk"
        digest = hashlib.sha256(b"fixture").hexdigest()
        manifest = "".join(f"{digest}  {name}\n" for name in files).encode()
        for name in files:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(b"fixture")
        (root / "SHA256SUMS").write_bytes(manifest)
        with patch.dict(os.environ, RESONAVI_VOICE_SDK=""), patch.object(sdk, "_load") as load:
            self.assertIsNone(sdk.sdk_variant(self.root))
            with self.assertRaises(ValueError):
                sdk._verify(root, "dx12", "rmvpe")
            with patch.dict(sdk._MANIFESTS, {hashlib.sha256(manifest).hexdigest(): "native"}):
                self.assertEqual(sdk.sdk_variant(self.root), "native")
                with patch.dict(os.environ, RESONAVI_VOICE_SDK=str(root)):
                    self.assertEqual(sdk.sdk_variant(), "native")
                    self.assertIsNone(sdk.sdk_variant(sdk_root=self.root))
                sdk._verify(root, "dx12", "rmvpe")
                with self.assertRaises(ValueError):
                    sdk._verify(root, "cuda", "rmvpe")
                (root / files[-1]).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    sdk._verify(root, "dx12", "rmvpe")
                (root / sdk._DLL).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    sdk._verify(root, "cpu", "rmvpe")
            load.assert_not_called()

    def test_device_and_format(self):
        if c.sizeof(c.c_void_p) == 8:
            self.assertEqual(tuple(c.sizeof(t) for t in (sdk._Config, sdk._Controls, sdk._Info)), (64, 68, 36))
        for mode, backend, adapter, tracker in [
                ("sdk:cpu", 3, 0, 0), ("sdk:dx12:31", 4, 31, 2), ("sdk:cuda", 0, 0, 0),
                ("sdk:dml:1", 2, 1, 0), ("sdk:ort", 1, 0, 0)]:
            with self.subTest(mode=mode):
                for ms in sdk.sdk_blocks(mode):
                    s = self.stream(mode, ms, formant=-1.5)
                    cfg = self.lib.cfg
                    self.assertEqual((cfg.abi, cfg.backend, cfg.adapter, cfg.tracker), (1, backend, adapter, tracker))
                    self.assertEqual((cfg.decoder, cfg.denoise, cfg.shared, cfg.formant10), (0, 0, 1, -15))
                    self.assertEqual(cfg.model.decode(), str(self.model.resolve()))
                    self.assertEqual(s.block_samples, ms * 48)
                    self.assertEqual(s.rate, 32000)
                    self.assertEqual(s.shared_active, backend == 0)
                    self.assertEqual(s.content_status()["available"], backend == 0)
                    s.close()
        self.stream("sdk:dx12:0", 240, pitch_method="astraf0")
        self.assertEqual(self.lib.cfg.tracker, 1)
        for bad in ("sdk:cpu:0", "sdk:dml", "sdk:dml:32", "sdk:dx12:-1", "gpu", "sdk:"):
            with self.assertRaises(ValueError):
                self.stream(bad)
        with self.assertRaises(ValueError):
            self.stream("sdk:cuda", 60)
        with self.assertRaises(ValueError):
            self.stream("sdk:cpu", 80)
        with self.assertRaises(ValueError):
            sdk.SdkStream("model.onnx", "sdk:cpu", 240)

    def test_controls_and_reset(self):
        s = self.stream("sdk:cuda", 40, formant=.5)
        s.set_content_profile("quality")
        chain = VoiceChain(s, rvc=True)
        controls = Controls(formant=.5, pitch=7, input_db=6, output_db=-6, expand=1.2,
                            low_hz=200, high_hz=180, low_ratio=2, high_ratio=1.1,
                            uv=55, ending=44, micro=33)
        data = np.linspace(-.2, .2, s.block_samples*2, dtype="f")[::2]
        for _ in range(2):
            np.testing.assert_allclose(chain.process(data, controls), data, atol=1e-6)
        self.assertEqual(len(self.lib.controls), 1)
        p = self.lib.controls[0]
        self.assertEqual((p.input_db, p.output_db10, p.gate_db, p.mute), (0, 0, -90, 0))
        self.assertEqual((p.pitch, p.content, p.low_hz, p.high_hz), (7, 3, 200, 200))
        self.assertEqual((p.expand, p.low_ratio, p.high_ratio), (120, 200, 110))
        self.assertEqual((p.keep, p.uv, p.ending, p.micro), (1, 55, 44, 33))
        s.reset()
        chain.process(data, controls)
        self.assertEqual((self.lib.resets, len(self.lib.controls)), (1, 2))
        with self.assertRaises(ValueError):
            s.process(data, formant=0.)
        with self.assertRaises(ValueError):
            s.process(data[:-1])
        with self.assertRaises(ValueError):
            s.process(data[:, None])
        self.lib.failed = True
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            s.process(data)
        chain.close()
        s.close()
        self.assertEqual(self.lib.closed, 1)
        with self.assertRaises(RuntimeError):
            s.process(data)

    def test_worker_check_uses_sdk_without_export(self):
        from queue import Queue
        from lite_worker import run
        events = Queue()
        request = dict(model=str(self.model), mode="sdk:cuda", block=40,
                       check=True, pitch_method="rmvpe", sdk_root=str(self.root))
        with patch.object(sdk, "_check_platform"), patch.object(sdk, "_verify"), \
                patch.object(sdk, "_load", return_value=self.lib), \
                patch("lite_engine.prepare", side_effect=AssertionError("unexpected export")):
            run(request, threading.Event(), Controls(), events)
        messages = dict(events.queue)
        self.assertNotIn("error", messages)
        report = messages["result"]
        self.assertEqual(report["profile"], "resonavi-voice")
        self.assertEqual((report["backend"], report["blocks"]), ("sdk:cuda", 40))
        self.assertTrue(report["shared_gpu_buffers"])
        self.assertEqual(self.lib.closed, 1)
        self.assertNotIn(str(self.root), str(report))

    def test_cleanup_and_thread_ownership(self):
        self.lib.bad_format = True
        with self.assertRaises(RuntimeError):
            self.stream()
        self.assertEqual(self.lib.closed, 1)
        self.lib.bad_format = False
        s = self.stream()
        with self.assertRaises(ValueError):
            s.set_content_profile("fast")
        errors = []

        def other_thread():
            for fn in (s.reset, s.close):
                try:
                    fn()
                except RuntimeError:
                    errors.append(fn.__name__)

        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join()
        self.assertEqual(errors, ["reset", "close"])
        self.assertEqual((self.lib.closed, self.lib.resets), (1, 0))
        s.close()
        self.assertEqual(self.lib.closed, 2)
