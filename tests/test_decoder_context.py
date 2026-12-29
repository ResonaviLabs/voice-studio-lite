"""Short synthesis experiments must not change the time base or future RNG."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lite_engine import Router, STAGES, prepare
from lite_stream import LiteStream


class Model:
    def __call__(self, stage, feeds):
        if stage == "hubert":
            return np.zeros((1, feeds["audio"].size // 320 - 1, 768), np.float32)
        if stage == "rmvpe":
            sal = np.zeros((1, feeds["audio"].size // 160 + 1, 360), np.float32)
            sal[..., 110] = .94
            return sal
        if stage == "enc":
            return feeds["noise"]
        self.z, self.excitation = feeds["z"], feeds["sine"]
        return self.excitation.transpose(0, 2, 1)


class DecoderContextTests(unittest.TestCase):
    def test_frames_phase_and_rng_for_changing_formant(self):
        for rate in (32000, 48000):
            for eco in (False, True):
                for ms in (80, 240, 400):
                    kwargs = dict(rate=rate, block_ms=ms, economy=eco, fade_ms=20 if eco else 30)
                    ref = LiteStream(Model(), **kwargs)
                    fast = LiteStream(Model(), decoder_context=5 if eco else 4, **kwargs)
                    x = np.random.default_rng(11).standard_normal(ref.block_samples, dtype=np.float32) * .02
                    seen = set()
                    for formant in (2., -2., -.8, 0., 1.5, -2.):
                        y = ref.process(x, 10., formant)
                        z = fast.process(x, 10., formant)
                        n = fast.run.z.shape[-1]
                        seen.add(n)
                        self.assertLess(n, ref.run.z.shape[-1])
                        self.assertGreaterEqual(n * fast._hop, fast._tail * round(fast._hop * 2**(formant/12)) + 4*fast._hop)
                        np.testing.assert_array_equal(fast.run.z, ref.run.z[..., -n:])
                        np.testing.assert_array_equal(fast.run.excitation, ref.run.excitation[:, -n*fast._hop:])
                        np.testing.assert_array_equal(y, z)
                        self.assertEqual(ref._phase, fast._phase)
                        self.assertEqual(ref.last_offset, fast.last_offset)
                    self.assertEqual(len(seen) > 1, eco)

    def test_default_and_cached_routes(self):
        with TemporaryDirectory() as d:
            args = ({k: Path(__file__) for k in STAGES}, "eco", Path(d), 240, False, print)
            self.assertNotEqual(Router(*args).file, Router(*args, decoder_context=5).file)
            for context in (False, 1.5, 0, -1, 9):
                with self.assertRaises(ValueError):
                    LiteStream(Model(), decoder_context=context)

    def test_opt_in_and_one_time_fallback_before_capture(self):
        p = Path(__file__)
        for mode, expected in [("eco", 5), ("cpu", 4)]:
            for opt, reject in [("", False), ("fast", False), ("fast", True)]:
                calls = []
                def get_result(route, stage, feeds):
                    route.sessions[stage] = True
                    if stage == "dec":
                        calls.append(feeds["z"].shape[-1])
                        if reject and len(calls) == 1:
                            raise ValueError("unsupported shape")
                    return Model()(stage, feeds)
                with TemporaryDirectory() as d, patch.dict(os.environ, VOICE_STUDIO_DECODER=opt), \
                        patch("lite_models.prepare_common", return_value=(p, p)), \
                        patch("lite_models.prepare_voice", return_value=(p, p, 48000)), \
                        patch.object(Router, "__call__", get_result):
                    engine, route = prepare(p, Path(d), mode=mode, progress=lambda _: None)
                    self.assertEqual(engine.decoder_context, expected if opt and not reject else None)
                    self.assertEqual(len(calls), 2 if reject else 1)
                    if reject:
                        self.assertGreater(calls[1], calls[0])
