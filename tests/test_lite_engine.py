import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np

import lite_engine as engine
from adapters import Adapter
from lite_worker import save_result


class EngineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name)
        self.paths = {k:self.temp/(k+".onnx") for k in engine.STAGES}
        for path in self.paths.values():
            path.write_bytes(b"fake")
        gpu = patch.object(engine, "adapters", return_value=[Adapter(1, "Simulated adapter", 1)])
        gpu.start()
        self.addCleanup(gpu.stop)
        self.signal = np.arange(12, dtype="f")

    def route(self, mode="auto", fresh=True, block=240):
        return engine.Router(self.paths, mode, self.temp, block, fresh, lambda _:None)

    @patch("lite_engine.session")
    @patch("lite_engine.measure")
    def test_speed_and_numerical_gates(self, measure, session):
        a = self.signal
        for mode, speed, result, selected in (
            ("auto", 3, a, 1), ("auto", 10, a, None), ("auto", 8, np.zeros_like(a), None),
            ("auto", 8, a[:-1], None), ("1", 12, a, 1), ("1", 1, a*np.nan, None)):
            router = self.route(mode)
            measure.side_effect = [(a,10), (result, speed)]
            np.testing.assert_array_equal(router("dec",{}),a)
            self.assertEqual(router.routes["dec"],selected)

    @patch("lite_engine.session")
    @patch("lite_engine.measure")
    def test_gpu_unavailable(self, measure, session):
        measure.return_value = self.signal, 10
        session.side_effect = [Mock(),RuntimeError("no DML")]
        router = self.route()
        router("hubert",{})
        self.assertIsNone(router.routes["hubert"])

    @patch("lite_engine.session")
    def test_cached_route_and_runtime_fallback(self, session):
        router = self.route()
        router.routes = dict.fromkeys(engine.STAGES,1)
        router.remember()
        self.assertFalse(self.route(fresh=False,block=80).saved)
        self.assertFalse(self.route(mode="cpu", fresh=False).saved)
        a = self.signal
        gpu,cpu = Mock(),Mock()
        session.side_effect = [gpu,cpu]
        gpu.run.side_effect = [[a],RuntimeError("driver failed")]
        cpu.run.return_value = [a]
        router = self.route(fresh=False)
        for _ in range(3):
            np.testing.assert_array_equal(router("enc",{}),a)
        self.assertEqual(session.call_count,2)
        self.assertEqual(cpu.run.call_count,2)
        self.assertIsNone(self.route(fresh=False).saved["enc"])

    def test_shareable_report(self):
        synth=Mock(latency_samples=1832)
        synth.process.side_effect=lambda block,*_: block
        result=engine.benchmark(synth,None,20,count=6,progress=lambda _:None)
        report=save_result(self.temp,result)
        self.assertEqual(result["plugin_delay_ms"],38.17)
        self.assertEqual(json.loads(report.read_text(encoding="utf8")),result)
        self.assertNotIn(self.temp.name,report.read_text(encoding="utf8"))
        synth.process.side_effect=lambda block,*_: np.zeros_like(block)
        with self.assertRaises(RuntimeError):
            engine.benchmark(synth,None,20,count=6,progress=lambda _:None)
