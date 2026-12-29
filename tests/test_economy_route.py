"""Older-PC profile tests. No real GPU, audio device or external download."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from lite_engine import Router, STAGES, cpu_threads
from lite_worker import run
import queue
import threading


class EconomyTests(unittest.TestCase):
    def test_uses_small_cpu_and_respects_limits(self):
        for available, n in [(1,1), (2,2), (3,3), (4,4), (5,4), (8,6), (12,8)]:
            with patch("lite_engine.available_cpus",return_value=available):
                self.assertEqual(cpu_threads(True), n)
                self.assertLessEqual(cpu_threads(),available)

    def test_eco_no_adapter_and_only_decoder_dynamic(self):
        with tempfile.TemporaryDirectory() as path, patch("lite_engine.adapters",side_effect=AssertionError("GPU probe")):
            paths = {key: Path(__file__) for key in STAGES}
            def router(mode):
                return Router(paths,mode,Path(path),240,False,lambda _:None)
            eco = router("eco")
            self.assertNotEqual(eco.file,router("cpu").file)
            self.assertTrue(eco.economy)
            self.assertEqual(eco.options,{None:"CPU"})
            feeds = {"z": np.ones((1,192,35),np.float32)}
            with patch("lite_engine.session") as session:
                for rt,k,must_fix in [(eco,"dec",False), (eco,"enc",True),(router("cpu"),"dec",True)]:
                    rt._open(k,feeds,None)
                    self.assertEqual(bool(session.call_args.args[1]),must_fix)
                    self.assertEqual(session.call_args.kwargs["threads"],rt.threads)
            eco.routes = dict.fromkeys(STAGES)
            eco.remember()
            self.assertEqual(router("eco").saved,eco.routes)
            self.assertFalse(router("cpu").saved)

    def test_worker_keeps_benchmark_active(self):
        session = Mock(economy=True, threads=4, stats={})
        session.summary.return_value = {"합성":"CPU"}
        engine = Mock(rate=48000,skip_silence=False)
        engine.process.side_effect=lambda x,p,f:x
        q=queue.Queue()
        with patch("lite_engine.prepare",return_value=(engine,session)):
            run(dict(model="mock.pth",block=240,cache=".",mode="eco",voice=0,check=True,content_gpu=True),
                threading.Event(),[0,0,0],q)
        engine.prepare_content_gpu.assert_not_called()
        self.assertFalse(engine.skip_silence)
        kind,report=list(q.queue)[-1]
        self.assertEqual(kind,"result",report)
        self.assertEqual(engine.process.call_count,43)
        self.assertEqual(report["profile"],"eco")
        self.assertEqual(report["context_ms"],120)
        self.assertEqual(report["fade_ms"],20)
        self.assertEqual(report["ort_intra_op_threads"],4)
