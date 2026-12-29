"""CPU-independent checks of Lite's rolling RVC feature path."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import numpy as np

from lite_content import ContentCache
from lite_engine import Router
from lite_stream import LiteStream


class Extractor:
    def __init__(self):
        self.inputs = []
        self.pending = False
        self.bad = False

    def content_ready(self, frames):
        return not self.pending

    def __call__(self, stage, **feeds):
        x = feeds["audio"]
        self.inputs.append(x.size // 160)
        n = x.size // 320 - 1
        if self.bad and self.inputs[-1] < 60:
            return np.full((1,n,768),np.nan,'f')
        return np.broadcast_to(x[:, :n*320:320, None],(1,n,768)).copy()


class TestRollingCache(unittest.TestCase):
    def setUp(self):
        self.r = Extractor()
        self.audio = (1+np.arange(16_000*6,dtype='f')/16_000)[None]
        self.c = ContentCache(60,24,28,False)

    def run_window(self, i):
        offset = i*self.c.step*160
        x = self.audio[:,offset:offset+self.c.window*160]
        f = self.c.extract(x,self.r,self.r)
        # A shift-equivariant reference extractor must match exactly.
        np.testing.assert_array_equal(f[0,:,0],x[0,:-320:320])
        return f

    def test_refresh_counts(self):
        for mode, expected in (("original",[60]*8),("fast",[60]+[36]*7),
                               ("balanced",[60,36,36,36]*2),("quality",[60,36]*4)):
            self.r.inputs.clear()
            self.c.request(mode)
            for i in range(8):
                self.run_window(i)
            self.assertEqual(self.r.inputs,expected)
            self.assertEqual(self.c.status()["active"],mode)
            self.assertLessEqual(len(self.c._states),1)

    def test_grid_cache_and_reset(self):
        self.c = ContentCache(42,5,9,False)
        self.c.request("fast")
        for i in range(32):
            self.run_window(i)
        self.assertEqual(self.r.inputs[:4],[42,42,18,18])
        self.assertEqual(len(self.c._states),2)
        self.c.clear()
        self.run_window(33)
        self.assertEqual(self.r.inputs[-1],42)
        self.assertEqual(self.c.status()["active"],"fast")

    def test_quiet_and_first_onset_use_full_window(self):
        self.c.request("fast")
        for scale in (0.,10**(-85/20),10**(-65/20)):
            for amplitude in (.05,.02,scale,scale,.05,.03):
                x=np.full((1,60*160),amplitude,'f')
                self.c.extract(x,self.r,self.r)
            self.assertEqual(self.r.inputs[-5:], [36,60,60,60,36])

    def test_cancel_and_change_during_warmup(self):
        self.c.request("quality")
        self.r.pending=True
        self.run_window(0)
        self.assertEqual(self.c.status()["requested"],"quality")
        self.assertEqual(self.c.status()["active"],"original")
        self.c.request("original")
        self.r.pending=False
        self.run_window(1)
        self.assertEqual(self.c.status()["active"],"original")
        self.c.request("fast")
        self.run_window(2)
        self.run_window(3)
        self.assertEqual(self.r.inputs,[60,60,60,36])

    def test_same_block_fallback_and_disable(self):
        self.c.request("balanced")
        self.run_window(0)
        self.r.bad=True
        self.run_window(1)
        self.assertEqual(self.r.inputs,[60,36,60])
        self.assertFalse(self.c.status()["available"])
        self.assertEqual(self.c.status()["active"],"original")
        self.assertTrue(self.c.status()["error"])
        with self.assertRaises(ValueError):
            self.c.request("fast")
        self.c.request("original")

    def test_no_room_for_cache(self):
        e=LiteStream(None,block_ms=120,context_ms=0,fade_ms=20)
        self.assertFalse(e.content_status()["available"])
        with self.assertRaises(ValueError):
            e.set_content_profile("quality")

    def test_directml_lazy_single_session_and_fallback(self):
        with tempfile.TemporaryDirectory() as folder,patch("lite_engine.adapters",return_value=[]):
            r=Router({"hubert":Path(__file__)},"cpu",Path(folder),240,False,lambda _:None)
            r.routes["hubert"]=0
            short=Mock()
            short.run.return_value=[np.ones((1,17,768),'f')]
            with patch.object(r,"_open",return_value=short) as create:
                off=LiteStream(r)
                off.prepare_content_gpu(False)
                self.assertFalse(off.content_status()['available'])
                create.assert_not_called()
                on=LiteStream(r)
                on.prepare_content_gpu(True)
                self.assertTrue(on.content_status()['available'])
                r.prepare_short(36)
                for _ in range(12):
                    self.assertTrue(r.content_ready(36))
                    self.assertEqual(r.short_content(self.audio[:,:36*160]).shape,(1,17,768))
                create.assert_called_once()
            r.routes["hubert"]=None
            r.sessions["hubert"]=Mock()
            r.sessions["hubert"].run.return_value=[np.ones((1,17,768),'f')*2]
            self.assertEqual(float(r.short_content(self.audio[:,:36*160]).mean()),2.)
