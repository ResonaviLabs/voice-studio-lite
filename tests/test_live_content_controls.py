"""The Lite stream restores and exchanges profile indices without reopening audio."""
from queue import Queue
from threading import Event
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from lite_worker import run
from live_controls import Controls, CONTENT_PROFILES


class LiveContentTests(unittest.TestCase):
    def test_control_mapping_accepts_old_numeric_snapshots(self):
        self.assertEqual(Controls(*Controls()[:13]).content_profile, "original")
        self.assertEqual(Controls(*Controls(content_index=2)[:14]).content_profile, "fast")
        for i, name in enumerate(CONTENT_PROFILES):
            self.assertEqual(Controls(content_index=float(i)).content_profile, name)
        for i in (-1, 1.5, 4, float("nan")):
            self.assertEqual(Controls(content_index=i).content_profile, "original")

    def worker(self, rvc=True, gpu=False, saved=0, backend="resonavi"):
        selection = "original"
        engine = Mock(rate=48000, skipped_last=False, latency_samples=0)
        engine.process.side_effect = lambda x, pitch, formant: x
        def select(profile):
            nonlocal selection
            if profile == "fast":
                raise ValueError("No longer available")
            selection = profile
        engine.set_content_profile.side_effect = select
        engine.content_status.side_effect = lambda: dict(available=True, active=selection,
            requested=selection, enabled_profiles=list(CONTENT_PROFILES), error="")
        route = Mock(economy=False) if rvc else None
        if route:
            route.summary.return_value = {"발음": "CPU"}
        params, events = list(Controls(content_index=saved)), Queue()
        loop = Mock(output_backend=backend, output_reason="사용자 선택",
                    monitor_error="", capture_drops=0, process_ms=1, underruns=0, drops=0, peak=0.,
                    buffer_ms=1., monitor_underruns=0, over_budget=0, last_idle_block=False)
        def open_loop(mic, out, length, convert, **kwargs):
            if rvc:
                engine.prepare_content_gpu.assert_called_once_with(gpu)
                if saved:
                    engine.set_content_profile.assert_called_once_with(CONTENT_PROFILES[saved])
            def feed(stop):
                x = np.zeros(length, dtype=np.float32)
                for i, idx in enumerate([0, 1, 1, 2, 2, 3, 0]):
                    params[:] = Controls(pitch=i, content_index=idx)
                    self.assertIs(convert(x), x)
            loop.run.side_effect = feed
            return loop
        req = dict(model="model.pth" if rvc else "voice.toml", block=240, cache=".", mode="cpu",
                   voice=0, check=False, input="mic", output="out")
        if gpu:
            req["content_gpu"] = True
        with patch("lite_engine.prepare", return_value=(engine, route)), \
             patch("audio_io.devices", return_value=({"mic": 0}, {"out": 1})), \
             patch("audio_io.AudioLoop", side_effect=open_loop) as audio:
            run(req, Event(), params, events)
        self.assertEqual(audio.call_count, 1)
        self.assertFalse(any(kind == "error" for kind, _ in events.queue), list(events.queue))
        self.assertEqual(engine.process.call_count, 7)
        labels = [v for k, v in events.queue if k == "route"]
        self.assertEqual(len(labels), 1)
        self.assertTrue(labels[0].startswith("Resonavi Audio" if backend == "resonavi"
                                            else "기존 출력 (사용자 선택)"))
        return engine, [v for k, v in events.queue if k == "contentvec"]

    def test_legacy_output_reason_is_reported(self):
        self.worker(backend="legacy")

    def test_worker_sends_only_changes_and_recovers_rejected_request(self):
        engine, states = self.worker()
        self.assertEqual(engine.set_content_profile.call_args_list,
                         [call("balanced"), call("fast"), call("quality"), call("original")])
        self.assertEqual([s["selection"] for s in states], [*CONTENT_PROFILES, "original"])
        self.assertEqual([s["active"] for s in states],
                         ["original", "balanced", "balanced", "quality", "original"])

    def test_gpu_prepares_once_before_audio(self):
        engine, _ = self.worker(gpu=True)
        engine.prepare_content_gpu.assert_called_once_with(True)

    def test_restore_before_capture_and_first_acknowledgement(self):
        _, states = self.worker(saved=3)
        self.assertEqual((states[0]["selection"], states[0]["active"]), ("quality", "quality"))
        _, states = self.worker(saved=2)
        self.assertEqual((states[0]["selection"], states[0]["active"]), ("fast", "original"))

    def test_no_profile_access_on_beatrice(self):
        engine, states = self.worker(False, gpu=True)
        self.assertFalse(states)
        engine.prepare_content_gpu.assert_not_called()
        engine.set_content_profile.assert_not_called()
        engine.content_status.assert_not_called()
