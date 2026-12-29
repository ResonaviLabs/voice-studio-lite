"""Drive both callback directions without querying or opening system devices."""
import sys
from threading import Event, Thread, get_ident
import unittest
from unittest.mock import patch

import numpy as np

from audio_io import AudioLoop, _Clock, _Fifo, devices


class _Status:
    input_overflow = output_underflow = False


class _Stream:
    def __init__(self, owner, side, options):
        self.owner = owner
        self.side = side
        self.options = options
        self.active = self.closed = False

    def start(self):
        if self.owner.fail == self.side:
            raise OSError("start failed")
        self.active = True
        if self.side == "input":
            self.owner.running.set()
            self.owner.drive()

    def close(self):
        self.closed = True
        self.active = False


class _SoundDevice:
    class PortAudioError(Exception):
        pass

    hosts = [
        dict(name="MME", devices=[0, 1], default_input_device=0, default_output_device=1),
        dict(name="Windows WASAPI", devices=[2, 3, 4], default_input_device=4, default_output_device=3),
    ]
    endpoints = [
        dict(name="Mic", hostapi=0, max_input_channels=1, max_output_channels=0),
        dict(name="Cable", hostapi=0, max_input_channels=0, max_output_channels=1),
        dict(name="Mic", hostapi=1, max_input_channels=1, max_output_channels=0),
        dict(name="Cable", hostapi=1, max_input_channels=0, max_output_channels=2),
        dict(name="Mic", hostapi=1, max_input_channels=2, max_output_channels=0),
    ]

    def __init__(self):
        self.running = Event()
        self.fail = None
        self.drive = lambda: None

    def query_devices(self, device=None):
        return self.endpoints if device is None else self.endpoints[device]

    def query_hostapis(self, api=None):
        return self.hosts if api is None else self.hosts[api]

    @staticmethod
    def WasapiSettings(auto_convert):
        return auto_convert

    def check_input_settings(self, **kw):
        if kw["device"] == 4 and (kw["channels"] != 2 or not kw["extra_settings"]):
            raise self.PortAudioError("needs shared conversion and two channels")

    def check_output_settings(self, **kw):
        pass

    def InputStream(self, **kw):
        self.source = _Stream(self, "input", kw)
        return self.source

    def OutputStream(self, **kw):
        if hasattr(self, "sink") and not self.sink.closed:
            if self.fail == "monitor-open":
                raise self.PortAudioError("open failed")
            self.monitor = _Stream(self, "monitor", kw)
            return self.monitor
        self.sink = _Stream(self, "output", kw)
        return self.sink

    def record(self, x):
        self.source.options["callback"](x, len(x), None, _Status())

    def play(self, n, monitor=False):
        stream = self.monitor if monitor else self.sink
        out = np.full((n, stream.options["channels"]), np.nan, np.float32)
        stream.options["callback"](out, n, None, _Status())
        return out


class TestAudioIO(unittest.TestCase):
    def setUp(self):
        self.sd = _SoundDevice()
        self.enterContext(patch.dict(sys.modules, sounddevice=self.sd))
        self.stop = Event()

    def test_list_endpoints_and_mme(self):
        inputs, outputs = devices()
        self.assertEqual(list(inputs.values()), [4, 2, 0])
        self.assertEqual(list(outputs.values()), [3, 1])
        self.sd.drive = self.stop.set
        AudioLoop(0, 1, 480, lambda x: x).run(self.stop)
        for stream in (self.sd.source, self.sd.sink):
            self.assertIsNone(stream.options["extra_settings"])
            self.assertEqual(stream.options["channels"], 1)
            self.assertTrue(stream.closed)

    def test_independent_packet_sizes_and_starvation(self):
        owner = get_ident()
        mic = np.column_stack([np.full(1920, .6, np.float32), np.full(1920, .4, np.float32)])
        calls = []

        def drive():
            self.assertFalse(self.sd.play(240).any())  # startup is not a dropout
            for part in np.split(mic, [240, 900, 1300]):
                self.sd.record(part)

        def process(x):
            self.assertEqual(get_ident(), owner)
            self.assertEqual(x.shape, (960,))
            np.testing.assert_allclose(x, .5)
            calls.append(x.copy())
            if len(calls) == 2:
                self.assertEqual(loop.underruns, 0)
                np.testing.assert_array_equal(self.sd.play(480), 0)
                np.testing.assert_allclose(self.sd.play(720), .25)
                last = self.sd.play(480)
                np.testing.assert_allclose(last[:240], .25)
                np.testing.assert_array_equal(last[240:], 0)
                self.sd.play(480)
                self.stop.set()
            return x * .5

        self.sd.drive = drive
        loop = AudioLoop(4, 3, 960, process)
        loop.run(self.stop)
        self.assertEqual(len(calls), 2)
        self.assertTrue(self.sd.source.options["extra_settings"])
        self.assertIsNone(self.sd.sink.options["extra_settings"])
        self.assertEqual(self.sd.sink.options["samplerate"], 48000)
        self.assertEqual(loop.underruns, 1)
        self.assertEqual(loop.drops, 0)
        self.assertEqual(loop.peak, .25)
        self.assertTrue(self.sd.source.closed and self.sd.sink.closed)

    def test_failure_paths_always_close(self):
        for failure in ("input", "output", "model", "callback"):
            with self.subTest(failure=failure):
                self.sd.fail = failure
                data = np.zeros((480, 1) if failure != "callback" else (480,), np.float32)
                self.sd.drive = lambda: self.sd.record(data)
                loop = AudioLoop(2, 3, 480, lambda x: np.full_like(x, np.inf))
                with self.assertRaises((OSError, ValueError, RuntimeError)):
                    loop.run(self.stop)
                self.assertTrue(self.sd.source.closed and self.sd.sink.closed)

    def test_monitor_plays_converted_audio_with_live_local_gain(self):
        def drive():
            self.assertFalse(self.sd.play(240, monitor=True).any())
            self.sd.record(np.full((1440, 1), .25, np.float32))

        calls = 0

        def process(x):
            nonlocal calls
            calls += 1
            if calls == 2:
                np.testing.assert_array_equal(self.sd.play(480, monitor=True), 0)
                np.testing.assert_allclose(self.sd.play(120, monitor=True), .125)
                loop.monitor_gain = 3.
                np.testing.assert_allclose(self.sd.play(360, monitor=True), 1.)
                self.sd.play(480, monitor=True)
                self.sd.play(480, monitor=True)  # one uninterrupted starvation
                self.assertEqual(loop.monitor_underruns, 1)
                np.testing.assert_array_equal(self.sd.play(480), 0)
                np.testing.assert_allclose(self.sd.play(480), .5)
            if calls == 3:
                loop.monitor_gain = 0.
                np.testing.assert_array_equal(self.sd.play(480, monitor=True), 0)
                np.testing.assert_allclose(self.sd.play(480), .5)
                self.stop.set()
            return x * 2

        self.sd.drive = drive
        loop = AudioLoop(2, 1, 480, process, monitor_id=3, monitor_gain=.25)
        loop.run(self.stop)
        self.assertEqual(calls, 3)
        self.assertEqual(self.sd.monitor.options["channels"], 2)
        self.assertEqual(self.sd.monitor.options["samplerate"], 48000)
        self.assertEqual(loop.underruns, 0)
        self.assertEqual(loop.monitor_error, "")
        self.assertTrue(self.sd.monitor.closed)

    def test_duplicate_monitor_is_skipped(self):
        self.sd.drive = self.stop.set
        loop = AudioLoop(2, 3, 480, lambda x: x, monitor_id=3)
        loop.run(self.stop)
        self.assertFalse(hasattr(self.sd, "monitor"))
        self.assertTrue(self.sd.sink.closed)
        self.assertIn("같은 장치", loop.monitor_error)

    def test_monitor_failures_leave_main_output_running(self):
        for failure in ("settings", "monitor-open", "monitor", "disconnect", "callback"):
            with self.subTest(failure=failure):
                self.stop.clear()
                self.sd.fail = failure
                self.sd.drive = lambda: self.sd.record(np.ones((1440, 1), np.float32))
                calls = 0

                def process(x):
                    nonlocal calls
                    calls += 1
                    if calls == 1 and failure == "disconnect":
                        self.sd.monitor.active = False
                    if calls == 2:
                        if failure == "callback":
                            loop.monitor_gain = float("nan")
                            self.assertFalse(self.sd.play(960, monitor=True).any())
                        np.testing.assert_array_equal(self.sd.play(480), 0)
                    if calls == 3:
                        self.assertTrue(self.sd.sink.active)
                        np.testing.assert_allclose(self.sd.play(960), .75)
                        self.assertTrue(loop.monitor_error)
                        if failure in ("monitor", "disconnect", "callback"):
                            self.assertTrue(self.sd.monitor.closed)
                        self.stop.set()
                    return x * .75

                loop = AudioLoop(2, 3, 480, process, monitor_id=2 if failure == "settings" else 1)
                loop.run(self.stop)
                self.assertEqual(calls, 3)
                self.assertEqual((loop.underruns, loop.drops), (0, 0))
                self.assertTrue(self.sd.source.closed and self.sd.sink.closed)

    def test_stalled_monitor_keeps_recent_audio_without_filling_the_main_fifo(self):
        sample = np.full((480, 1), .1, np.float32)
        self.sd.drive = lambda: self.sd.record(sample)
        calls = 0

        def process(x):
            nonlocal calls
            calls += 1
            if calls > 1:
                # Keep the initial cushion on the main stream so only the
                # independently stalled monitor has to correct its clock.
                np.testing.assert_allclose(self.sd.play(480), (calls - 2) / 32)
            if calls == 25:
                # The monitor never read. It can only hold eleven 10 ms blocks.
                queued = self.sd.play(11 * 480, monitor=True)
                self.assertGreater(queued[0, 0], .35)
                self.assertAlmostEqual(queued[-1, 0], 24 / 32)
                self.stop.set()
            else:
                self.sd.record(sample)
            return np.full_like(x, calls / 32)

        loop = AudioLoop(2, 3, 480, process, monitor_id=1)
        loop.run(self.stop)
        self.assertEqual((loop.underruns, loop.drops), (0, 0))
        self.assertFalse(loop.monitor_error)

    def test_monitor_callback_timeout_does_not_stop_active_main_streams(self):
        now = 0.
        sample = np.full((480, 1), .5, np.float32)
        self.sd.drive = lambda: self.sd.record(sample)

        def process(x):
            nonlocal now
            if now > 3:
                self.assertTrue(loop.monitor_error)
                self.assertTrue(self.sd.monitor.closed)
                self.assertTrue(self.sd.sink.active)
                self.stop.set()
            else:
                now += 1
                self.sd.play(480)
                self.sd.record(sample)
            return x

        loop = AudioLoop(2, 3, 480, process, monitor_id=1)
        with patch("audio_io.perf_counter", side_effect=lambda: now):
            loop.run(self.stop)

    def test_long_idle_preserves_first_voiced_block_for_both_clocks(self):
        # 100 ms input blocks. An active inference takes 70 ms, a gated
        # block takes 1 ms. Simulate 80 seconds with opposite device drift.
        b, now, calls, previous_ms = 4800, 0., 0, 0
        silence = np.zeros(b, np.float32)
        speech = np.full(b, .5, np.float32)
        self.sd.drive = lambda: self.sd.record(speech[:, None])

        def process(x):
            nonlocal now, calls, previous_ms
            calls += 1
            self.assertEqual(loop.last_idle_block, 3 <= calls <= 802)
            self.assertFalse(loop.idle_block)
            idle = 2 <= calls <= 801
            cost_ms = 1 if idle else 70
            if calls > 1:
                elapsed = b + (cost_ms - previous_ms) * 48
                for monitor, drift in ((False, 1), (True, -1)):
                    out = self.sd.play(elapsed + drift, monitor=monitor)
                    if 4 <= calls <= 802:
                        self.assertFalse(out.any())
                    if calls == 803:
                        # Both independent devices play the start of speech.
                        self.assertEqual(out[-1, 0], .5)
                        self.assertEqual(out[0, 0], 0)
            if calls == 802:
                self.assertAlmostEqual(loop.buffer_ms, 20 + 69, delta=2)
            if calls == 803:
                self.assertAlmostEqual(loop.buffer_ms, 20, delta=2)
                self.stop.set()
            else:
                self.sd.record(silence[:, None])
            previous_ms = cost_ms
            now += cost_ms / 1000
            if idle:
                loop.idle_block = True
            return silence if idle else speech

        loop = AudioLoop(2, 3, b, process, monitor_id=1)
        with patch("audio_io.perf_counter", side_effect=lambda: now):
            loop.run(self.stop)
        self.assertEqual(loop.cushion_ms, 20)
        self.assertEqual((loop.underruns, loop.monitor_underruns, loop.drops), (0, 0, 0))
        self.assertEqual(loop.over_budget, 0)
        self.assertFalse(loop.monitor_error)

    def test_actual_depth_over_budget_and_output_drop_events(self):
        now, calls = 0., 0
        mic = np.ones((480, 1), np.float32)
        self.sd.drive = lambda: self.sd.record(mic)

        def process(x):
            nonlocal now, calls
            calls += 1
            if calls == 2:
                self.assertEqual(loop.buffer_ms, 10)
                self.sd.play(720)
            elif calls == 3:
                self.assertEqual(loop.buffer_ms, 5)
                self.assertEqual(loop.cushion_ms, 10)
                self.assertEqual(loop.over_budget, 1)
            if calls == 16:
                self.stop.set()
            else:
                self.sd.record(mic)
            now += .012 if calls == 2 else .003
            return x

        loop = AudioLoop(2, 3, 480, process)
        with patch("audio_io.perf_counter", side_effect=lambda: now):
            loop.run(self.stop)
        self.assertEqual(loop.over_budget, 1)
        self.assertEqual(loop.capture_drops, 0)
        self.assertGreater(loop.playback_drops, 0)
        self.assertEqual(loop.drops, loop.playback_drops)

    def test_stop_while_waiting_for_capture(self):
        worker = Thread(target=AudioLoop(2, 3, 480, lambda x: x).run, args=(self.stop,))
        worker.start()
        self.assertTrue(self.sd.running.wait(2))
        self.stop.set()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertTrue(self.sd.source.closed and self.sd.sink.closed)

    def test_capture_overload_reports_drop_and_forwards_recent_audio(self):
        x = np.linspace(0, 1, 4800, dtype=np.float32)[:, None]

        def drive():
            producer = Thread(target=self.sd.record, args=(x,))
            producer.start()
            producer.join(2)
            self.assertFalse(producer.is_alive())

        def process(block):
            np.testing.assert_array_equal(block, x[-2400:-1920, 0])
            self.stop.set()
            return block

        self.sd.drive = drive
        loop = AudioLoop(2, 3, 480, process)
        loop.run(self.stop)
        self.assertEqual(loop.drops, 1)
        self.assertEqual((loop.capture_drops, loop.playback_drops), (1, 0))

    def test_bounded_fifo_keeps_latest(self):
        ring = _Fifo(8)
        x = np.arange(20, dtype=np.float32)
        self.assertEqual(ring.push(x[:6]), 0)
        dst = np.empty(8, np.float32)
        self.assertEqual(ring.pull(dst, exact=True), 0)
        self.assertEqual(ring.pull(dst[:4]), 4)
        self.assertEqual(ring.push(x[6:14]), 2)
        self.assertEqual(ring.pull(dst), 8)
        np.testing.assert_array_equal(dst, x[6:14])
        self.assertEqual(ring.push(x), 12)
        self.assertEqual(ring.pull(dst), 8)
        np.testing.assert_array_equal(dst, x[-8:])

    def test_cushion_for_processing_jitter(self):
        for block, cost, ms in [(960, 2, 10), (11520, 14, 20), (11520, 165, 50), (11520, 502, 60)]:
            clock = _Clock(block)
            clock.prime(cost)
            self.assertEqual(clock.target, ms*48)

    def test_clock_tracks_both_directions(self):
        x = np.ones(11520, np.float32)
        for drift in (-2, 2):
            clock = _Clock(x.size)
            buffered = clock.target
            for _ in range(300):
                y = clock.adjust(x, buffered)
                buffered += y.size - x.size + drift
                self.assertLessEqual(abs(y.size - x.size), 12)
                self.assertEqual(y.dtype, x.dtype)
            self.assertLess(abs(buffered - clock.target), 60)


if __name__ == "__main__":
    unittest.main()
