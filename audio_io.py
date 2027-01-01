"""Independent shared 48 kHz streams. No audio callback runs inference."""
from contextlib import ExitStack
from math import isfinite
import os
from threading import Event, Lock
from time import perf_counter

import numpy as np


_RATE = 48000


def _next_due(previous, receipt, interval):
    """Follow the Voice SDK capture clock, including unflagged discontinuities."""
    if not previous or not receipt:
        return receipt
    expected = previous + interval
    offset = receipt - expected
    if abs(offset) >= 2 * interval:
        return receipt
    # Truncate toward zero like C++ even when the packet was slightly early.
    return expected + int(offset / 64)


def devices() -> tuple[dict[str, int], dict[str, int]]:
    """List WASAPI first, followed by selectable MME compatibility endpoints."""
    import sounddevice as sd

    hosts = sd.query_hostapis()
    endpoints = sd.query_devices()

    def choices(side):
        labels = {}
        for api in ("WASAPI", "MME"):
            for host in hosts:
                if api not in host["name"].upper():
                    continue
                default = host[f"default_{side}_device"]
                for i in sorted(host["devices"], key=lambda i: i != default):
                    device = endpoints[i]
                    if device[f"max_{side}_channels"] > 0:
                        labels[f"{device['name']} [{api} #{i}]"] = i
        return labels

    return choices("input"), choices("output")


def _settings(sd, device, side):
    info = sd.query_devices(device)
    wasapi = "WASAPI" in sd.query_hostapis(info["hostapi"])["name"].upper()
    maximum = info[f"max_{side}_channels"]
    options = [1, 2] if side == "input" else [2, 1]
    check = sd.check_input_settings if side == "input" else sd.check_output_settings
    error = None
    for convert in ([False, True] if wasapi else [False]):
        for channels in options:
            if channels > maximum:
                continue
            args = dict(device=device, samplerate=_RATE, channels=channels, dtype="float32",
                        extra_settings=sd.WasapiSettings(auto_convert=True) if convert else None)
            try:
                check(**args)
            except sd.PortAudioError as exc:
                error = exc
            else:
                return dict(**args, blocksize=0, latency="low")
    raise ValueError(f"{info['name']} · {side} 48000 Hz 지원 여부를 확인하세요. {error or ''}") from error


class _Fifo:
    """Preallocated mono ring. Locks cover at most two copies, never processing."""

    def __init__(self, capacity):
        self._data = np.empty(capacity, np.float32)
        self._head = self._size = self.before_push = 0
        self.receipt = self.completed_100ns = 0
        self._lock = Lock()

    def available(self):
        with self._lock:
            return self._size

    def push(self, x, *, receipt=0):
        """On overload retain the freshest audio and report discarded samples."""
        cap = self._data.size
        with self._lock:
            self.before_push = self._size
            excess = max(0, self._size + x.size - cap)
            discard = min(excess, self._size)
            self._head = (self._head + discard) % cap
            self._size -= discard
            x = x[-cap:]
            start = (self._head + self._size) % cap
            first = min(x.size, cap - start)
            self._data[start:start + first] = x[:first]
            self._data[:x.size - first] = x[first:]
            self._size += x.size
            self.receipt = receipt
            return excess

    def pull(self, dst, exact=False):
        with self._lock:
            n = min(dst.size, self._size)
            if exact and n < dst.size:
                return 0
            first = min(n, self._data.size - self._head)
            dst[:first] = self._data[self._head:self._head + first]
            dst[first:n] = self._data[:n - first]
            self._head = (self._head + n) % self._data.size
            self._size -= n
            if self.receipt:
                # The last packet can span blocks. Estimate the end of the
                # block just read using the remaining samples under this lock.
                self.completed_100ns = max(0, self.receipt - self._size * 10_000_000 // _RATE)
            else:
                self.completed_100ns = 0
            return n


class _Clock:
    """Slowly restore the playback cushion when device sample clocks disagree."""

    def __init__(self, block):
        self.target = min(960, max(480, block // 10))  # 10–20 ms
        self._error = self._fraction = 0.
        self._positions = np.arange(block)

    def prime(self, ms):
        # Longer inference is more sensitive to scheduling jitter. Reserve roughly
        # 1/4 of the initial cost in 10 ms steps, without growing the queue later.
        extra = min(6, int(np.ceil(ms / 40))) * 480
        self.target = max(self.target, extra)

    def adjust(self, x, buffered, reserve=0):
        # Smooth ordinary callback/inference jitter over about one second.
        self._error += min(1., x.size / _RATE) * (self.target + reserve - buffered - self._error)
        self._fraction += x.size * max(-.001, min(.001, self._error / (4 * _RATE)))
        delta = int(self._fraction)
        if not delta:
            return x
        self._fraction -= delta
        pos = np.linspace(0, x.size - 1, x.size + delta)
        return np.interp(pos, self._positions, x).astype(np.float32)


class _Playback:
    """A single output endpoint with its own callback cadence and drift."""

    def __init__(self, block, capacity):
        self.clock = _Clock(block)
        self.fifo = _Fifo(capacity + 6 * 480)
        self.playing = self.starved = False
        self._active_ms = 0.

    def feed(self, samples, process_ms, idle=False):
        if not idle:
            self._active_ms = process_ms
        if not self.playing:
            self.clock.prime(process_ms)
            self.fifo.push(np.zeros(self.clock.target, np.float32))
        else:
            # A skipped inference delivers silence early. Preserve that lead
            # during long pauses so the first voiced inference can spend it.
            # No extra padding is added to the stream.
            reserve = min(samples.size, max(0, round((self._active_ms - process_ms) * 48))) if idle else 0
            samples = self.clock.adjust(samples, self.fifo.available(), reserve)
        dropped = self.fifo.push(samples)
        self.playing = True
        return dropped

    def render(self, out, frames, status, gain=1.0):
        out.fill(0)
        if not self.playing:
            return False
        n = self.fifo.pull(out[:, 0])
        if gain != 1.0:
            if not isfinite(gain) or gain < 0:
                raise ValueError("모니터 음량을 확인하세요.")
            out[:n, 0] *= gain
            if gain > 1.0:
                np.clip(out[:n, 0], -1., 1., out=out[:n, 0])
        if out.shape[1] > 1:
            out[:n, 1] = out[:n, 0]
        underrun = (n < frames and not self.starved) or status.output_underflow
        self.starved = n < frames
        return underrun


class AudioLoop:
    """Call run(stop) on the model's owner thread. Stats can be polled by the UI.

    After a normal first inference, process() can set idle_block on a skipped
    block. It must still return one complete block of silence.
    """

    def __init__(self, input_id, output_id, block_samples, process, *,
                 monitor_id: int | None = None, monitor_gain: float = 1.0):
        self.input_id = int(input_id)
        self.output_id = int(output_id)
        self.monitor_id = int(monitor_id) if monitor_id is not None else None
        self.monitor_gain = float(monitor_gain)
        self.monitor_underruns = 0
        self.monitor_error = ""
        self.block_samples = int(block_samples)
        self.output_backend = self.output_reason = ""
        self.output_stats = {}
        if self.block_samples < 2:
            raise ValueError("Invalid audio block length")
        self.process = process
        self.cushion_ms = 0
        self.buffer_ms = 0.
        self.last_idle_block = self.idle_block = False
        self.over_budget = self.underruns = self.capture_drops = self.playback_drops = 0
        self.process_ms = self.peak = 0.

    @property
    def drops(self):
        return self.capture_drops + self.playback_drops

    def run(self, stop: Event):
        import sounddevice as sd

        if stop.is_set():
            return
        mic = _settings(sd, self.input_id, "input")
        block = self.block_samples
        # Allow one waiting block, with room for host-sized packets even when
        # the model runs on 10 ms blocks. A stalled model cannot accumulate lag.
        capacity = block + max(block, 4 * 480)
        capture = _Fifo(capacity)
        self.output_backend = "legacy"
        self.output_reason = ""
        self.output_stats = {}
        native = None
        monitor = None
        ready = Event()
        callback_error = None
        self.monitor_underruns = 0
        self.monitor_error = ""
        self.cushion_ms = 0
        self.buffer_ms = 0.
        self.last_idle_block = self.idle_block = False
        self.over_budget = self.underruns = self.capture_drops = self.playback_drops = 0
        self.process_ms = self.peak = 0.

        def record(data, frames, timing, status):
            nonlocal callback_error, last_input
            try:
                last_input = perf_counter()
                receipt = native.now() if native else 0
                mono = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
                if capture.push(mono, receipt=receipt) or status.input_overflow:
                    self.capture_drops += 1
            except Exception as exc:
                callback_error = exc
            ready.set()

        def play(out, frames, timing, status):
            nonlocal callback_error, last_output
            try:
                last_output = perf_counter()
                if playback.render(out, frames, status):
                    self.underruns += 1
            except Exception as exc:
                callback_error = exc
                ready.set()

        def listen(out, frames, timing, status):
            nonlocal last_monitor
            try:
                last_monitor = perf_counter()
                if self.monitor_error:
                    out.fill(0)
                elif preview.render(out, frames, status, self.monitor_gain):
                    self.monitor_underruns += 1
            except Exception as exc:
                out.fill(0)
                self.monitor_error = f"모니터링 중단 · {exc}"
                ready.set()

        def close_monitor():
            nonlocal monitor
            if monitor is not None:
                try:
                    monitor.close()
                except Exception as exc:
                    if not self.monitor_error:
                        self.monitor_error = f"모니터 종료 오류 · {exc}"
                monitor = None

        def poll_output(*, check_device=True):
            stats = native.poll(check_device=check_device)
            self.underruns = stats.underruns
            self.playback_drops = stats.drops
            self.cushion_ms = stats.target_frames / 48
            self.buffer_ms = stats.queued_frames / 48

        def close_output(exc_type, exc, tb):
            try:
                # Preserve the final device status even after a disconnect.
                poll_output(check_device=False)
                self.output_stats = native.snapshot()
            except Exception:
                # A secondary diagnostics error must not mask the stream failure.
                if exc_type is None:
                    raise
            finally:
                native.close()

        # Register close before starting either stream, including partial
        # startup failures. Closing an active stream discards pending audio.
        with ExitStack() as stack:
            if os.environ.get("RESONAVI_LITE_OUTPUT", "").strip().lower() == "legacy":
                self.output_reason = "사용자 선택"
            else:
                try:
                    from lite_audio import ResonaviOutput
                    native = ResonaviOutput.open(sd, self.output_id, block)
                except RuntimeError as exc:
                    self.output_reason = str(exc)
                except (ImportError, OSError, AttributeError):
                    self.output_reason = "Audio DLL 로드 실패"
            if native:
                stack.push(close_output)
                self.output_backend = "resonavi"
                due = losses = 0
                interval = block * 10_000_000 // _RATE
            else:
                speakers = _settings(sd, self.output_id, "output")
                playback = _Playback(block, capacity)
                output = sd.OutputStream(callback=play, **speakers)
                stack.callback(output.close)
            if stop.is_set():
                return
            source = sd.InputStream(callback=record, **mic)
            stack.callback(source.close)
            if stop.is_set():
                return
            if self.monitor_id == self.output_id:
                self.monitor_error = "변환 출력과 같은 장치라 모니터링을 생략했어요."
            elif self.monitor_id is not None:
                try:
                    options = _settings(sd, self.monitor_id, "output")
                    preview = _Playback(block, capacity)
                    monitor = sd.OutputStream(callback=listen, **options)
                    stack.callback(close_monitor)
                    last_monitor = perf_counter()
                    monitor.start()
                except Exception as exc:
                    self.monitor_error = f"모니터링 시작 실패 · {exc}"
                    close_monitor()
            last_input = last_output = perf_counter()
            if not native:
                output.start()
            if stop.is_set():
                return
            source.start()
            x = np.empty(block, np.float32)
            while not stop.is_set():
                ready.clear()
                if callback_error is not None:
                    raise RuntimeError(f"오디오 처리 오류 · {callback_error}") from callback_error
                now = perf_counter()
                if (not source.active or now - last_input > 3 or
                        (not native and (not output.active or now - last_output > 3))):
                    raise RuntimeError("오디오 장치가 응답하지 않습니다. 연결을 확인하세요.")
                if monitor is not None:
                    try:
                        if not self.monitor_error and (not monitor.active or perf_counter() - last_monitor > 3):
                            self.monitor_error = "모니터 장치가 응답하지 않아 모니터링을 중단했어요."
                    except Exception as exc:
                        self.monitor_error = f"모니터 연결 오류 · {exc}"
                    if self.monitor_error:
                        close_monitor()
                if not capture.pull(x, exact=True):
                    if not ready.wait(.05) and native and not stop.is_set():
                        # A lost render device can coincide with stalled input.
                        native.poll()
                    continue
                # The stats read in process() describe the previously completed block.
                self.last_idle_block = self.idle_block
                self.idle_block = False
                if native:
                    if self.capture_drops != losses:
                        due, losses = 0, self.capture_drops
                    due = _next_due(due, capture.completed_100ns, interval)
                    started = native.now()
                start = perf_counter()
                y = np.asarray(self.process(x), dtype=np.float32)
                self.process_ms = (perf_counter() - start) * 1000
                if self.process_ms > block / 48:
                    self.over_budget += 1
                if y.shape != x.shape or not np.isfinite(y).all():
                    raise ValueError("변환 출력의 길이 또는 샘플 값이 올바르지 않습니다.")
                if stop.is_set():
                    break
                y = np.clip(y, -1., 1.)
                self.peak = float(np.max(np.abs(y)))
                if native:
                    poll_output()
                    if native.submit(y, min(due, started), started) is False:
                        # Keep the pre-submit depth, but report this rejection
                        # on the next UI tick. The next poll replaces the count.
                        self.playback_drops += 1
                else:
                    if playback.feed(y, self.process_ms, self.idle_block):
                        self.playback_drops += 1
                    self.buffer_ms = playback.fifo.before_push / 48
                    self.cushion_ms = playback.clock.target // 48
                if monitor is not None and not self.monitor_error:
                    try:
                        preview.feed(y, self.process_ms, self.idle_block)
                    except Exception as exc:
                        self.monitor_error = f"모니터 처리 오류 · {exc}"
                        close_monitor()
