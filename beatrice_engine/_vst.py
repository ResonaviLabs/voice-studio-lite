"""Headless Windows x64 host for the pinned Beatrice VST3, not a general VST host."""
from __future__ import annotations

import ctypes as c
from contextlib import ExitStack
import hashlib
from pathlib import Path
import struct
import sys
import threading
from uuid import UUID
import weakref

import numpy as np


# Win64 VST3 interface definitions: steinbergmedia/vst3_pluginterfaces.
_COMPONENT = UUID("E831FF31-F2D5-4301-928E-BBEE25697802").bytes_le
_PROCESSOR = UUID("42043F99-B7DA-453C-A569-E79D9AAEC33D").bytes_le
_BEATRICE = UUID("B0EABF53-EAA9-4CC0-8F52-C9959D91057B").bytes_le
_SHA256 = "95e8ac679b9bd0bfed0c89e55bae0667962a4f4b963089216b45cc1d1ba56342"
_BLOCK = 2048
_P, _I, _D = c.c_void_p, c.c_int32, c.c_double
_PI = c.POINTER(_I)
_lifecycle = threading.RLock()


class _Setup(c.Structure):
    _fields_ = [("mode", _I), ("format", _I), ("maximum", _I), ("rate", _D)]


class _Bus(c.Structure):
    _fields_ = [("channels", _I), ("silence", c.c_uint64), ("buffers", c.POINTER(_P))]


class _Data(c.Structure):
    _fields_ = [
        ("mode", _I), ("format", _I), ("frames", _I), ("nIn", _I), ("nOut", _I),
        ("inputs", c.POINTER(_Bus)), ("outputs", c.POINTER(_Bus)),
        ("params", _P), ("outParams", _P), ("events", _P), ("outEvents", _P),
        ("context", _P),
    ]


def _method(obj, slot, *args):
    table = c.cast(obj, c.POINTER(c.POINTER(_P))).contents
    return c.WINFUNCTYPE(_I, _P, *args)(table[slot])


def _check(result, name):
    if result:
        raise RuntimeError(f"Beatrice VST3 {name} failed (0x{result & 0xffffffff:08x})")


def _callback_interface(*callbacks):
    # These synchronous, borrowed objects never escape setState/process. This
    # exact build only uses IBStream.read and the read-only parameter methods.
    table = (_P * (3 + len(callbacks)))(None, None, None, *(c.cast(fn, _P) for fn in callbacks))
    return c.pointer(c.cast(table, _P))


def _preset(path: Path, voice: int):
    # Beatrice 2.0.0-rc.3 parameter_state.cc (int16 ID, int32 variant,
    # payload). Ask for latency so we can detect a silent load failure. Its
    # unloaded processor reports zero even when setState returns success.
    name = str(path).encode("utf-8")
    body = (struct.pack("<hii", 1, 2, len(name)) + name
            + struct.pack("<hii", 2, 0, voice)
            + struct.pack("<hii", 43, 0, 1))
    data = struct.pack("<i", len(body)) + body
    offset = 0

    @c.WINFUNCTYPE(_I, _P, _P, _I, _PI)
    def read(_, buf, size, count):
        nonlocal offset
        if size < 0 or offset + size > len(data):
            return 1
        c.memmove(buf, data[offset:offset + size], size)
        if count:
            count[0] = size
        offset += size
        return 0

    return _callback_interface(read)


def _queue(param: int, values):
    # One IParamValueQueue with one point at the start of the buffer.
    @c.WINFUNCTYPE(_I, _P, _I, _PI, c.POINTER(_D))
    def get_point(_, index, offset, value):
        offset[0], value[0] = 0, values[param - 3]
        return 0

    one = c.WINFUNCTYPE(_I, _P)(lambda _: 1)
    param_id = c.WINFUNCTYPE(_I, _P)(lambda _: param)
    return _callback_interface(param_id, one, get_point)


def _changes(values):
    # IDs and normalization follow the VST3 parameter schema.
    queues = (_queue(3, values), _queue(4, values))
    count = c.WINFUNCTYPE(_I, _P)(lambda _: len(queues))
    get_queue = c.WINFUNCTYPE(_P, _P, _I)(lambda _, index: c.addressof(queues[index].contents))
    return _callback_interface(count, get_queue)


def _dispose(stack: ExitStack):
    with _lifecycle:
        stack.close()


def _load_plugin(plugin: Path, stack: ExitStack):
    if not hasattr(c, "WinDLL") or c.sizeof(_P) != 8:
        raise RuntimeError("Beatrice 2에는 Windows 10/11 x64와 64비트 Python이 필요합니다.")
    if not c.windll.kernel32.IsProcessorFeaturePresent(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
        # This Windows feature query is supported starting with version 2004.
        if sys.getwindowsversion().build < 19041:
            raise RuntimeError("이 Windows 버전에서는 Beatrice 2에 필요한 AVX2 지원을 확인할 수 없어요. "
                               "Windows 10 버전 2004(빌드 19041) 이상 또는 Windows 11로 업데이트하세요.")
        raise RuntimeError("이 PC에서 AVX2 지원이 감지되지 않았어요. Beatrice 2는 AVX2 지원 CPU가 필요해요. "
                           "RVC 모델을 선택해 성능 검사를 해 보세요.")
    digest = hashlib.sha256()
    with plugin.open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != _SHA256:
        raise RuntimeError("Expected the original Windows Beatrice 2.0.0-rc.3 VST3")
    dll = c.WinDLL(str(plugin), winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    free = c.windll.kernel32.FreeLibrary
    stack.callback(free, _P(dll._handle))
    dll.InitDll.restype = c.c_bool
    if not dll.InitDll():
        raise RuntimeError("Beatrice InitDll failed")
    stack.callback(dll.ExitDll)
    dll.GetPluginFactory.restype = _P
    factory = dll.GetPluginFactory()
    if not factory:
        raise RuntimeError("Beatrice VST3 factory unavailable")
    stack.callback(_method(factory, 2), factory)
    component = _P()
    create = _method(factory, 6, _P, _P, _P)
    _check(create(factory, _BEATRICE, _COMPONENT, c.byref(component)), "createInstance")
    stack.callback(_method(component, 2), component)
    _check(_method(component, 3, _P)(component, None), "initialize")
    stack.callback(_method(component, 4), component)
    processor = _P()
    query = _method(component, 0, _P, _P)
    _check(query(component, _PROCESSOR, c.byref(processor)), "queryInterface")
    stack.callback(_method(processor, 2), processor)
    return component, processor


class Beatrice:
    """Stateful 32-bit mono processor. Use as a context manager or call close()."""

    def __init__(self, plugin: Path, path: Path, rate: int, voice: int):
        self._lock = threading.Lock()
        self._closed = True
        self._last_params = (0.0, 0.0)
        self._tail = 0
        self.sample_rate = rate
        self.voice = voice
        with _lifecycle, ExitStack() as stack:
            component, proc = _load_plugin(plugin, stack)
            activate = _method(component, 10, _I, _I, _I, c.c_uint8)
            for direction in (0, 1):
                _check(activate(component, 0, direction, 0, 1), "activateBus")
                stack.callback(activate, component, 0, direction, 0, 0)
            setup = _Setup(0, 0, _BLOCK, rate)
            _check(_method(proc, 7, _P)(proc, c.byref(setup)), "setupProcessing")
            _check(_method(component, 12, _P)(component, _preset(path, voice)), "setState")
            self.latency_samples = _method(proc, 6)(proc)
            if self.latency_samples <= 0:
                raise ValueError(f"Beatrice could not load model data from {path}")
            active = _method(component, 11, c.c_uint8)
            _check(active(component, 1), "setActive")
            stack.callback(active, component, 0)
            processing = _method(proc, 8, c.c_uint8)
            result = processing(proc, 1)
            if result != c.c_int32(0x80004001).value:  # SDK default returns E_NOTIMPL
                _check(result, "setProcessing")
                stack.callback(processing, proc, 0)
            self._processor = proc
            self._process = _method(proc, 9, _P)
            self._values = [0.5, 0.5]
            self._params = c.cast(_changes(self._values), _P)
            self._dispose = weakref.finalize(self, _dispose, stack.pop_all())
            self._closed = False

    def process(self, x: np.ndarray, pitch: float = 0.0, formant: float = 0.0) -> np.ndarray:
        """Convert one mono buffer. Pitch and formant are both in semitones."""
        x = np.asarray(x, dtype=np.float32, order="C")
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Beatrice expects finite mono samples")
        pitch = float(pitch)
        if not -24 <= pitch <= 24:
            raise ValueError("Beatrice pitch must be between -24 and +24 semitones")
        formant = float(formant)
        if not -2 <= formant <= 2:
            raise ValueError("Beatrice formant must be between -2 and +2 semitones")
        out = np.empty_like(x)
        with self._lock:
            if self._closed:
                raise RuntimeError("Beatrice model is closed")
            for start in range(0, x.size, _BLOCK):
                count = min(_BLOCK, x.size - start)
                source = x[start:start + count]
                if source.any():
                    self._tail = self.latency_samples + self.sample_rate // 50
                elif self._tail > 0:
                    # Beatrice skips exact silence, freezing buffered speech.
                    # Keep the clock moving until its output tail drains.
                    source = source.copy()
                    source[0] = 1e-12
                    self._tail -= count
                else:
                    out[start:start + count] = 0.0
                    continue
                incoming = _Bus(1, 0, (_P * 1)(source.ctypes.data))
                outgoing = _Bus(1, 0, (_P * 1)(out.ctypes.data + start * out.itemsize))
                data = _Data(0, 0, count, 1, 1, c.pointer(incoming), c.pointer(outgoing))
                if (pitch, formant) != self._last_params:
                    self._values[0] = (formant + 2.0) / 4.0
                    self._values[1] = (pitch + 24.0) / 48.0
                    data.params = self._params
                _check(self._process(self._processor, c.byref(data)), "process")
                self._last_params = (pitch, formant)
        if not np.isfinite(out).all():
            raise RuntimeError("Beatrice returned non-finite samples")
        return out

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._dispose()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
