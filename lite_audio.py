"""Verified Resonavi Audio render endpoint for the Lite worker, Windows x64."""
import ctypes as c
import hashlib
from pathlib import Path

import numpy as np


DLL = Path(__file__).resolve().parent / "audio" / "resonavi_audio.dll"
DLL_SHA256 = "820cf9a2075b437ef7b57ea9988a5d52be2356294b15242b1c29afcc90c19f65"
RA_RENDER, RA_PREDICTIVE, RA_CONVERT_RATE, RA_TIMEOUT, RA_DEVICE_ERROR = 2, 16, 4, 1, -2
_U, _I, _Q = c.c_uint32, c.c_int32, c.c_uint64
_Handle = c.c_void_p
_Samples = c.POINTER(c.c_float)
_DeviceFn = c.CFUNCTYPE(_I, _Handle, c.c_char_p, c.c_char_p, _U, _U, _U)


def _fields(kind, names):
    return [(name, kind) for name in names.split()]


class _Config(c.Structure):
    _fields_ = (_fields(_U, "size abi direction sample_rate channels block_frames flags "
                            "period_frames min_buffer_frames max_buffer_frames queue_frames")
                + [("device_id", c.c_char_p)])


class _Stats(c.Structure):
    _fields_ = (_fields(_U, "size abi sample_rate channels device_channels period_frames device_buffer_frames "
                            "flags target_frames queued_frames peak_queued_frames capacity_frames")
                + _fields(_Q, "transferred_frames underruns missing_frames drops dropped_frames callbacks "
                              "discontinuities buffer_increases buffer_decreases")
                + _fields(_I, "last_hresult drift_ppm")
                + _fields(_Q, "device_starvations timestamp_errors"))


class _Timing(c.Structure):
    _fields_ = (_fields(_U, "size abi")
                + _fields(_Q, "blocks risk_events predicted_waits prime_frames recovery_frames "
                              "max_interval_us max_work_us max_wait_us")
                + [("min_margin_us", c.c_int64)]
                + _fields(_Q, "last_interval_us last_work_us last_wait_us predicted_ready_100ns")
                + _fields(_U, "last_request_frames last_queued_frames last_padding_frames goal_frames")
                + _fields(_Q, "first_shortage_100ns last_shortage_100ns max_shortage_frames"))


def _load():
    if not DLL.is_file() or hashlib.sha256(DLL.read_bytes()).hexdigest() != DLL_SHA256:
        raise RuntimeError("Audio DLL 확인 필요")
    # Load the verified file by full path, with system-only dependencies.
    lib = c.CDLL(str(DLL), winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    for name, result, args in (
        ("ra_abi_version", _U, []),
        ("ra_last_hresult", _I, []),
        ("ra_enumerate", _I, [_U, _DeviceFn, _Handle]),
        ("ra_output_config", None, [c.POINTER(_Config), _U]),
        ("ra_open", _I, [c.POINTER(_Config), c.POINTER(_Handle)]),
        ("ra_now_100ns", _Q, []),
        ("ra_submit", _I, [_Handle, _Samples, _U, _Q, _Q]),
        ("ra_get_stats", _I, [_Handle, c.POINTER(_Stats)]),
        ("ra_get_timing", _I, [_Handle, c.POINTER(_Timing)]),
        ("ra_close", None, [_Handle]),
    ):
        func = getattr(lib, name)
        func.argtypes, func.restype = args, result
    if lib.ra_abi_version() != 1:
        raise RuntimeError("Audio DLL 버전 불일치")
    return lib


def _check(rc, lib):
    if rc:
        # Query the failing call's thread-local Windows error before cleanup.
        hr = lib.ra_last_hresult() if rc == RA_DEVICE_ERROR else 0
        detail = f" (0x{hr & 0xffffffff:08X})" if hr else ""
        raise RuntimeError(f"Resonavi Audio 오류 {rc}{detail}")


def _endpoint(lib, name, channels):
    # The UI identifies PortAudio indices. Never translate a partial match or
    # duplicate friendly name to an endpoint, even if one is the default.
    matches = []
    label = name.encode("utf-8")

    @_DeviceFn
    def visit(_, ident, friendly, default, rate, count):
        if friendly == label:
            matches.append((ident, rate, count))
        return 0

    _check(lib.ra_enumerate(RA_RENDER, visit, None), lib)
    if len(matches) != 1 or not matches[0][0]:
        raise RuntimeError("출력 장치 식별 불가")
    ident, rate, count = matches[0]
    if rate != 48000 or count != channels:
        raise RuntimeError("출력 형식 불일치")
    return ident


class ResonaviOutput:
    """One ordered producer. The native pump owns the queue and drift control."""

    def __init__(self, lib, block):
        self.lib = lib
        self.block = block
        self.now = lib.ra_now_100ns
        self.handle = _Handle()
        self.stats = _Stats(size=c.sizeof(_Stats), abi=1)

    @classmethod
    def open(cls, sd, device, block):
        selected = sd.query_devices(device)
        host = selected["hostapi"]
        if "WASAPI" not in sd.query_hostapis(host)["name"].upper():
            raise RuntimeError("호환 장치")
        channels = selected["max_output_channels"]
        if selected.get("default_samplerate") != 48000 or channels not in (1, 2):
            raise RuntimeError("48 kHz 모노·스테레오 외 형식")
        name = selected["name"]
        if not name or [i for i, item in enumerate(sd.query_devices())
                        if item["hostapi"] == host and item["max_output_channels"] and item["name"] == name] != [device]:
            raise RuntimeError("출력 장치 식별 불가")
        lib = _load()
        cfg = _Config()
        lib.ra_output_config(c.byref(cfg), block)
        if (cfg.size != c.sizeof(_Config) or cfg.abi != 1 or cfg.direction != RA_RENDER or
                cfg.channels != 1 or cfg.sample_rate != 48000 or cfg.block_frames != block or
                not cfg.flags & RA_PREDICTIVE):
            raise RuntimeError("Audio DLL 설정 불일치")
        cfg.device_id = _endpoint(lib, name, channels)
        cfg.flags &= ~RA_CONVERT_RATE  # A changed mix rate must go through the compatibility path.
        stream = cls(lib, block)
        _check(lib.ra_open(c.byref(cfg), c.byref(stream.handle)), lib)
        return stream

    def submit(self, samples, due_100ns, start_100ns) -> bool:
        """Return False only when the output queue rejected this block."""
        data = np.ascontiguousarray(samples, dtype=np.float32)
        if data.shape != (self.block,):
            raise ValueError("오디오 블록 크기가 올바르지 않습니다.")
        rc = self.lib.ra_submit(self.handle, data.ctypes.data_as(_Samples), self.block, due_100ns, start_100ns)
        # A full queue rejects the whole block and increments drops in the DLL.
        # Never retry it behind a newer capture.
        if rc == RA_TIMEOUT:
            return False
        _check(rc, self.lib)
        return True

    def poll(self, *, check_device=True):
        _check(self.lib.ra_get_stats(self.handle, c.byref(self.stats)), self.lib)
        if check_device and self.stats.last_hresult < 0:
            raise RuntimeError(f"Resonavi Audio 출력 중단 (0x{self.stats.last_hresult & 0xffffffff:08X})")
        return self.stats

    def snapshot(self):
        timing = _Timing(size=c.sizeof(_Timing), abi=1)
        _check(self.lib.ra_get_timing(self.handle, c.byref(timing)), self.lib)
        values = {key: getattr(self.stats, key) for key, _ in _Stats._fields_}
        values.update({key: getattr(timing, key) for key, _ in _Timing._fields_[2:]})
        return values

    def close(self):
        if self.handle:
            self.lib.ra_close(self.handle)
            self.handle = _Handle()
