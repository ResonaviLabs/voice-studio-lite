"""Enumerate the DXGI indices that ONNX Runtime DirectML takes as device_id."""
import ctypes as c
import sys
import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class Adapter:
    index: int
    name: str
    dedicated: int


def _dxgi():
    p, u = c.c_void_p, c.c_uint32

    class Desc(c.Structure):
        _fields_ = [("name", c.c_wchar * 128), ("vendor", u), ("device", u),
                   ("subsystem", u), ("revision", u), ("dedicated", c.c_size_t),
                   ("system", c.c_size_t), ("shared", c.c_size_t), ("luid", c.c_int64)]

    def call(obj, idx, *types):
        table = c.cast(obj, c.POINTER(c.POINTER(p))).contents
        return c.WINFUNCTYPE(c.c_long, p, *types)(table[idx])

    factory = p()
    iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    create = c.WinDLL("dxgi.dll", winmode=0x800).CreateDXGIFactory1
    create.argtypes = [p, c.POINTER(p)]
    if create(iid, c.byref(factory)) < 0:
        return
    try:
        enum = call(factory, 7, u, c.POINTER(p))
        for idx in range(32):
            device = p()
            if enum(factory, idx, c.byref(device)) < 0:
                break
            try:
                desc = Desc()
                if call(device, 8, c.POINTER(Desc))(device, c.byref(desc)) >= 0 and desc.vendor != 0x1414:
                    yield Adapter(idx, desc.name.strip(), desc.dedicated)
            finally:
                call(device, 2)(device)
    finally:
        call(factory, 2)(factory)


def adapters():
    if sys.platform == "win32":
        try:
            return list(_dxgi())
        except (AttributeError, OSError):
            pass
    return []
