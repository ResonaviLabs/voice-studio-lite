"""Optional Resonavi Voice Previews 1, 2 and 3, ABI 1. Only the worker loads native code."""
import ctypes as c
import hashlib
import os
from pathlib import Path
import threading

from live_controls import CONTENT_PROFILES


SDK_VERSION = "0.1.0-preview.3"
# SHA256SUMS from the published Windows x64 SDKs. Never load a DLL just to
# populate the device menu. A complete worker verifies its dependencies first.
_MANIFESTS = {
    # 0.1.0-preview.1
    "0a04a72a890ece0b807308e14a1f6adccbc19a07b422e7d277473d9c3d7d634e": "full",
    "0f98134aaca0f9bf72c5303a10a4e67b1d8e7c44bf668368f303655af5c1e9f0": "native",
    # 0.1.0-preview.2
    "17ee262dcf645719142c51b85e75d923274d276a41a2d957560b782dbebc0d63": "full",
    "17d04d20853d9f1cb62ba9f9c657d78907210bddb496949931250d33a825057c": "native",
    # 0.1.0-preview.3
    "56e52dd8fa84b7a71236e2efb7202832cb51e33845d3d7e7daa7750645d90f95": "full",
    "d132db9c0996572e826cf1a227aab3ccfd998884750d1d132c751a88f496f912": "native",
}
_DLL = "bin/resonavi_voice.dll"
_BACKENDS = {"cuda": 0, "ort": 1, "dml": 2, "cpu": 3, "dx12": 4}
_NAMES = {"cuda": "CUDA", "ort": "ONNX CPU", "dml": "DirectML", "cpu": "CPU", "dx12": "DirectX 12"}
# One profile per block length. Select 40/40 rather than 40/80.
_SPEEDS = {20: 3, 40: 2, 50: 0, 60: 4, 120: 5, 160: 6, 240: 7}


def _root(base=None, *, sdk_root=None):
    path = sdk_root or os.environ.get("RESONAVI_VOICE_SDK")
    if path:
        return Path(path)
    return (Path(base) if base is not None else Path(__file__).resolve().parent) / "sdk"


def _manifest(root):
    with (root / "SHA256SUMS").open("rb") as f:
        data = f.read(65536)
    variant = _MANIFESTS.get(hashlib.sha256(data).hexdigest())
    if not variant or not (root / _DLL).is_file():
        raise ValueError("공식 Resonavi Voice SDK 프리뷰 1·2·3의 압축을 푼 폴더를 선택합니다.")
    return variant, {line[66:]: line[:64] for line in data.decode("utf8").splitlines()}


def sdk_variant(base=None, *, sdk_root=None):
    """Identify an official SDK folder without importing NumPy or loading a DLL."""
    try:
        return _manifest(_root(base, sdk_root=sdk_root))[0]
    except (OSError, ValueError):
        return None


def _device(mode):
    fields = mode.split(":")
    if len(fields) >= 2 and fields[0] == "sdk":
        name = fields[1]
        if name in ("dx12", "dml"):
            if len(fields) == 3 and fields[2].isascii() and fields[2].isdecimal() and int(fields[2]) < 32:
                return name, int(fields[2])
        elif name in _BACKENDS and len(fields) == 2:
            return name, 0
    raise ValueError("Resonavi Voice SDK 연산 장치를 확인하세요.")


def sdk_blocks(mode):
    return (20, 40, 50) if _device(mode)[0] == "cuda" else tuple(_SPEEDS)


def _verify(root, backend, pitch_method):
    """Verify all DLLs in the selected loader directories against the pinned manifest."""
    variant, hashes = _manifest(root)
    if variant == "native" and backend not in ("cpu", "dx12"):
        raise ValueError("이 장치에는 Resonavi Voice SDK Full 패키지가 필요합니다.")
    required = {_DLL}
    folders = set()
    if backend in ("dml", "ort"):
        folders.add("rmvpe")
        required.update(k for k in hashes if k.startswith("bin/assets/portable/"))
        if pitch_method == "rmvpe":
            required.add("bin/assets/rmvpe/rmvpe.onnx")
    else:
        required.add("bin/assets/models/content.f32")
        if pitch_method == "rmvpe":
            required.add("bin/assets/models/pitch.bin")
    if backend in ("cuda", "dx12") or pitch_method == "astraf0":
        folders.add("native")
    if pitch_method == "astraf0":
        required.add("bin/assets/models/pitch.f32")
    for folder in folders:
        prefix = f"bin/assets/{folder}/"
        required.update(k for k in hashes if k.startswith(prefix) and k.endswith(".dll"))
        if any(prefix + p.name not in hashes for p in (root / prefix).glob("*.dll")):
            raise ValueError("SDK 런타임에 목록에 없는 DLL이 있습니다. 새 폴더에 다시 압축을 푸세요.")
    for name in sorted(required):
        digest = hashlib.sha256()
        with (root / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != hashes[name]:
            raise ValueError(f"SDK 파일 검증 실패 · {Path(name).name}. 공식 패키지로 다시 설치하세요.")


class _Config(c.Structure):
    _fields_ = [("size", c.c_uint32), ("abi", c.c_uint32),
                ("model", c.c_char_p), ("assets", c.c_char_p)] + [
        (name, c.c_int32) for name in
        "backend adapter speed tracker decoder denoise formant10 threads shared".split()]


class _Controls(c.Structure):
    _fields_ = [("size", c.c_uint32)] + [
        (name, c.c_int32) for name in
        ("input_db gate_db strength pitch output_db10 mute expand low_hz high_hz "
         "low_ratio high_ratio keep uv ending micro content").split()]


class _Info(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in
                "size sample_rate model_rate block_samples block_ms lookahead_ms crossfade_ms shared_active".split()
                ] + [("input_peak", c.c_float)]


def _load(root):
    # The engine itself only imports Windows system DLLs. Plugin paths are
    # absolute, rooted under this installation's verified bin/assets folder.
    dll = c.CDLL(str(root / _DLL), winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    dll.rv_abi_version.argtypes = []
    dll.rv_abi_version.restype = c.c_uint32
    if dll.rv_abi_version() != 1:
        raise RuntimeError("현재 Lite 버전은 Resonavi Voice ABI 1만 지원합니다.")
    handle, ptr, u32 = c.c_void_p, c.POINTER, c.c_uint32
    for fn, arg in ((dll.rv_default_config, ptr(_Config)), (dll.rv_default_controls, ptr(_Controls)),
                    (dll.rv_close, handle)):
        fn.argtypes, fn.restype = [arg], None
    for fn, args in ((dll.rv_open, [ptr(_Config), ptr(handle)]),
                     (dll.rv_get_info, [handle, ptr(_Info)]),
                     (dll.rv_set_controls, [handle, ptr(_Controls)]),
                     (dll.rv_process, [handle, ptr(c.c_float), ptr(c.c_float), u32]),
                     (dll.rv_reset, [handle])):
        fn.argtypes, fn.restype = args + [ptr(c.c_char), u32], c.c_int
    return dll


def _check_platform():
    if os.name != "nt" or c.sizeof(c.c_void_p) != 8:
        raise RuntimeError("Resonavi Voice SDK는 Windows x64에서만 사용 가능합니다.")
    # NumPy reports usable SIMD features, including OS support for AVX state.
    from numpy._core._multiarray_umath import __cpu_features__
    if not all(__cpu_features__.get(k) for k in ("SSE42", "POPCNT", "AVX", "AVX2", "F16C", "FMA3")):
        raise RuntimeError("SDK는 x86-64-v3 CPU가 필요합니다. 기존 ONNX 방식을 선택하세요.")


class SdkStream:
    """Same-thread owner of one SDK session. Lite's VoiceChain owns gain, gate and noise."""
    is_sdk = True
    economy = False
    skipped_last = False
    threads = 0  # SDK default

    def __init__(self, model, mode, block_ms, *, pitch_method="rmvpe", formant=0.,
                 progress=print, base=None, sdk_root=None):
        model = Path(model)
        if model.suffix.lower() != ".pth" or not model.is_file():
            raise ValueError("SDK는 RVC v2 F0 32/48 kHz .pth 모델을 지원합니다. 분할 모델은 ONNX를 선택하세요.")
        if block_ms not in sdk_blocks(mode):
            raise ValueError("선택한 SDK 연산 장치의 오디오 블록 길이를 확인하세요.")
        if pitch_method not in ("rmvpe", "astraf0") or not -2 <= formant <= 2:
            raise ValueError("SDK 음높이 추출기와 포먼트 설정을 확인하세요.")
        _check_platform()
        root = _root(base, sdk_root=sdk_root).resolve()
        self._owner = threading.get_ident()
        self.mode, self.pitch_method = mode, pitch_method
        self.backend, self.adapter = _device(mode)
        self.formant = round(formant * 10) / 10.
        self.stats = {}
        progress("Resonavi Voice SDK 파일 확인 중")
        try:
            _verify(root, self.backend, pitch_method)
            self._dll = _load(root)
        except (OSError, AttributeError) as exc:
            raise RuntimeError("SDK 런타임을 열 수 없습니다. 프리뷰 1·2·3의 압축 해제 위치와 설치 파일을 확인합니다.") from exc
        config = _Config()
        self._dll.rv_default_config(c.byref(config))
        config.model = str(model.resolve()).encode("utf8")
        config.assets = str(root / "bin/assets").encode("utf8")
        config.backend = _BACKENDS[self.backend]
        config.adapter = self.adapter
        config.speed = _SPEEDS[block_ms]
        # DX12 runs RMVPE on the selected adapter. Use the original decoder
        # for both 32 kHz and 48 kHz, with automatic CUDA sharing when available.
        config.tracker = 1 if pitch_method == "astraf0" else 2 if self.backend == "dx12" else 0
        config.formant10 = round(formant * 10)
        self._voice = c.c_void_p()
        self._error = c.create_string_buffer(1024)
        self._controls = _Controls()
        self._dll.rv_default_controls(c.byref(self._controls))
        self._controls.output_db10 = 0  # The SDK defaults to -3 dB. Lite applies output gain once.
        self._dirty = True
        progress("Resonavi Voice SDK 모델 준비 및 예열 중")
        try:
            self._call(self._dll.rv_open, c.byref(config), c.byref(self._voice))
            info = _Info(size=c.sizeof(_Info))
            self._call(self._dll.rv_get_info, self._voice, c.byref(info))
            if (info.sample_rate != 48000 or info.block_samples != block_ms * 48
                    or info.block_ms != block_ms or info.model_rate not in (32000, 48000)):
                raise RuntimeError("SDK 음성 형식이 선택한 설정과 다릅니다.")
            self.rate = info.model_rate
            self.block_samples = info.block_samples
            self.shared_active = bool(info.shared_active)
            self.crossfade_ms = info.crossfade_ms
            self.lookahead_ms = info.lookahead_ms
        except BaseException:
            self.close()
            raise

    def _call(self, fn, *args):
        rc = fn(*args, self._error, len(self._error))
        if rc:
            msg = self._error.value.decode("utf8", errors="replace")
            raise RuntimeError(f"Resonavi Voice SDK ({rc}) · {msg}")

    def _check(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("SDK 세션은 생성한 스레드에서만 사용할 수 있습니다.")
        if not self._voice:
            raise RuntimeError("SDK 세션이 종료되었습니다.")

    def close(self):
        if self._voice:
            self._check()
            self._dll.rv_close(self._voice)
            self._voice = None

    def reset(self):
        self._check()
        self._call(self._dll.rv_reset, self._voice)
        self._dirty = True

    def summary(self):
        label = _NAMES[self.backend]
        if self.backend in ("dx12", "dml"):
            label += f" {self.adapter}"
        return {"SDK": label, "음높이": "AstraF0" if self.pitch_method == "astraf0" else "RMVPE"}

    def prepare_content_gpu(self, enabled):
        # The CUDA plugin builds its own graphs while opening the session.
        pass

    def set_content_profile(self, profile):
        self._check()
        if profile not in CONTENT_PROFILES or (profile != "original" and self.backend != "cuda"):
            raise ValueError("SDK에서는 CUDA에서만 발음 추출 방식을 변경할 수 있습니다.")
        self._controls.content = CONTENT_PROFILES.index(profile)
        self._dirty = True

    def content_status(self):
        active = CONTENT_PROFILES[self._controls.content]
        enabled = self.backend == "cuda"
        return dict(available=enabled, enabled_profiles=list(CONTENT_PROFILES) if enabled else ["original"],
                    active=active, requested=active, error="")

    def configure_pitch(self, *, intonation_ratio=1., low_pitch_knee=120., low_pitch_ratio=1.,
                        high_pitch_knee=260., high_pitch_ratio=1., unvoiced_keep=False,
                        uv=0., ending=0., micro=0.):
        self._check()
        if not (1 <= intonation_ratio <= 1.5 and 80 <= low_pitch_knee <= 200
                and 180 <= high_pitch_knee <= 450 and 1 <= low_pitch_ratio <= 4
                and 1 <= high_pitch_ratio <= 4 and all(0 <= v <= 100 for v in (uv, ending, micro))):
            raise ValueError("음높이 설정 범위를 확인하세요.")
        p = self._controls
        p.expand, p.keep = round(100 * intonation_ratio), int(bool(unvoiced_keep))
        p.low_hz, p.high_hz = round(low_pitch_knee), round(max(low_pitch_knee, high_pitch_knee))
        p.low_ratio, p.high_ratio = round(low_pitch_ratio * 100), round(high_pitch_ratio * 100)
        p.uv, p.ending, p.micro = round(uv), round(ending), round(micro)
        self._dirty = True

    def process(self, x, pitch=0., formant=None):
        import numpy as np
        self._check()
        if formant is not None and round(formant * 10) != round(self.formant * 10):
            raise ValueError("SDK 포먼트는 변환을 중지한 후 변경하세요.")
        if not -24 <= pitch <= 24:
            raise ValueError("음높이 설정 범위를 확인하세요.")
        x = np.require(x, dtype=np.float32, requirements=["C", "A"])
        if x.shape != (self.block_samples,):
            raise ValueError("SDK는 48 kHz 모노 한 블록을 입력해야 합니다.")
        if self._dirty or round(pitch) != self._controls.pitch:
            self._controls.pitch = round(pitch)
            self._call(self._dll.rv_set_controls, self._voice, c.byref(self._controls))
            self._dirty = False
        y = np.empty_like(x)
        fp = c.POINTER(c.c_float)
        self._call(self._dll.rv_process, self._voice, x.ctypes.data_as(fp), y.ctypes.data_as(fp), self.block_samples)
        return y
