"""Prepare Lite's portable ONNX files. PyTorch only runs in a converter subprocess."""

from collections import deque
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parent
CONVERTER = ROOT / "converter"
COMMON_URL = "https://github.com/ys05086/rvc-voice-studio-mobile/releases/download/common-v1/"
COMMON = {
    "hubert.onnx": (377684408, "97b93aa2bdbd21dd5bc42feab375d95f107f8b7c22ca0fa0a13548eba7d9df50"),
    "rmvpe.onnx": (366167422, "6ae60d54b5b2f6633079aa8246637486e2fef8cfbbb9a60386f090e0ddcdf1b4"),
}
VOICE_FILES = ("voice.enc.onnx", "voice.dec.onnx", "model.json")
CACHE_VERSION = "v1"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(path, size, checksum, progress):
    progress(f"{path.name} 다운로드 시작 ({size / 2**20:.0f} MiB)")
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        part = Path(stage) / path.name
        done = 0
        digest = hashlib.sha256()
        with urllib.request.urlopen(COMMON_URL + path.name, timeout=60) as src, part.open("wb") as out:
            while chunk := src.read(1024 * 1024):
                done += len(chunk)
                if done > size:
                    raise ValueError(f"{path.name} 파일 크기가 예상과 다릅니다.")
                digest.update(chunk)
                out.write(chunk)
                if done % (16 * 1024 * 1024) == 0:
                    progress(f"{path.name} 다운로드 {100 * done // size}%")
        if done != size or digest.hexdigest() != checksum:
            raise ValueError(f"{path.name} 다운로드 검증 실패. 다시 시도하세요.")
        part.replace(path)


def prepare_common(cache: Path, progress=print, *, pitch_method="rmvpe") -> tuple[Path, Path]:
    """Reuse exact mobile common-v1 files. A configured external directory is read-only."""
    if pitch_method not in ("astraf0", "rmvpe"):
        raise ValueError("Unknown pitch tracker")
    if pitch_method == "astraf0":
        from lite_astra import MODEL, SHA256
        if not MODEL.is_file() or _sha256(MODEL) != SHA256:
            raise ValueError("AstraF0 파일이 없거나 손상됐어요. Lite 업데이트 ZIP을 다시 풀거나 RMVPE를 선택하세요.")
    selected = os.environ.get("VOICE_LITE_COMMON")
    root = Path(selected).expanduser().resolve() if selected else Path(cache).resolve() / "common"
    if not selected:
        root.mkdir(parents=True, exist_ok=True)
    for name, (size, checksum) in COMMON.items():
        if pitch_method == "astraf0" and name == "rmvpe.onnx":
            continue
        path = root / name
        if path.is_file() and path.stat().st_size == size and _sha256(path) == checksum:
            continue
        if selected:
            raise ValueError(f"VOICE_LITE_COMMON에 common-v1 원본이 필요합니다. {path}")
        _download(path, size, checksum, progress)
    return root / "hubert.onnx", MODEL if pitch_method == "astraf0" else root / "rmvpe.onnx"


def _run(python, args, progress):
    cmd = [str(python), "-I", "-B", "-X", "utf8", "-u", *map(str, args)]
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        tail = deque(maxlen=5)
        for line in proc.stdout:
            if line.strip():
                tail.append(line.strip())
                progress(tail[-1])
        if proc.wait():
            raise RuntimeError(f"RVC 변환기 실행 실패 ({proc.returncode})\n" + "\n".join(tail))


def _converter_python(cache, progress):
    override = os.environ.get("VOICE_LITE_CONVERTER_PYTHON")
    if override:
        python = Path(override).expanduser().absolute()
        if not python.is_file():
            raise FileNotFoundError(f"VOICE_LITE_CONVERTER_PYTHON 경로를 확인하세요. {python}")
        return python

    requirements = CONVERTER / "requirements.txt"
    env = cache / "converter" / _sha256(requirements)[:12]
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env / ".ready"
    base = ROOT / ".runtime/python/python.exe"
    if not base.is_file():
        base = Path(sys.base_prefix) / ("python.exe" if os.name == "nt" else "bin/python3")
    config = env / "pyvenv.cfg"
    if not (python.is_file() and marker.is_file() and config.is_file()
            and f"home = {base.parent}" in config.read_text(encoding="utf-8").splitlines()):
        progress("처음 한 번만 CPU 변환기를 설치합니다. PyTorch를 다운로드합니다.")
        _run(base, ["-m", "venv", env], progress)
        _run(python, ["-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                      "--only-binary=:all:", "--no-cache-dir", "-r", requirements], progress)
        _run(python, ["-c", "import numpy, torch, onnx, onnxruntime"], progress)
        marker.touch()
    return python


@contextmanager
def _conversion_lock(cache, progress):
    """Serialize initial setup and cache publication. An exited process releases the lock."""
    with (cache / "converter.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            waiting = False
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    if not waiting:
                        progress("다른 모델의 변환이 끝날 때까지 기다리는 중입니다.")
                        waiting = True
                    time.sleep(0.5)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _pair(path):
    prefix = path.name[:-len(".enc.onnx")]
    enc, dec = (path.with_name(prefix + suffix) for suffix in (".enc.onnx", ".dec.onnx"))
    if not prefix or not all(p.is_file() and p.stat().st_size for p in (enc, dec)):
        raise ValueError("같은 폴더에 이름이 같은 .enc.onnx와 .dec.onnx 파일이 필요합니다.")
    info = path.with_name("model.json")
    if not info.exists():
        return enc, dec, 48000  # Mobile exports before model.json were all 48 kHz.
    data = json.loads(info.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("format_version", 1) != 1:
        raise ValueError("지원하지 않는 model.json 형식입니다.")
    rate = data.get("sample_rate")
    if type(rate) is not int or rate not in (32000, 48000) or data.get("hop_length", rate // 100) != rate // 100:
        raise ValueError("model.json의 샘플레이트와 프레임 길이를 확인하세요. 32/48 kHz를 지원합니다.")
    return enc, dec, rate


def _cached(folder):
    try:
        hashes = json.loads((folder / "sha256.json").read_text(encoding="utf-8"))
        if all(_sha256(folder / name) == hashes[name] for name in VOICE_FILES):
            return _pair(folder / VOICE_FILES[0])
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def prepare_voice(path: Path, cache: Path, progress=print) -> tuple[Path, Path, int]:
    """Return encoder, decoder and native sample rate, converting RVC v2 f0 once if needed."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"모델을 찾을 수 없습니다. {path}")
    if path.name.lower().endswith((".enc.onnx", ".dec.onnx")):
        return _pair(path)
    if path.suffix.lower() != ".pth":
        raise ValueError("RVC v2 .pth 또는 .enc.onnx와 .dec.onnx 쌍을 선택하세요.")

    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with _conversion_lock(cache, progress):
        digest = _sha256(path)
        folder = cache / "voices" / CACHE_VERSION / digest
        hit = _cached(folder)
        if hit:
            progress("저장된 ONNX 모델을 불러옵니다.")
            return hit

        python = _converter_python(cache, progress)
        progress("RVC 모델을 ONNX로 변환하고 결과를 확인합니다.")
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            out = Path(stage)
            _run(python, [CONVERTER / "export.py", path, out], progress)
            if _sha256(path) != digest:
                raise RuntimeError("변환 도중 원본 모델이 변경됐습니다. 다시 선택하세요.")
            _pair(out / VOICE_FILES[0])
            hashes = {name: _sha256(out / name) for name in VOICE_FILES}
            (out / "sha256.json").write_text(json.dumps(hashes), encoding="utf-8")
            folder.mkdir(parents=True, exist_ok=True)
            # The manifest is the commit point. Never publish it before both graphs are ready.
            for name in (*VOICE_FILES, "sha256.json"):
                (out / name).replace(folder / name)
        return _pair(folder / VOICE_FILES[0])
