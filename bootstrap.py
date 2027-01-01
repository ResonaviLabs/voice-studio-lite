"""Run with the bundled interpreter in isolated mode. No app imports during setup."""

import hashlib
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
BASE = ROOT / ".runtime" / "python" / "python.exe"
ENV = ROOT / ".venv"
PYTHON = ENV / "Scripts" / "python.exe"
REQ = ROOT / "requirements.txt"
READY = ENV / ".lite-ready"
FLAGS = ["-I", "-B", "-X", "utf8"]
CORE_PROBE = "import numpy, sounddevice, tkinter"
ORT_PROBE = (
    "import onnxruntime as ort; "
    "print(ort.__version__, ort.get_available_providers())"
)


def ort_failure_message(error):
    return (
        "RVC · ONNX와 AI 잡음 제거에 필요한 ONNX Runtime을 불러오지 못했어요. "
        "Beatrice 2와 SDK 기본 CPU, DirectX 12, CUDA 모드에서는 AI 잡음 제거를 끄고 사용할 수 있어요.\n"
        "DLL 오류가 나면 Microsoft Visual C++ 재배포 가능 패키지(x64)를 설치하거나 복구한 뒤 "
        "Lite를 다시 실행하세요. https://aka.ms/vc14/vc_redist.x64.exe\n"
        f"{error}"
    )


def setup(check_only):
    stamp = hashlib.sha256(REQ.read_bytes()).hexdigest()
    config = ENV / "pyvenv.cfg"
    home = f"home = {BASE.parent}"
    if not (PYTHON.is_file() and config.is_file() and home in config.read_text(encoding="utf-8").splitlines()):
        print("Voice Studio Lite 실행 환경을 준비합니다.", flush=True)
        # A relocated venv still points to the old base interpreter. Re-run venv
        # in place so its config is refreshed and downloaded wheels are reused.
        subprocess.run([BASE, *FLAGS, "-m", "venv", ENV], check=True, cwd=BASE.parent)
    install = not READY.is_file() or READY.read_text(encoding="utf-8") != stamp
    if install:
        print("실행에 필요한 패키지를 확인합니다.", flush=True)
        subprocess.run(
            [PYTHON, *FLAGS, "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
             "--only-binary=:all:", "--no-cache-dir", "-r", REQ],
            check=True, cwd=BASE.parent,
        )
    if install or check_only:
        subprocess.run([PYTHON, *FLAGS, "-c", CORE_PROBE], check=True, cwd=BASE.parent)
        if install:
            READY.write_text(stamp, encoding="utf-8")
        # A native import can terminate its process. Keep the core and the
        # optional ONNX check separate so plain Beatrice can still launch.
        probe = subprocess.run([PYTHON, *FLAGS, "-c", ORT_PROBE], cwd=BASE.parent,
                               capture_output=True, encoding="utf-8", errors="replace")
        if probe.returncode:
            reason = probe.stderr.strip().splitlines()
            detail = reason[-1] if reason else f"종료 코드 {probe.returncode}"
            print(ort_failure_message(detail), file=sys.stderr)
            return False
        print("Voice Studio Lite OK", probe.stdout.strip(), flush=True)
    return True


def main():
    check_only = "--check" in sys.argv[1:]
    try:
        ready = setup(check_only)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Voice Studio Lite 설치에 실패했습니다.\n{exc}", file=sys.stderr)
        return 1
    if check_only:
        return 0 if ready else 1
    # Ignore environment and user-site packages. Only now allow imports from the app folder.
    return subprocess.call([PYTHON, "-E", "-s", "-B", "-X", "utf8",
                            ROOT / "lite_app.py", *sys.argv[1:]], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
