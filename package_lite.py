"""Build a portable preview from source and a verified CPython tree. Only verified public analysis models are included."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from setup_audio import DLL_SHA256, LICENSE_SHA256

ROOT = Path(__file__).resolve().parent
VERSION = "0.5.1-preview"
TOP = "VoiceStudio-Lite"
SOURCE = """
Voice Studio Lite.bat
bootstrap.py
adapters.py
audio_io.py
lite_audio.py
setup_audio.py
audio/resonavi_audio.dll
audio/LICENSE
lite_app.py
lite_sdk.py
lite_ui.py
lite_workspace.py
lite_library.py
beatrice_setup.py
lite_engine.py
lite_models.py
lite_worker.py
lite_stream.py
lite_content.py
live_controls.py
lite_effects.py
lite_natural.py
pitch_shape.py
lite_noise.py
lite_astra.py
assets/pitch/astraf0/LICENSE
assets/pitch/astraf0/manifest.json
assets/pitch/astraf0/astraf0.onnx
assets/denoise/fastenhancer/LICENSE
assets/denoise/fastenhancer/manifest.json
assets/denoise/fastenhancer/fastenhancer_t.onnx
requirements.txt
README.md
README.ko.md
docs/OUTPUT.md
docs/OUTPUT.ko.md
docs/OUTPUT.csv
docs/SDK_COMPARISON.md
docs/SDK_COMPARISON.ko.md
NOTICE.md
beatrice_engine/__init__.py
beatrice_engine/_vst.py
beatrice_engine/README.md
converter/export.py
converter/requirements.txt
converter/NOTICE.md
converter/rvc/LICENSE
converter/rvc/__init__.py
converter/rvc/attentions.py
converter/rvc/commons.py
converter/rvc/models.py
converter/rvc/modules.py
converter/rvc/transforms.py
""".strip().splitlines()


def build(runtime=None, destination=None):
    directory = Path(destination or ROOT.parent).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    out = directory/f"{TOP}-v{VERSION}.zip"
    runtime = Path(runtime or ROOT/".runtime").resolve()
    meta = json.loads((runtime/"PYTHON_RUNTIME.json").read_text(encoding="utf-8-sig"))
    assert hashlib.sha256((runtime/"python/python.exe").read_bytes()).hexdigest() == meta["python_exe_sha256"]
    with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(TOP+"/models/",b"")
        for name in SOURCE:
            path = ROOT/name
            body = path.read_bytes()
            if path.suffix.lower() in {'.md', '.py', '.bat', '.json', '.txt'}:
                import re
                if re.search(rb'(?i)[a-z]:[\\\\/]+users[\\\\/]+[^\\\\/\\r\\n]+', body):
                    raise ValueError('Local user path in ' + name)
            if name.endswith(".py"):
                compile(body, name, "exec")
            z.write(path, TOP+"/"+name)
        files = {}
        for rel, digest in meta["files_sha256"].items():
            if rel.startswith("Lib/test/"):
                continue
            path = runtime/"python"/rel
            if not path.resolve().is_relative_to(runtime) or path.is_symlink():
                raise RuntimeError(rel)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError("Runtime mismatch: "+rel)
            z.write(path, TOP+"/.runtime/python/"+rel)
            files[rel] = digest
        meta.pop("source_directory", None)
        meta["excluded"].append("CPython Lib/test fixtures")
        meta["files_sha256"] = files
        z.writestr(TOP+"/.runtime/PYTHON_RUNTIME.json", json.dumps(meta,indent=2))
    verify(out)
    # Keep the update independent of any particular old install. Include the
    # complete public source set, never Python, settings, models or the SDK.
    patch = out.with_name(f"{TOP}-v{VERSION}-update.zip")
    with ZipFile(out) as current, ZipFile(patch, "w", compression=ZIP_DEFLATED, compresslevel=6) as update:
        for name in SOURCE:
            n = TOP+"/"+name
            update.writestr(n, current.read(n))
    verify(patch)
    return out


def verify(out):
    from lite_noise import MODEL, SHA256
    from lite_astra import MODEL as F0_MODEL, SHA256 as F0_SHA256
    with ZipFile(out) as z:
        assert not z.testzip()
        allowed = {TOP+"/"+p.relative_to(ROOT).as_posix(): sha
                   for p, sha in ((MODEL, SHA256), (F0_MODEL, F0_SHA256))}
        allowed[TOP+"/audio/resonavi_audio.dll"] = DLL_SHA256
        allowed[TOP+"/audio/LICENSE"] = LICENSE_SHA256
        for path, sha in allowed.items():
            if hashlib.sha256(z.read(path)).hexdigest() != sha:
                raise ValueError("Package file SHA-256 mismatch: " + path)
        for n in z.namelist():
            if n in allowed:
                continue
            assert not n.endswith((".pth",".onnx",".vst3",".wav",".toml",".bin",".pyc")),n
            assert not set(n.split("/")) & {".venv", ".cache", "reports", "recordings", "__pycache__"}
    checksum = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_name(out.name+".sha256").write_text(checksum+"  "+out.name+"\n",encoding="ascii")
    print(out.name, out.stat().st_size, checksum)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, help="Verified .runtime folder with PYTHON_RUNTIME.json")
    parser.add_argument("--destination", type=Path, help="ZIP output directory")
    build(**vars(parser.parse_args()))
