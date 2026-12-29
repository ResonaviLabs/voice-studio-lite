"""Beatrice 2 for Voice Studio. No network access, installers or bundled models."""
from __future__ import annotations

import os
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10 in older Community installs
    import tomli as tomllib

from ._vst import Beatrice


__all__ = ["list_models", "list_voices", "open_model"]
_VERSION = "beatrice_2.0.0-rc.3"
_PLUGIN = _VERSION + ".vst3"
_BINARY = Path("Contents", "x86_64-win", _PLUGIN)
_RC = "2.0.0-rc.0"
_VERSIONS = {"2.0.0-alpha.2", "2.0.0-beta.1", _RC}


def list_voices(path: Path) -> list[str]:
    """Return speaker names in index order for one complete Beatrice pack."""
    path = Path(path)
    if path.suffix.lower() != ".toml" or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError(f"Expected a Beatrice 2 TOML file, up to 4 MiB: {path}")
    with path.open("rb") as fh:
        config = tomllib.load(fh)
    try:
        model = config["model"]
        version = model["version"]
        if version not in _VERSIONS:
            raise ValueError(f"Unsupported Beatrice model version: {version}")
        voices = config["voice"]
        if not isinstance(voices, dict) or not 1 <= len(voices) <= 256:
            raise ValueError("Expected 1 to 256 Beatrice voices")
        labels = []
        for index in range(len(voices)):
            voice = voices[str(index)]
            portrait = voice["portrait"]
            fields = (voice["name"], voice["description"], portrait["path"], portrait["description"])
            if not all(isinstance(v, str) for v in fields) or not any(fields):
                raise ValueError(f"Invalid Beatrice voice metadata at index {index}")
            if not 0 <= voice["average_pitch"] <= 128:
                raise ValueError(f"Invalid Beatrice average pitch at index {index}")
            labels.append(voice["name"] or f"Voice {index}")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid Beatrice TOML model or voice fields: {path}") from exc

    files = ["phone_extractor", "pitch_estimator", "waveform_generator", "speaker_embeddings"]
    files.append("embedding_setter" if version == _RC else "formant_shift_embeddings")
    for name in files:
        data = path.with_name(name + ".bin")
        if not data.is_file() or not data.stat().st_size:
            raise ValueError(f"Missing or empty Beatrice model file: {data}")
    return labels


def list_models(root: Path) -> list[Path]:
    """Locate complete model packs recursively, without loading any native code."""
    root = Path(root)
    result = []
    for path in ([root] if root.is_file() else root.rglob("*.toml")):
        try:
            list_voices(path)
        except (ValueError, OSError, RecursionError):
            continue
        result.append(path)
    return sorted(result)


def _plugin(path: Path) -> Path:
    override = os.environ.get("VOICE_STUDIO_BEATRICE_VST3")
    if override:
        location = Path(override).expanduser().resolve()
        if location.is_file():
            return location
        roots = [location]
    else:
        app = Path(__file__).resolve().parent.parent
        common = Path(os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files"))
        roots = [path.parent, path.parent.parent, app / "models", app / "beatrice", common / "VST3"]
        # Support a complete JVS install beside a pre-existing partial folder.
        from beatrice_setup import default_model
        pack = default_model(app / "models")
        if pack:
            roots.insert(0, pack.parent.parent)
    for directory in roots:
        for package in (directory, directory / _PLUGIN, directory / _VERSION / _PLUGIN):
            binary = package / _BINARY
            if binary.is_file():
                return binary.resolve()
    raise FileNotFoundError(
        "Extract the full Windows Beatrice 2.0.0-rc.3 ZIP from https://prj-beatrice.com/ "
        "into models/ or point VOICE_STUDIO_BEATRICE_VST3 at its .vst3 folder."
    )


def open_model(path: Path, sample_rate: int = 48000, *, voice: int = 0) -> Beatrice:
    """Open a trusted model. Each independent audio stream needs its own instance."""
    path = Path(path).expanduser().resolve()
    voices = list_voices(path)
    if not isinstance(voice, int) or not 0 <= voice < len(voices):
        raise ValueError(f"Beatrice voice index must be 0 to {len(voices) - 1}")
    if sample_rate not in (16000, 24000, 32000, 44100, 48000, 88200, 96000):
        raise ValueError("Unsupported Beatrice sample rate. Use 48000 or 44100 Hz.")
    return Beatrice(_plugin(path), path, int(sample_rate), voice)
