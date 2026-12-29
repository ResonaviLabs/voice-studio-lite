"""Local model discovery for Lite. Never deserialize checkpoints or open a plug-in."""

from collections import Counter
from itertools import chain
import os
from pathlib import Path
import stat


def _candidates(root, suffixes):
    for folder, dirs, files in os.walk(root):
        keep = []
        for name in dirs:
            lower = name.lower()
            if (name.startswith(".") or lower.endswith(".vst3")
                    or lower in {"__pycache__", "node_modules", "site-packages"}):
                continue
            if os.name == "nt":
                # Python 3.11 os.walk can descend into directory junctions.
                try:
                    if (Path(folder) / name).lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                except OSError:
                    continue
            keep.append(name)
        dirs[:] = sorted(keep, key=str.casefold)
        for name in sorted(files, key=str.casefold):
            if name.lower().endswith(suffixes):
                yield Path(folder) / name


def list_model_paths(models_dir: Path, kind: str, recent=()) -> list[Path]:
    """Keep valid recent paths first, then add models in stable directory order.

    Each split RVC model is represented by its encoder, even if a decoder was
    previously selected. A .pth is a candidate until checked by the converter.
    """
    if kind == "rvc":
        suffixes = (".pth", ".enc.onnx", ".dec.onnx")
    elif kind == "beatrice":
        suffixes = (".toml",)
    else:
        raise ValueError("Expected 'rvc' or 'beatrice'")
    found = {}
    # The matching encoder is always present for a complete pair. Scan it once.
    scan_suffixes = (".pth", ".enc.onnx") if kind == "rvc" else suffixes
    for item in chain(recent, _candidates(models_dir, scan_suffixes)):
        if not isinstance(item, (str, Path)) or not str(item).lower().endswith(suffixes):
            continue
        try:
            path = Path(item).expanduser().resolve(strict=True)
            if path in found or not path.is_file() or not path.stat().st_size:
                continue
            name = path.name.lower()
            if not name.endswith(suffixes):
                continue
            if kind == "beatrice":
                from beatrice_engine import list_models
                if not list_models(path):
                    continue
            elif name.endswith(".onnx"):
                from lite_models import _pair
                path, _, _ = _pair(path)
            found[path] = None
        except (ValueError, OSError, RuntimeError):
            # Stale settings or one malformed pack must not hide other models.
            continue
    return list(found)


def _short(text, limit):
    if len(text) <= limit:
        return text
    tail = limit // 3
    return text[:limit - tail - 1] + "…" + text[-tail:]


def _title(path):
    if path.name.lower() == "beatrice_paraphernalia_jvs.toml":
        return "Beatrice JVS"
    if path.name.lower().endswith((".enc.onnx", ".dec.onnx")):
        stem = path.name[:-len(".enc.onnx")]
        if stem.casefold() == "voice" and path.parent.name:
            stem = path.parent.name
        return _short(stem, 29) + " · ONNX"
    return _short(path.stem, 36)


def model_labels(paths) -> list[str]:
    """Unique combobox titles in input order, including for names that truncate alike."""
    paths = [Path(path) for path in paths]
    titles = [_title(path) for path in paths]
    counts = Counter(title.casefold() for title in titles)
    labels, used = [], set()
    for path, title in zip(paths, titles):
        if counts[title.casefold()] > 1 and path.parent.name:
            title = _short(title, 21) + " · " + _short(path.parent.name, 12)
        label = title
        n = 1
        while label.casefold() in used:
            n += 1
            suffix = f" ({n})"
            label = _short(title, 36 - len(suffix)) + suffix
        labels.append(label)
        used.add(label.casefold())
    return labels
