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


def _valid_gain(value):
    return type(value) in (int, float) and -30 <= value <= 12


def valid_preset_name(value):
    return isinstance(value, str) and 0 < len(value) <= 40 and value == value.strip() and value.isprintable()


class ModelVolumes:
    """Only output gain follows the model. Preserve the pre-migration global gain."""

    def __init__(self, models_dir, state):
        self.root = models_dir.resolve()
        self.current = None
        raw = state.get("model_volumes")
        raw = raw if isinstance(raw, dict) else {}
        live = state.get("live")
        live = live if isinstance(live, dict) else {}
        legacy = live.get("output_db", state.get("출력 음량", 0))
        baseline = raw.get("baseline", 0) if "model_volumes" in state else legacy
        self.baseline = baseline if _valid_gain(baseline) else 0
        self.items = {}
        items = raw.get("items")
        if isinstance(items, dict):
            for key, entry in items.items():
                if not isinstance(entry, dict):
                    continue
                value, names = entry.get("latest"), entry.get("presets")
                self.items[key] = dict(
                    latest=value if _valid_gain(value) else self.baseline,
                    presets={k: v for k, v in names.items() if valid_preset_name(k) and _valid_gain(v)}
                    if isinstance(names, dict) else {})

    def select(self, kind, path, speaker):
        # list_model_paths resolves the path and normalizes split ONNX pairs.
        key = None
        if path and (kind == "rvc" or speaker >= 0):
            source = path.relative_to(self.root) if path.is_relative_to(self.root) else path
            key = f"{kind}:{speaker if kind == 'beatrice' else 0}:{os.path.normcase(source)}"
        if self.current == key:
            return False
        self.current = key
        if key is not None:
            self.items.setdefault(key, dict(latest=self.baseline, presets={}))
        return True

    @property
    def latest(self):
        return self.items[self.current]["latest"] if self.current else self.baseline

    @property
    def presets(self):
        return self.items[self.current]["presets"] if self.current else {}

    def change(self, value):
        if self.current and _valid_gain(value) and value != self.latest:
            self.items[self.current]["latest"] = value
            return True
        return False

    def export(self):
        return dict(baseline=self.baseline, items=self.items)
