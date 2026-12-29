"""User-initiated installation of the official Windows Beatrice 2 VST3 + JVS pack."""
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPRedirectHandler, Request
from zipfile import ZipFile


HOME_URL = "https://prj-beatrice.com/"
DOWNLOAD_URL = "https://storage.prj-beatrice.com/beatrice_2.0.0-rc.3_win.zip"
_ZIP_SIZE = 41_075_461
_ZIP_SHA256 = "fa5b05196796194155618360079eff5471cad5f58fbd108b5a0c6948ca2bf0a1"
_PACK = "beatrice_2.0.0-rc.3"
_ALT = _PACK + "-jvs"
_PLUGIN = _PACK + ".vst3"
_JVS = "beatrice_paraphernalia_jvs"
_MODEL = Path(_JVS, _JVS + ".toml")
_TOML_SHA256 = "a2f1ccd0a4ee3ed4280ba3036a96001453bd8e604db3cb37197bedbc9ddbefd8"
_REQUIRED = {
    Path(_PLUGIN, "Contents", "x86_64-win", _PLUGIN): 5_644_288,
    Path(_JVS, "embedding_setter.bin"): 264_192,
    Path(_JVS, "phone_extractor.bin"): 7_244_608,
    Path(_JVS, "pitch_estimator.bin"): 3_499_136,
    Path(_JVS, "speaker_embeddings.bin"): 22_993_408,
    Path(_JVS, "waveform_generator.bin"): 7_921_664,
}


def default_model(models_dir: Path) -> Path | None:
    """Fast offline lookup. The VST host separately verifies the DLL before loading it."""
    root = Path(models_dir)
    # Windows "Extract All" often adds another directory named after the zip.
    for folder in (root / _PACK, root / _ALT, root, root / (_PACK + "_win") / _PACK, root / _PACK / _PACK):
        model = folder / _MODEL
        try:
            if model.stat().st_size != 28_679 or hashlib.sha256(model.read_bytes()).hexdigest() != _TOML_SHA256:
                continue
            if all((folder / p).is_file() and (folder / p).stat().st_size == n for p, n in _REQUIRED.items()):
                return model
        except OSError:
            continue
    return None


class _DirectOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _source(archive):
    if archive is not None:
        return Path(archive).open("rb")
    request = Request(DOWNLOAD_URL, headers={"User-Agent": "VoiceStudioLite/0.3"})
    return build_opener(_DirectOnly).open(request, timeout=12)


def _check_cancel(cancelled):
    if cancelled():
        raise InterruptedError("Beatrice 설치를 취소했어요.")


def _verified_copy(archive, target, progress, cancelled):
    action = "공식 ZIP 다운로드" if archive is None else "선택한 ZIP 확인"
    progress(f"{action} 중 · 41 MB")
    _check_cancel(cancelled)
    try:
        source = _source(archive)
    except (OSError, HTTPException) as exc:
        if archive is not None:
            raise OSError("선택한 ZIP을 열 수 없어요. 경로와 읽기 권한을 확인하세요.") from exc
        status = ""
        if isinstance(exc, HTTPError):
            status = f" (HTTP {exc.code})"
            exc.close()
        raise OSError(f"공식 다운로드에 실패했어요{status}. 공식 사이트에서 Windows rc.3 ZIP을 받아 가져오세요.") from exc

    digest = hashlib.sha256()
    count = percent = 0
    with source, target.open("xb") as output:
        while True:
            _check_cancel(cancelled)
            try:
                data = source.read(256 * 1024)
            except (OSError, HTTPException) as exc:
                raise OSError("ZIP을 읽는 중 연결이 끊겼어요. 파일 또는 네트워크를 확인하세요.") from exc
            if not data:
                break
            count += len(data)
            if count > _ZIP_SIZE:
                break
            digest.update(data)
            output.write(data)
            current = count * 100 // _ZIP_SIZE
            if current != percent:
                progress(f"{action} 중 · {current}%")
                percent = current
    if count != _ZIP_SIZE or digest.hexdigest() != _ZIP_SHA256:
        raise ValueError("공식 Windows 2.0.0-rc.3 원본 ZIP과 일치하지 않아요. 공식 사이트에서 다시 받아 주세요.")


def install(models_dir: Path, archive: Path | None = None, progress=lambda text: None,
            cancelled=lambda: False) -> Path:
    """Stage and authenticate the full pack before publishing it in a single rename."""
    root = Path(models_dir)
    _check_cancel(cancelled)
    existing = default_model(root)
    if existing and archive is None:
        return existing
    root.mkdir(parents=True, exist_ok=True)
    destination = root / _PACK
    if os.path.lexists(destination):
        destination = root / _ALT
    if not existing and os.path.lexists(destination):
        raise FileExistsError("기존 Beatrice 폴더를 보존했어요. 불완전한 설치 폴더를 옮긴 뒤 다시 시도하세요.")
    with TemporaryDirectory(prefix=".bea-", dir=root) as temp:
        stage = Path(temp)
        target = stage / "official.zip"
        _verified_copy(archive, target, progress, cancelled)
        _check_cancel(cancelled)
        if existing:
            return existing
        progress("Beatrice 2와 JVS 모델을 설치하는 중")
        # The fixed digest authenticates every path and file, including both license notices.
        with ZipFile(target) as pack:
            for item in pack.infolist():
                _check_cancel(cancelled)
                pack.extract(item, stage)
        if default_model(stage) != stage / _PACK / _MODEL:
            raise ValueError("설치 파일이 완전하지 않아요. 공식 Windows ZIP을 확인하세요.")
        _check_cancel(cancelled)
        try:
            (stage / _PACK).rename(destination)
        except OSError:
            winner = default_model(root)
            if winner:
                return winner
            raise
        return destination / _MODEL
