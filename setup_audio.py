"""Fetch the pinned Windows x64 render DLL for a source checkout."""
import argparse
import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from lite_audio import DLL, DLL_SHA256

VERSION = "0.1.0-preview.2"
NAME = f"Resonavi-Audio-{VERSION}-win-x64"
URL = f"https://github.com/ResonaviLabs/resonavi-audio/releases/download/v{VERSION}/{NAME}.zip"
ZIP_SHA256 = "23dd1168532001485a58a8a6d9b24b5e742c3f08643a0f4a38e85a2a5414257e"
LICENSE_SHA256 = "0dbc647e57772ee9a51f4e9bd280dcfc74a241b89633de99625ad98f125334c7"


def install(archive=None):
    if archive is None:
        with urlopen(URL, timeout=30) as response:
            package = response.read(2 * 1024 * 1024)
    else:
        package = archive.read_bytes()
    if hashlib.sha256(package).hexdigest() != ZIP_SHA256:
        raise ValueError("Resonavi Audio ZIP SHA-256 mismatch")
    with ZipFile(io.BytesIO(package)) as source:
        payload = source.read(f"{NAME}/bin/{DLL.name}")
    if hashlib.sha256(payload).hexdigest() != DLL_SHA256:
        raise ValueError("Resonavi Audio DLL SHA-256 mismatch")
    if hashlib.sha256((DLL.parent / "LICENSE").read_bytes()).hexdigest() != LICENSE_SHA256:
        raise ValueError("Restore audio/LICENSE from the Lite source archive")
    with tempfile.TemporaryDirectory(dir=DLL.parent) as temp:
        staged = Path(temp) / DLL.name
        staged.write_bytes(payload)
        staged.replace(DLL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help=f"Local {NAME}.zip for offline setup")
    install(parser.parse_args().archive)
    print(f"Installed Resonavi Audio {VERSION}")
