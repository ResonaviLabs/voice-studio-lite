"""Source checkout setup and load guards. No network, DLL or audio devices."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import lite_audio
import setup_audio


class SetupAudioTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.dll = self.folder / "resonavi_audio.dll"
        self.dll.write_bytes(b"original")
        license_path = setup_audio.DLL.parent / "LICENSE"
        (self.folder / "LICENSE").write_bytes(license_path.read_bytes())
        self.archive = self.folder / "fixture.zip"
        with ZipFile(self.archive, "w") as z:
            z.writestr(f"{setup_audio.NAME}/bin/{self.dll.name}", b"new")
            z.writestr(f"{setup_audio.NAME}/bin/other.exe", b"excluded")
        self.enterContext(patch.object(setup_audio, "DLL", self.dll))
        self.enterContext(patch.object(lite_audio, "DLL", self.dll))
        self.enterContext(patch.object(setup_audio, "urlopen", side_effect=AssertionError))

    def test_offline_setup_verifies_both_hashes_before_replacement(self):
        with self.assertRaisesRegex(ValueError, "ZIP"):
            setup_audio.install(self.archive)
        self.assertEqual(self.dll.read_bytes(), b"original")
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        with patch.object(setup_audio, "ZIP_SHA256", digest):
            with self.assertRaisesRegex(ValueError, "DLL"):
                setup_audio.install(self.archive)
            self.assertEqual(self.dll.read_bytes(), b"original")
            with patch.object(setup_audio, "DLL_SHA256", hashlib.sha256(b"new").hexdigest()):
                setup_audio.install(self.archive)
        self.assertEqual(self.dll.read_bytes(), b"new")
        self.assertFalse(list(self.folder.rglob("*.exe")))

    def test_bad_and_missing_files_never_load(self):
        with patch.object(lite_audio.c, "CDLL") as load:
            with self.assertRaisesRegex(RuntimeError, "DLL"):
                lite_audio._load()
            with patch.object(lite_audio, "DLL", self.folder / "missing.dll"):
                with self.assertRaisesRegex(RuntimeError, "DLL"):
                    lite_audio._load()
        load.assert_not_called()
