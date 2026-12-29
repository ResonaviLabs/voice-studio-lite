"""Exercise the Beatrice installer without touching installed models or the network."""
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

import beatrice_setup as setup


ARCHIVE = Path(os.environ.get("BEATRICE_TEST_ZIP",
                              Path(__file__).resolve().parents[2] / "build-temp/beatrice-lite/official.zip"))


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.models = Path(temp.name) / "테스트 모델"
        opener = patch.object(setup, "build_opener")
        self.open = opener.start().return_value.open
        self.addCleanup(opener.stop)

    def test_cancel_before_network(self):
        with self.assertRaises(InterruptedError):
            setup.install(self.models, cancelled=lambda: True)
        self.assertFalse(self.models.exists())
        self.open.assert_not_called()

    def test_network_refusal_offers_offline_import(self):
        self.open.side_effect = HTTPError(setup.DOWNLOAD_URL, 403, "Forbidden", {}, None)
        with self.assertRaisesRegex(OSError, "403.*ZIP"):
            setup.install(self.models)
        self.assertEqual(self.open.call_args.args[0].full_url, setup.DOWNLOAD_URL)
        self.assertEqual(list(self.models.iterdir()), [])

    def test_wrong_archive_is_never_extracted(self):
        fake = self.models.parent / "beatrice_2.0.0-rc.3_win.zip"
        with ZipFile(fake, "w") as pack:
            pack.writestr("../wrong", b"untrusted")
        with patch.object(setup, "_ZIP_SIZE", fake.stat().st_size), patch.object(setup, "ZipFile") as z:
            with self.assertRaisesRegex(ValueError, "원본 ZIP"):
                setup.install(self.models, fake)
            z.assert_not_called()
        self.assertEqual(list(self.models.iterdir()), [])
        self.assertTrue(fake.exists())
        self.open.assert_not_called()

    def test_mid_download_cancellation_discards_temporary_files(self):
        self.open.return_value = BytesIO(bytes(600_000))
        updates = []
        with self.assertRaises(InterruptedError):
            setup.install(self.models, progress=updates.append, cancelled=lambda: len(updates) >= 2)
        self.assertTrue(self.open.return_value.closed)
        self.assertEqual(list(self.models.iterdir()), [])

    @unittest.skipUnless(ARCHIVE.is_file(), "Set BEATRICE_TEST_ZIP to the official Windows rc.3 pack.")
    def test_real_local_import_and_reuse(self):
        from beatrice_engine import list_voices
        model = setup.install(self.models, ARCHIVE)
        self.assertEqual(len(list_voices(model)), 100)
        self.assertEqual(setup.default_model(self.models), model)
        self.assertEqual(setup.install(self.models), model)
        self.open.assert_not_called()
        with ZipFile(ARCHIVE) as pack:
            for item in pack.infolist():
                if not item.is_dir():
                    self.assertEqual((self.models / item.filename).read_bytes(), pack.read(item))
        folder = self.models / (setup._PACK + "_win")
        folder.mkdir()
        (self.models / setup._PACK).rename(folder / setup._PACK)
        self.assertEqual(setup.default_model(self.models), folder / model.relative_to(self.models))
        (folder / setup._PACK / setup._JVS / "phone_extractor.bin").unlink()
        self.assertIsNone(setup.default_model(self.models))

    @unittest.skipUnless(ARCHIVE.is_file(), "Set BEATRICE_TEST_ZIP to the official Windows rc.3 pack.")
    def test_simulated_download_preserves_conflicting_install(self):
        existing = self.models / setup._PACK / setup._MODEL
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"keep my customization")
        with ARCHIVE.open("rb") as stream:
            self.open.return_value = stream
            model = setup.install(self.models)
        self.assertEqual(model, self.models / setup._ALT / setup._MODEL)
        self.assertEqual(setup.default_model(self.models), model)
        self.assertEqual(existing.read_bytes(), b"keep my customization")
        self.assertEqual(len(list(self.models.iterdir())), 2)

    @unittest.skipUnless(ARCHIVE.is_file(), "Set BEATRICE_TEST_ZIP to the official Windows rc.3 pack.")
    def test_cancel_at_extraction_leaves_no_partial_pack(self):
        updates = []
        with self.assertRaises(InterruptedError):
            setup.install(self.models, ARCHIVE, progress=updates.append,
                          cancelled=lambda: bool(updates and "설치" in updates[-1]))
        self.assertEqual(list(self.models.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
