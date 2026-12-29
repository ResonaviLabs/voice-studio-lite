"""Model discovery needs no external downloads, learned weights or audio devices."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lite_library import list_model_paths, model_labels


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.models = self.root / "models"

    def file(self, relative, contents=b"model"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def test_recent_paths_first_then_sorted_local_models(self):
        outside = self.file("다운로드/목소리.pth")
        a = self.file("models/a.PTH")
        z = self.file("models/Z.pth")
        sub = self.file("models/nested/b.pth")
        self.file("models/empty.pth", b"")
        self.file("models/.cache/old.pth")
        self.file("models/plugin.VST3/Contents/unrelated.pth")
        self.file("models/venv/Lib/site-packages/hook.pth")
        recent = [None, 1, "", "bad\x00.pth", str(self.root / "moved.pth"),
                  str(z), str(outside), str(z), str(outside)]
        with patch("lite_models.prepare_voice", side_effect=AssertionError):
            self.assertEqual(list_model_paths(self.models, "rvc", recent), [z, outside, a, sub])
            self.assertEqual(list_model_paths(self.models, "rvc"), [a, z, sub])
            self.assertEqual(list_model_paths(self.root / "missing", "rvc", recent), [z, outside])
        with self.assertRaises(ValueError):
            list_model_paths(self.models, "invalid")

    def test_split_models_validate_both_graphs_and_rate(self):
        enc = self.file("models/한글/voice.enc.onnx")
        dec = self.file("models/한글/voice.dec.onnx")
        self.file("models/f.enc.onnx")
        self.file("models/alone.dec.onnx")
        self.file("models/hubert.onnx")
        self.file("models/no.enc.onnx", b"")
        self.file("models/no.dec.onnx")
        self.file("models/wrong/a.enc.onnx")
        self.file("models/wrong/a.dec.onnx")
        self.file("models/wrong/model.json", b'{"sample_rate":40000}')
        self.assertEqual(list_model_paths(self.models, "rvc", [str(dec), str(enc)]), [enc])
        self.assertEqual(model_labels([enc]), ["한글 · ONNX"])
        self.file("models/한글/model.json", b'{"sample_rate":32000}')
        self.assertEqual(list_model_paths(self.models, "rvc"), [enc])
        dec.unlink()
        self.assertEqual(list_model_paths(self.models, "rvc", [str(enc)]), [])

    def test_beatrice_filters_incomplete_packs_and_keeps_engines_separate(self):
        pth = self.file("models/mine.pth")
        path = self.file("models/jvs/beatrice_paraphernalia_jvs.toml", b"""
            [model]
            version = "2.0.0-rc.0"
            [voice.0]
            name = "A"
            description = ""
            average_pitch = 45.2
            [voice.0.portrait]
            path = ""
            description = ""
        """)
        for name in ("phone_extractor", "pitch_estimator", "waveform_generator", "speaker_embeddings"):
            self.file(f"models/jvs/{name}.bin")
        self.file("models/broken.toml", b"[")
        recent = [str(path), str(pth)]
        self.assertEqual(list_model_paths(self.models, "beatrice", recent), [])
        self.file("models/jvs/embedding_setter.bin")
        with patch("beatrice_engine.open_model", side_effect=AssertionError):
            self.assertEqual(list_model_paths(self.models, "beatrice"), [path])
            self.assertEqual(list_model_paths(self.models, "beatrice", recent), [path])
            self.assertEqual(list_model_paths(self.models, "rvc", recent), [pth])
        self.assertEqual(model_labels([path]), ["Beatrice JVS"])

    def test_duplicate_names_short_labels_even_with_parent_collisions(self):
        repeated = "길" * 64
        paths = ["a/test.pth", "b/TEST.pth", "c/b/test.pth", "d/b/test.pth",
                 f"a/{repeated}1{repeated}.toml", f"a/{repeated}2{repeated}.toml"]
        labels = model_labels(paths)
        self.assertEqual(len(paths), len({s.casefold() for s in labels}))
        self.assertTrue(all(0 < len(s) <= 36 for s in labels))
        self.assertIn("a", labels[0])
        self.assertIn("b", labels[1])
        self.assertEqual(model_labels([]), [])


if __name__ == "__main__":
    unittest.main()
