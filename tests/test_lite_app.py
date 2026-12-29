"""Hidden Tk interaction tests. No audio device, GPU, installer or model runtime."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk is not installed")
class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"No Tk display available: {exc}") from exc
        cls.root.withdraw()
        cls.addClassCleanup(cls.root.destroy)

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.models = self.base / "models"
        self.models.mkdir()
        self.settings = self.base / ".cache" / "settings.json"
        self.inputs = {"Mic 1": 0, "Mic 2": 1}
        self.outputs = {"Headphones": 2, "CABLE Input": 3}
        self.devices = self.enterContext(patch("audio_io.devices", return_value=(self.inputs, self.outputs)))
        self.enterContext(patch("lite_app.adapters", return_value=[]))
        self.enterContext(patch("lite_app.mp.Process", side_effect=AssertionError("unexpected inference")))
        self.enterContext(patch("beatrice_setup.install", side_effect=AssertionError("unexpected install")))
        self.dialog = self.enterContext(patch("lite_app.messagebox.showerror"))
        self.errors = []
        self.root.report_callback_exception = lambda cls, err, tb: self.errors.append(err)

    def dispose(self):
        self.root.update_idletasks()
        for job in self.root.tk.call("after", "info"):
            self.root.after_cancel(job)
        for child in self.root.winfo_children():
            child.destroy()

    def tearDown(self):
        self.dispose()
        self.assertEqual(self.errors, [], "Tk callback failed")

    def launch(self, state=None):
        from lite_app import Studio
        self.dispose()
        if state is not None:
            self.settings.parent.mkdir(exist_ok=True)
            self.settings.write_text(json.dumps(state), encoding="utf-8")
        studio = Studio(self.root, base=self.base)
        self.root.update_idletasks()
        return studio

    def checkpoint(self, name="demo.pth"):
        path = self.models / name
        path.write_bytes(b"placeholder")
        return path

    def pack(self):
        folder = self.models / "voices"
        folder.mkdir()
        for stem in ("phone_extractor", "pitch_estimator", "speaker_embeddings",
                     "waveform_generator", "embedding_setter"):
            (folder / (stem + ".bin")).write_bytes(b"placeholder")
        path = folder / "demo.toml"
        content = '[model]\nversion = "2.0.0-rc.0"\n'
        for index, name in enumerate(("봄", "Summer", "가을")):
            content += f"""
                [voice.{index}]
                name = "{name}"
                description = ""
                average_pitch = 50
                [voice.{index}.portrait]
                path = ""
                description = ""
            """
        path.write_text(content, encoding="utf-8")
        return path

    def test_help_prefers_korean_manual_and_falls_back_to_legacy_readme(self):
        app = self.launch()
        english = self.base / "README.md"
        korean = self.base / "README.ko.md"
        english.touch()
        with patch("subprocess.Popen") as open_file:
            app.help()
            open_file.assert_called_once_with(["notepad.exe", str(english)])
            open_file.reset_mock()
            korean.touch()
            app.help()
            open_file.assert_called_once_with(["notepad.exe", str(korean)])

    def test_uninstalled_beatrice_opens_setup_without_starting_download(self):
        app = self.launch()
        app.kinds["beatrice"].invoke()
        self.assertTrue(app.install_page.winfo_manager())
        self.assertIsNone(app.installing)
        self.assertIsNone(app.model)
        self.assertEqual(str(app.engine["state"]), "disabled")
        self.assertEqual(app.test["state"], "disabled")
        app.go.invoke()
        self.assertEqual(app.kind, "rvc")
        self.assertFalse(app.install_page.winfo_manager())
        self.assertTrue(app.tabs.winfo_manager())

    def test_legacy_rvc_settings_and_independent_engine_profiles(self):
        from lite_workspace import ECO
        self.checkpoint("a.pth")
        chosen = self.checkpoint("b.pth")
        pack = self.pack()
        app = self.launch(dict(model=str(chosen), block=360, device=ECO,
                               음높이=4, 포먼트=-1, live={"gate_db": -55}))
        self.assertEqual((app.kind, app.model, app.block.get(), app.engine.get()),
                         ("rvc", chosen, "360 ms", ECO))
        values = app.live_values()
        self.assertEqual((values.pitch, values.formant, values.gate_db), (4, -1, -55))
        app.tabs.items[2].invoke()
        self.assertIs(app.tabs.pages[2], app.rvc_tab)
        app.kinds["beatrice"].invoke()
        self.assertIs(app.tabs.pages[2], app.speaker_tab)
        self.assertEqual(app.tabs.index, 2)
        self.assertEqual((app.model, app.block.get()), (pack, "20 ms"))
        app.engine.current(2)
        app.block.set("40 ms")
        app.dark_action.invoke()
        self.assertTrue(app.dark)
        dark_bg = app.root["background"]
        app.kinds["rvc"].invoke()
        self.assertIs(app.tabs.pages[2], app.rvc_tab)
        self.assertEqual((app.engine.get(), app.block.get()), (ECO, "360 ms"))
        app.remember()
        app = self.launch()
        self.assertTrue(app.dark)
        self.assertEqual(app.root["background"], dark_bg)
        self.assertEqual((app.model, app.engine.get(), app.block.get()), (chosen, ECO, "360 ms"))
        app.dark_action.invoke()
        self.assertNotEqual(app.root["background"], dark_bg)
        app.kinds["beatrice"].invoke()
        self.assertEqual((app.model, app.engine.current(), app.block.get()), (pack, 2, "40 ms"))

    def test_legacy_speaker_search_filtered_selection_and_saved_favorites(self):
        pack = self.pack()
        app = self.launch(dict(model=str(pack), voice=2, block=30))
        self.assertEqual((app.kind, app.engine.current(), app.block.get()), ("beatrice", 2, "30 ms"))
        app.filter.set("  sUmM  ")
        self.assertEqual(app.visible, [1])
        app.speakers.selection_set(0)
        app.choose_speaker(None)
        self.assertEqual(app.engine.current(), 1)
        app.favorite.invoke()
        app.filter.set("가을")
        self.assertEqual(app.visible, [2])
        app.fav_only.set(True)
        app.filter.set("가을")
        self.assertEqual(app.visible, [])
        app.filter.set("")
        self.assertEqual(app.visible, [1])
        app.remember()
        app = self.launch()
        self.assertEqual(app.engine.current(), 1)
        app.fav_only.set(True)
        app.list_speakers()
        self.assertEqual(app.visible, [1])
        app.favorite.invoke()
        self.assertEqual(app.visible, [])

    def test_pitch_method_persists_across_engines_and_theme(self):
        chosen = self.checkpoint()
        self.pack()
        app = self.launch(dict(model=str(chosen), block=240))
        self.assertEqual(app.pitch_method.get(), "RMVPE")
        self.assertEqual(app.settings_now()["pitch_method"], "rmvpe")
        app.pitch_link.invoke()
        self.assertIs(app.tabs.pages[app.tabs.index], app.rvc_tab)
        app.pitch_method.current(1)
        app.pitch_method.event_generate("<<ComboboxSelected>>")
        self.assertIn("AstraF0", app.pitch_link.text)
        app.dark_action.invoke()
        app.kinds["beatrice"].invoke()
        self.assertFalse(app.pitch_link.winfo_manager())
        self.assertFalse(app.rvc_tab.winfo_manager())
        self.assertIs(app.tabs.pages[app.tabs.index], app.speaker_tab)
        app.remember()
        self.assertEqual(json.loads(self.settings.read_text(encoding="utf-8"))["pitch_method"], "astraf0")
        app = self.launch()
        self.assertEqual(app.kind, "beatrice")
        app.kinds["rvc"].invoke()
        app.refresh_all()
        self.assertEqual(app.pitch_method.get(), "AstraF0")
        self.assertIn("AstraF0", app.pitch_link.text)
        app.pitch_method.current(0)
        self.assertEqual(app.settings_now()["pitch_method"], "rmvpe")

    def test_pitch_method_invalid_setting_and_worker_requests(self):
        self.checkpoint()
        app = self.launch(dict(pitch_method=["unknown"]))
        self.assertEqual(app.settings_now()["pitch_method"], "rmvpe")
        for check, method in ((True, "AstraF0"), (False, "RMVPE")):
            with self.subTest(check=check), patch("lite_app.mp") as mp:
                app.pitch_method.set(method)
                app.start(check)
                req = mp.Process.call_args.kwargs["args"][0]
                self.assertEqual((req["check"], req["pitch_method"]), (check, method.lower()))
                self.assertEqual(str(app.pitch_method["state"]), "disabled")
                app.process = None
                app.lock(False)
                self.assertEqual(str(app.pitch_method["state"]), "readonly")

    def test_content_gpu_is_opt_in_only_for_live_rvc(self):
        model = self.checkpoint()
        self.pack()
        app = self.launch(dict(model=str(model), content_gpu=True))
        app.tabs.items[4].invoke()
        self.root.update_idletasks()
        page = app.tabs.pages[4]
        # Width and height available to the page at the minimum 914 x 650 layout.
        self.assertLessEqual(page.winfo_reqwidth(), 476)
        self.assertLessEqual(page.winfo_reqheight(), 383)
        self.assertFalse(app.content_gpu.get())
        with patch("lite_app.mp") as mp:
            def start(check, enabled):
                app.start(check)
                self.assertIs(mp.Process.call_args.kwargs["args"][0]["content_gpu"], enabled)
                self.assertTrue(app.content_gpu_button.instate(["disabled"]))

            def stop():
                app.process = None
                app.lock(False)

            start(False, False)
            message = "변환을 멈추고 GPU 실험 준비를 켜세요."
            app.handle("contentvec", dict(available=False, active="original", error=message))
            self.assertEqual(app.content_note["text"], message)
            self.assertTrue(all(b["state"] == "disabled" for b in app.content_buttons.values()))
            stop()
            app.content_gpu_button.invoke()
            app.dark_action.invoke()
            self.assertTrue(app.content_gpu.get())
            start(True, False)
            stop()
            start(False, True)
            stop()
            app.kinds["beatrice"].invoke()
            start(False, False)
            stop()
        self.assertNotIn("content_gpu", json.loads(self.settings.read_text(encoding="utf-8")))
        self.assertFalse(self.launch().content_gpu.get())

    def test_content_switch_is_live_and_keeps_preference_separate(self):
        from live_controls import CONTENT_PROFILES, Controls
        model = self.checkpoint()
        self.pack()
        app = self.launch(dict(model=str(model), live={"content_index": 3}))
        self.assertEqual(app.live_values().content_profile, "original")
        app.tabs.items[4].invoke()
        self.assertEqual(app.tabs.index, 4)
        self.assertTrue(all(b["state"] == "normal" for b in app.content_buttons.values()))
        with patch("lite_app.mp") as mp:
            mp.Array.side_effect = lambda kind, values: list(values)
            app.start(False)
            def report(name, **overrides):
                state = dict(available=True, active=name, requested=name, selection=name,
                             enabled_profiles=list(CONTENT_PROFILES), error="")
                app.handle("contentvec", {**state, **overrides})
            report("original")
            app.content_buttons["fast"].invoke()
            report("fast", active="original")
            self.assertIn("전환 중", app.content_note["text"])
            app.content_buttons["original"].invoke()
            self.assertEqual(Controls(*app.params).content_profile, "original")
            report("original")
            for profile in ("balanced", "fast", "quality", "original", "balanced"):
                app.content_buttons[profile].invoke()
                self.assertEqual(Controls(*app.params).content_profile, profile)
                self.assertIn("전환 중", app.content_note["text"])
                # A previous in-flight update must not override a newer click.
                report("fast" if profile == "original" else "original")
                self.assertEqual(app.content_pending, profile)
                report(profile)
                self.assertEqual(app.content_buttons[profile].variant, "active")
                app.live_widgets["pitch"].set(4)
                app.dark_action.invoke()
                self.assertEqual(Controls(*app.params).content_profile, profile)
            self.assertNotIn("content_index", app.settings_now()["live"])
            self.assertEqual(mp.Process.call_count, 1)
            report("original", selection="balanced", enabled_profiles=["original", "quality"], error="복귀")
            self.assertEqual(app.content_note["text"], "복귀")
            self.assertEqual(app.live_values().content_profile, "original")
            self.assertEqual(app.settings_now()["content_profile"], "balanced")
            self.assertEqual(app.content_buttons["fast"]["state"], "disabled")
            app.content_buttons["quality"].invoke()
            report("quality")
            app.process = None
            app.lock(False)
            self.assertEqual(app.live_values().content_profile, "original")
            self.assertTrue(all(b["state"] == "normal" for b in app.content_buttons.values()))
            self.assertEqual(app.content_buttons["quality"].variant, "active")
            app.start(True)
            self.assertEqual(Controls(*app.params).content_profile, "original")
            self.assertIn("성능 검사", app.content_note["text"])
            self.assertTrue(all(b["state"] == "disabled" for b in app.content_buttons.values()))
            app.process = None
            app.lock(False)
        app.kinds["beatrice"].invoke()
        self.assertFalse(app.tabs.items[4].winfo_manager())
        self.assertEqual(app.tabs.index, 2)
        app.kinds["rvc"].invoke()
        self.assertTrue(app.tabs.items[4].winfo_manager())

    def test_saved_experiments_appear_only_in_rvc_and_restore_before_start(self):
        from live_controls import Controls
        model = self.checkpoint()
        self.pack()
        app = self.launch(dict(model=str(model), content_profile=["invalid"],
                               live={"uv": -1, "ending": "bad", "micro": 110}))
        app.tabs.items[5].invoke()
        self.root.update_idletasks()
        page = app.tabs.pages[5]
        self.assertLessEqual(page.winfo_reqwidth(), 476)
        self.assertLessEqual(page.winfo_reqheight(), 383)
        self.assertEqual(app.live_values(), Controls())
        self.assertEqual(app.content_preference, "original")
        for key, value in (("uv", 25), ("ending", 55), ("micro", 100)):
            app.live_widgets[key].set(value)
        app.kinds["beatrice"].invoke()
        self.assertFalse(app.tabs.items[5].winfo_manager())
        self.assertEqual(app.tabs.index, 2)
        app.kinds["rvc"].invoke()
        app.content_buttons["quality"].invoke()
        app.remember()
        app = self.launch()
        self.assertEqual(app.content_preference, "quality")
        self.assertFalse(app.content_gpu.get())
        with patch("lite_app.mp") as mp:
            mp.Array.side_effect = lambda kind, values: list(values)
            app.start(False)
            controls = Controls(*app.params)
            self.assertEqual(controls.content_profile, "quality")
            self.assertEqual((controls.uv, controls.ending, controls.micro), (25, 55, 100))
            app.live_widgets["micro"].set(20)
            self.assertEqual(Controls(*app.params).micro, 20)
            app.reset(("uv", "ending", "micro"))
            self.assertEqual(Controls(*app.params), Controls(content_index=3))
            app.handle("contentvec", dict(available=False, active="original",
                                          requested="original", selection="quality",
                                          enabled_profiles=["original"], error="준비 실패"))
            self.assertEqual(Controls(*app.params), Controls())
            self.assertEqual(app.settings_now()["content_profile"], "quality")
            self.assertEqual(mp.Process.call_count, 1)
            app.process = None
            app.lock(False)

    def test_audio_selection_refresh_and_live_controls(self):
        from lite_workspace import OFF
        model = self.checkpoint()
        app = self.launch()
        self.assertEqual((app.mic.get(), app.out.get(), app.monitor.get()), ("Mic 1", "CABLE Input", OFF))
        self.assertEqual(app.live_widgets["monitor_db"]["state"], "disabled")
        app.mic.set("Mic 2")
        app.monitor.set("Headphones")
        app.refresh_controls()
        self.assertEqual(app.live_widgets["monitor_db"]["state"], "normal")
        app.noise_button.invoke()
        app.live_widgets["strength"].set(55)
        app.live_widgets["gate_db"].set(-60)
        app.live_widgets["high_hz"].set(180)
        app.live_widgets["low_hz"].set(200)
        self.assertEqual(app.live_values().high_hz, 200)
        app.remember()
        app = self.launch()
        self.assertEqual((app.mic.get(), app.monitor.get()), ("Mic 2", "Headphones"))
        self.assertTrue(app.denoise.get())
        self.assertEqual((app.live_values().strength, app.live_values().gate_db), (55, -60))
        self.devices.return_value = ({"Other": 1}, {"CABLE Input": 3})
        app.refresh_all()
        self.assertEqual((app.model, app.mic.current(), app.monitor.get()), (model, -1, OFF))
        self.assertEqual(app.live_widgets["monitor_db"]["state"], "disabled")

    @unittest.skipUnless(os.getenv("BEATRICE_TEST_JVS"), "Optional JVS model directory")
    def test_real_jvs_voice_count_and_last_speaker(self):
        from beatrice_engine import list_models
        model, = list_models(Path(os.environ["BEATRICE_TEST_JVS"]).resolve())
        app = self.launch()
        app.configure_model(model)
        self.dialog.assert_not_called()
        self.assertEqual((app.kind, len(app.visible)), ("beatrice", 100))
        app.filter.set("JVS100")
        self.assertEqual(app.visible, [99])
        app.speakers.selection_set(0)
        app.choose_speaker(None)
        app.remember()
        app = self.launch()
        self.assertEqual((app.model, app.engine.current()), (model, 99))


if __name__ == "__main__":
    unittest.main()
