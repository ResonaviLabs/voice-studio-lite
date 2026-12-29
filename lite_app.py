"""Voice Studio Lite • Windows portable preview."""
import json
import multiprocessing as mp
import os
import queue
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk, filedialog, messagebox

from adapters import adapters
from lite_library import list_model_paths, model_labels
from lite_ui import P, theme
from lite_workspace import Workspace, OFF, ECO, VERSION, CONTENT_LABELS
from live_controls import CONTENT_PROFILES, Controls
from lite_worker import run, save_result

BASE = Path(__file__).resolve().parent
KINDS = ("rvc", "beatrice")


def _mapping(value):
    return value if isinstance(value, dict) else {}


class Studio(Workspace):
    def __init__(self, root, base=BASE):
        self.root, self.base = root, Path(base)
        self.cache = self.base / ".cache"
        self.settings = self.cache / "settings.json"
        self.models = self.base / "models"
        self.models.mkdir(parents=True, exist_ok=True)
        try:
            state = _mapping(json.loads(self.settings.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            state = {}
        self.process = self.report = self.model = self.kind = self.installing = None
        self.exiting = self.failed = self.checking = False
        preferred = state.get("content_profile")
        self.content_preference = preferred if preferred in CONTENT_PROFILES else "original"
        self.content_choice = "original"
        self.content_state = self.content_pending = None
        self.locked = []
        self.options = {"자동  ·  단계별 비교": "auto", "CPU 전용": "cpu", ECO: "eco"}
        for gpu in adapters():
            self.options[f"GPU {gpu.index}  ·  {gpu.name}"] = str(gpu.index)
        self.dark = state.get("dark") is True
        self.profiles = {k: _mapping(_mapping(state.get("profiles")).get(k)) for k in KINDS}
        self.voices = _mapping(state.get("voices"))
        self.stars = _mapping(state.get("favorites"))
        old = state.get("model")
        selected = state.get("kind")
        if isinstance(old, str) and old:
            selected = "beatrice" if old.lower().endswith(".toml") else "rvc"
            if not self.profiles[selected]:
                self.profiles[selected] = dict(recent=[old], block=state.get("block"), device=state.get("device"))
                if selected == "beatrice":
                    self.voices[old] = state.get("voice")
        self.libraries = {}
        for kind in KINDS:
            recent = self.profiles[kind].get("recent", [])
            if not isinstance(recent, list):
                self.profiles[kind]["recent"] = recent = []
            self.libraries[kind] = list_model_paths(self.models, kind, recent)
        if selected not in KINDS:
            selected = "beatrice" if self.libraries["beatrice"] else "rvc"
        root.title(f"Voice Studio Lite   ·   {VERSION} Preview")
        theme(root, self.dark)
        self.draw(state)
        self.switch(selected)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(90, self.tick)

    def theme_label(self):
        self.dark_action.configure(text="☀  라이트 모드" if self.dark else "☾  다크 모드")

    def toggle_theme(self):
        self.dark = not self.dark
        theme(self.root, self.dark)
        self.theme_label()

    def help(self):
        import subprocess
        manual = self.base / "README.ko.md"
        if not manual.is_file():
            manual = self.base / "README.md"
        subprocess.Popen(["notepad.exe", str(manual)])

    def _refresh_devices(self, state):
        from audio_io import devices
        try:
            inputs, outputs = devices()
        except Exception:
            inputs, outputs = {}, {}
        self.mic.configure(values=list(inputs))
        self.out.configure(values=list(outputs))
        self.monitor.configure(values=[OFF, *outputs])
        saved = {k: v for k, v in state.items() if isinstance(v, str)}
        default = next(iter(inputs), "") if not saved.get("input") else ""
        cable = next((s for s in outputs if "cable input" in s.lower()), "") if not saved.get("output") else ""
        self.mic.set(saved["input"] if saved.get("input") in inputs else default or "마이크를 선택하세요")
        self.out.set(saved["output"] if saved.get("output") in outputs else cable or "출력 장치를 선택하세요")
        self.monitor.set(saved["monitor"] if saved.get("monitor") in outputs else OFF)
        self.refresh_controls()
        for combo in (self.mic, self.out):
            combo.bind("<<ComboboxSelected>>", self.audio_changed)

    def audio_changed(self, event):
        event.widget.selection_clear()
        if self.model and not self.install_page.winfo_manager():
            ready = self.mic.current() >= 0 and self.out.current() >= 0
            self.status.configure(text="●  변환 준비 완료" if ready else "입력과 출력을 모두 선택하세요.",
                                  fg=P.green if ready else P.text)
            self.detail.configure(text="하울링을 피하려면 이어폰이나 가상 케이블을 선택하세요.", fg=P.muted)

    def refresh_all(self):
        state = self.settings_now()
        self._refresh_devices(state)
        for key in KINDS:
            self.libraries[key] = list_model_paths(self.models, key, self.profiles[key].get("recent", []))
        self.switch(self.kind, save=False)
        self.status.configure(text="모델과 오디오 장치 목록을 새로 읽었어요.", fg=P.text)

    def live_values(self):
        return Controls(**{k: v.get() for k, v in self.values.items()},
                        content_index=CONTENT_PROFILES.index(self.content_choice))

    def choose_content(self, profile):
        if self.kind != "rvc" or self.content_pending or profile not in CONTENT_PROFILES:
            return
        if self.process is None:
            self.content_preference = profile
            self.render_content()
            return
        state = self.content_state or {}
        if (self.checking or not state.get("available") or profile not in state.get("enabled_profiles", ())
                or profile == self.content_choice):
            return
        self.content_preference = self.content_choice = self.content_pending = profile
        self.params[:] = self.live_values()
        self.render_content()

    def render_content(self):
        state = self.content_state or {}
        active = state.get("active", "original")
        target = self.content_pending or state.get("requested", active)
        live = self.kind == "rvc" and self.process is not None and not self.checking
        idle = self.kind == "rvc" and self.process is None
        enabled = state.get("enabled_profiles", ()) if live and state.get("available") else ()
        for name, btn in self.content_buttons.items():
            selected = name == (self.content_preference if idle else active)
            btn.configure(variant="active" if selected else "outline",
                          state="normal" if idle or (name in enabled and not self.content_pending) else "disabled")
        title = ("다음 변환   ·   " + CONTENT_LABELS[self.content_preference] if idle else
                 "현재 방식   ·   " + CONTENT_LABELS.get(active, "기존"))
        error = state.get("error")
        if not live:
            note = ("성능 검사에는 기존 방식을 사용해요." if self.process and self.checking else
                    "GPU로 발음을 추출한다면 시작 전에 GPU 실험 준비를 켜야 전환할 수 있어요.")
        elif not state:
            note = "변환 엔진을 준비하고 있어요."
        elif error:
            note = error
        elif not enabled:
            note = "현재 문맥 길이와 오디오 블록에서는 기존 방식만 쓸 수 있어요."
        elif self.content_pending or target != active:
            note = CONTENT_LABELS.get(target, "기존") + " 방식으로 전환 중…"
        elif len(enabled) < len(CONTENT_PROFILES):
            note = "현재 문맥과 오디오 블록에 맞는 방식만 선택할 수 있어요."
        else:
            note = "아래 처리 시간과 출력 부족 횟수를 보며 소리를 비교해 보세요."
        self.content_now.configure(text=title)
        self.content_note.configure(text=note, fg=P.red if error else P.muted)

    def live_change(self, key):
        if not hasattr(self, "monitor"):
            return
        if key in ("low_hz", "high_hz") and self.values["low_hz"].get() > self.values["high_hz"].get():
            other = "high_hz" if key == "low_hz" else "low_hz"
            self.values[other].set(self.values[key].get())
        if self.process is not None and not self.checking:
            self.params[:] = self.live_values()
        self.update_summary()

    def update_summary(self):
        gate = self.values["gate_db"].get()
        strength = self.values["strength"].get()
        values = (f"{strength:g}%" if self.denoise.get() else "꺼짐",
                  "꺼짐" if gate <= -90 else f"{gate:g} dB", "켜짐" if self.monitor.current() > 0 else "꺼짐")
        for item, val in zip(self.summary, values):
            item.configure(text=val, fg=P.green if val != "꺼짐" else P.muted)

    def refresh_controls(self):
        checking = self.process is not None and self.checking
        for key, widget in self.live_widgets.items():
            inactive = (checking or (key == "strength" and not self.denoise.get())
                        or (key == "monitor_db" and self.monitor.current() <= 0))
            widget.configure(state="disabled" if inactive else "normal")
        for btn in self.resets:
            btn.configure(state="disabled" if checking else "normal")
        self.update_summary()

    def lock(self, busy):
        for widget in self.locked:
            normal = "readonly" if isinstance(widget, ttk.Combobox) else "normal"
            widget.configure(state="disabled" if busy else normal)
        self.refresh_controls()
        if not busy:
            self.content_choice = "original"
        self.content_state = self.content_pending = None
        self.render_content()
        if not busy:
            self.ready_actions()

    def ready_actions(self):
        bea = self.kind == "beatrice"
        self.engine.configure(state="disabled" if bea and not self.model else "readonly")
        self.model_name.configure(state="readonly" if self.libraries[self.kind] else "disabled")
        self.go.configure(text="▶   변환 시작" if self.model else ("Beatrice 설치" if bea else "＋ 모델 열기"),
                          state="normal", variant="primary")
        self.test.configure(state="normal" if self.model else "disabled")

    def save_profile(self):
        if self.kind is None:
            return
        models = [p for p in self.libraries[self.kind] if p != self.model]
        if self.model:
            models.insert(0, self.model)
        self.profiles[self.kind] = dict(block=int(self.block.get().split()[0]),
                                        device=self.engine.get(), recent=[str(p) for p in models[:12]])
        if self.kind == "beatrice" and self.model:
            self.voices[str(self.model)] = self.engine.current()

    def switch(self, kind, save=True):
        if self.process or self.installing:
            return
        if save:
            self.save_profile()
        self.kind = kind
        paths = self.libraries[kind]
        profile = self.profiles[kind]
        previous = profile.get("recent")
        chosen = paths[0] if paths else None
        if isinstance(previous, list) and previous:
            chosen = next((p for p in paths if str(p) == previous[0]), chosen)
        self.activate(chosen)

    def choose(self, _):
        idx = self.model_name.current()
        if idx >= 0:
            self.save_profile()
            self.activate(self.libraries[self.kind][idx])

    def configure_model(self, path):
        if self.process or self.installing:
            return
        path = Path(path).resolve()
        if path.suffix.lower() == ".zip":
            self.switch("beatrice")
            self.show_setup()
            self.begin_install(path)
            return
        kind = "beatrice" if path.suffix.lower() == ".toml" else "rvc"
        if path.name.lower().endswith(".dec.onnx"):
            path = path.with_name(path.name[:-9]+".enc.onnx")
        paths = list_model_paths(self.models, kind, [path, *self.libraries[kind]])
        if path not in paths:
            msg = ("모델 설정(.toml)과 모든 .bin 파일이 같은 폴더에 있는지 확인하세요." if kind == "beatrice"
                   else "RVC v2 .pth 또는 이름이 일치하는 .enc.onnx와 .dec.onnx 두 파일이 필요해요.")
            messagebox.showerror("모델을 열 수 없어요", msg, parent=self.root)
            return
        self.save_profile()
        self.libraries[kind] = paths
        self.kind = kind
        self.activate(path)

    def activate(self, path):
        bea = self.kind == "beatrice"
        profile = self.profiles[self.kind]
        for kind, btn in self.kinds.items():
            btn.configure(variant="selected" if kind == self.kind else "plain")
        paths = self.libraries[self.kind]
        self.model_name.configure(values=model_labels(paths))
        if path:
            self.model_name.current(paths.index(path))
        else:
            self.model_name.set("Beatrice 2를 설치하세요" if bea else "RVC 모델을 열어 주세요")
        self.model = path
        self.hide_setup()
        self.tabs.pages[2].place_forget()
        self.tabs.pages[2] = self.speaker_tab if bea else self.rvc_tab
        self.tabs.items[2].configure(text="화자 선택" if bea else "음역 · 억양")
        for index in (4, 5):
            tab = self.tabs.items[index]
            tab.master.columnconfigure(index, weight=0 if bea else 1, uniform="" if bea else "tabs")
            if bea:
                tab.grid_remove()
            else:
                tab.grid()
        self.tabs.select(2 if bea and self.tabs.index in (4, 5) else self.tabs.index)
        self.render_content()
        if bea:
            from beatrice_engine import list_voices
            speakers = list_voices(path) if path else []
            self.engine_title.configure(text="화자  ·  CPU")
            self.engine.configure(values=[f"{i+1:02d}   ·   {v}" for i, v in enumerate(speakers)])
            if speakers:
                i = self.voices.get(str(path), 0)
                self.engine.current(i if type(i) is int and i in range(len(speakers)) else 0)
            else:
                self.engine.set("설치 후 선택")
            self.fav_only.set(False)
            self.filter.set("")
            self.pitch_link.pack_forget()
            self.setup_link.pack(side="right")
            blocks, default = [10, 20, 30, 40, 60, 80], 20
        else:
            self.setup_link.pack_forget()
            self.pitch_link.pack(side="right")
            self.engine_title.configure(text="연산 장치")
            self.engine.configure(values=list(self.options))
            device = profile.get("device")
            self.engine.set(device if isinstance(device, str) and device in self.options else next(iter(self.options)))
            blocks, default = [60, 80, 100, 120, 160, 200, 240, 300, 360, 400], 240
        self.block.configure(values=[f"{n} ms" for n in blocks])
        block = profile.get("block")
        self.block.set(f"{block if type(block) is int and block in blocks else default} ms")
        self.show_mode()
        self.ready_actions()
        if path:
            ready = self.out.current() >= 0 and self.mic.current() >= 0
            self.status.configure(text="●  변환 준비 완료" if ready else "모델을 불러왔어요. 오디오 장치를 선택하세요.",
                                  fg=P.green if ready else P.text)
            self.detail.configure(text="성능 검사로 현재 설정에서 처리 속도를 확인할 수 있어요.", fg=P.muted)
        elif bea:
            self.show_setup()
        else:
            self.status.configure(text="목소리 모델을 선택하세요.", fg=P.text)
            self.detail.configure(text="RVC 파일이 없다면 Beatrice 2에서 기본 모델을 설치할 수 있어요.", fg=P.muted)

    def show_mode(self, event=None):
        if self.kind == "beatrice":
            self.list_speakers()
            n = len(self.engine["values"])
            hint = f"화자 {n}명   ·   AVX2" if n else "공식 ZIP 또는 .toml 지원"
        else:
            hint = "CPU 절약  ·  음색 변화 가능" if self.engine.get() == ECO else ".pth 또는 분할 ONNX 지원"
            self.pitch_link.configure(text=f"피치  {self.pitch_method.get()}  ›")
        self.hint.configure(text=hint)
        engine = "Beatrice 2" if self.kind == "beatrice" else "RVC v2"
        self.device_tag.configure(text=f"{engine}    /    48 kHz    /    {self.block.get()}")
        if event and self.model:
            self.status.configure(text="설정을 변경했어요.", fg=P.text)
            self.detail.configure(text="성능 검사로 새 설정의 처리 속도를 확인하세요.", fg=P.muted)

    def list_speakers(self):
        if self.kind != "beatrice":
            return
        current = self.engine.current()
        favorites = self.stars.get(str(self.model), [])
        if not isinstance(favorites, list):
            favorites = []
        phrase = self.filter.get().strip().casefold()
        self.visible = []
        # Tk refuses list changes in disabled state. Filtering is still allowed.
        locked = self.speakers["state"] == "disabled"
        if locked:
            self.speakers.configure(state="normal")
        self.speakers.delete(0, "end")
        for i, name in enumerate(self.engine["values"] or ()):
            if phrase not in name.casefold() or (self.fav_only.get() and i not in favorites):
                continue
            self.visible.append(i)
            self.speakers.insert("end", ("   ★    " if i in favorites else "   ·    ")+name)
        if current in self.visible:
            index = self.visible.index(current)
            self.speakers.selection_set(index)
            self.speakers.activate(index)
            self.speakers.see(index)
        if locked:
            self.speakers.configure(state="disabled")
        self.favorite.configure(text="★  즐겨찾기 해제" if current in favorites else "☆  즐겨찾기")
        self.speaker_info.configure(text=f"{len(self.visible)}명   ·   선택한 화자   {self.engine.get()}" if self.visible else "조건에 맞는 화자가 없어요.")

    def choose_speaker(self, _):
        sel = self.speakers.curselection()
        if not self.process and not self.installing and sel and self.kind=="beatrice":
            i = self.visible[sel[0]]
            if self.engine.current() != i:
                self.engine.current(i)
                self.show_mode(True)

    def star(self):
        if self.model and self.kind == "beatrice":
            key, i = str(self.model), self.engine.current()
            arr = self.stars.get(key)
            if not isinstance(arr, list):
                arr = []
            self.stars[key] = [v for v in arr if v != i] if i in arr else arr+[i]
            self.list_speakers()

    def browse(self):
        filters = [("RVC v2", "*.pth *.enc.onnx *.dec.onnx"), ("Beatrice 2", "*.toml *.zip")]
        if self.kind == "beatrice":
            filters.reverse()
        name = filedialog.askopenfilename(parent=self.root, initialdir=self.model.parent if self.model else self.models,
                title="목소리 모델 열기", filetypes=[("목소리 모델", "*.pth *.enc.onnx *.dec.onnx *.toml *.zip"), *filters])
        if name:
            self.configure_model(Path(name))

    def browse_zip(self):
        path = filedialog.askopenfilename(parent=self.root, initialdir=Path.home()/"Downloads",
                    title="Beatrice 2.0.0-rc.3 Windows 원본 ZIP 열기", filetypes=[("Beatrice 공식 ZIP", "*.zip")])
        if path:
            self.begin_install(Path(path))

    @staticmethod
    def official():
        from beatrice_setup import HOME_URL
        webbrowser.open(HOME_URL)

    def show_setup(self):
        from beatrice_setup import default_model
        self.install_page.place(relwidth=1, relheight=1)
        self.install_page.lift()
        self.tabs.pack_forget()
        installed = bool(default_model(self.models))
        self.download.configure(text="JVS 모델 선택" if installed else "공식 팩 설치")
        self.install_info.configure(fg=P.muted, text=("공식 팩이 설치돼 있어요. JVS 모델을 선택하면 화자를 바꿀 수 있어요."
            if installed else "이미 받았다면 압축을 풀지 말고 Windows 2.0.0-rc.3 ZIP을 선택하세요."))
        self.status.configure(text="Beatrice 2   ·   공식 팩 설치 관리", fg=P.text)
        self.detail.configure(text="다운로드와 설치는 직접 선택할 때만 진행해요.", fg=P.muted)
        self.test.configure(state="disabled")
        self.go.configure(text="돌아가기", state="normal")

    def hide_setup(self):
        self.install_page.place_forget()
        self.tabs.pack(fill="both", expand=True)

    def return_to_app(self):
        if self.kind == "beatrice" and not self.model:
            self.switch("rvc")
        else:
            self.switch(self.kind)

    def begin_install(self, archive=None):
        from beatrice_setup import default_model, install
        if self.installing or self.process:
            return
        ready = default_model(self.models)
        if ready and archive is None:
            self.configure_model(ready)
            return
        self.cancel_setup = threading.Event()
        self.install_events = queue.Queue()
        self.lock(True)
        self.install_info.configure(text="공식 ZIP을 확인하고 있어요.", fg=P.muted)
        self.go.configure(text="설치 취소", variant="stop")

        def worker():
            try:
                dest = install(self.models, archive, lambda t: self.install_events.put(("info", t)),
                               self.cancel_setup.is_set)
            except Exception as exc:
                self.install_events.put(("error", str(exc)))
            else:
                self.install_events.put(("ok", dest))
        self.installing = threading.Thread(target=worker, daemon=True)
        self.installing.start()

    def install_tick(self):
        while not self.install_events.empty():
            event, data = self.install_events.get_nowait()
            if event == "info":
                self.install_info.configure(text=data)
                continue
            self.installing = None
            if self.exiting:
                self.root.destroy()
                return True
            self.lock(False)
            if event == "ok":
                self.configure_model(data)
                self.remember()
            else:
                self.show_setup()
                self.install_info.configure(text=data, fg=P.red)
                self.detail.configure(text="공식 사이트에서 Windows ZIP을 받은 뒤 ‘ZIP 가져오기’를 선택하세요.", fg=P.muted)
            break
        return False

    def show_results(self):
        folder = self.base / "reports"
        folder.mkdir(exist_ok=True)
        os.startfile(folder)

    def settings_now(self):
        self.save_profile()
        return dict(kind=self.kind, profiles=self.profiles, dark=self.dark, voices=self.voices, favorites=self.stars,
                    pitch_method=self.pitch_method.get().lower(),
                    content_profile=self.content_preference,
                    model=str(self.model or ""), block=int(self.block.get().split()[0]),
                    voice=self.engine.current() if self.model and self.model.suffix.lower()==".toml" else 0,
                    device=self.engine.get(), input=self.mic.get() if self.mic.current() >= 0 else "",
                    output=self.out.get() if self.out.current() >= 0 else "",
                    monitor=self.monitor.get() if self.monitor.current() > 0 else "",
                    denoise=self.denoise.get(), live={k: v.get() for k, v in self.values.items()})

    def remember(self):
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
            self.settings.write_text(json.dumps(self.settings_now(), ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def toggle(self):
        if self.installing:
            self.cancel_setup.set()
            self.go.configure(text="취소 중…", state="disabled")
        elif self.install_page.winfo_manager():
            self.return_to_app()
        elif self.process is None:
            self.start(False)
        else:
            self.stop.set()
            self.content_state = self.content_pending = None
            self.render_content()
            self.go.configure(text="정리 중…", state="disabled")
            self.status.configure(text="현재 작업을 마치고 종료하고 있어요.")

    def start(self, check):
        if not self.model:
            if self.kind == "beatrice":
                self.show_setup()
            else:
                self.browse()
            return
        if not check and (self.out.current() < 0 or self.mic.current() < 0):
            self.status.configure(text="마이크 입력과 변환 출력을 모두 선택해 주세요.", fg=P.red)
            return
        if not check and self.monitor.current() > 0 and self.out.get() == self.monitor.get():
            self.status.configure(text="모니터링에는 변환 출력과 다른 장치를 선택해 주세요.", fg=P.red)
            self.tabs.select(3)
            return
        self.hide_setup()
        self.remember()
        self.stop, self.events = mp.Event(), mp.Queue()
        self.content_choice = self.content_preference if self.kind == "rvc" and not check else "original"
        self.params = mp.Array("d", self.live_values())
        self.failed, self.checking, self.report = False, check, None
        req = dict(self.settings_now(), cache=str(self.cache), mode=self.options.get(self.engine.get(), "cpu"), check=check)
        req["content_gpu"] = self.kind == "rvc" and not check and self.content_gpu.get()
        self.process = mp.Process(target=run, args=(req, self.stop, self.params, self.events))
        self.process.start()
        self.lock(True)
        self.go.configure(text="검사 중단" if check else "변환 정지", variant="stop")
        self.status.configure(text="모델을 준비하고 있어요…", fg=P.text)
        self.detail.configure(text="Beatrice 2 플러그인과 선택한 화자를 준비하고 있어요." if self.kind == "beatrice"
                              else "첫 준비는 다운로드와 장치 검사로 몇 분 걸릴 수 있어요.", fg=P.muted)

    def handle(self, event, data):
        if event == "contentvec":
            if self.content_pending and self.content_pending != data.get("selection"):
                return
            self.content_pending = None
            self.content_state = data
            requested = data.get("requested", data.get("active"))
            if requested in CONTENT_PROFILES and requested != self.content_choice:
                self.content_choice = requested
                self.params[:] = self.live_values()
            self.render_content()
            return
        if event == "info":
            self.status.configure(text=data[:65])
        if event == "route":
            self.status.configure(text="실시간 변환 중", fg=P.green)
            self.detail.configure(text=data, fg=P.muted)
        if event == "warning":
            self.detail.configure(text=data[:65], fg=P.red)
        if event == "stats":
            ms, under, drops, peak, buffer_ms, monitor_under, late, idle = data
            self.meter.set(peak)
            timing = "무음 대기" if idle else f"처리 {ms:.1f} ms"
            monitor = f"  ·  모니터 부족 {monitor_under}" if monitor_under else ""
            self.status.configure(text=f"{timing}  ·  버퍼 {buffer_ms:.0f} ms  ·  기한 초과 {late}  ·  출력 부족 {under}  ·  누락 {drops}"+monitor,
                                  fg=P.red if ms > int(self.block.get().split()[0]) else P.green)
        if event == "error":
            self.failed = True
            self.status.configure(text="작업을 마치지 못했어요.", fg=P.red)
            self.detail.configure(text="모델과 장치 설정을 확인해 주세요.")
            if not self.exiting:
                messagebox.showerror("Voice Studio Lite", data)
        if event == "result":
            self.report = data
            safe = data["p95_ms"] < data["block_ms"]*.85 and not data["over_budget"]
            self.status.configure(text=f"중앙값 {data['median_ms']} ms    ·    P95 {data['p95_ms']} ms    ·    기한 초과 {data['over_budget']} / {data['blocks']}",
                                  fg=P.green if safe else P.red)
            suffix = "처리 여유가 있어요."
            if not safe:
                if data.get("profile") == "eco":
                    if data["block_ms"] < 360:
                        suffix = "360 ms로 늘려 다시 검사하세요."
                    elif data.get("effects", {}).get("noise_delay_ms"):
                        suffix = "AI 잡음 제거를 끄고 다시 검사하세요."
                    else:
                        suffix = "다른 장치나 Beatrice 2를 시험해 보세요."
                elif data.get("engine") == "RVC":
                    suffix = "CPU 절약 모드를 시험해 보세요."
                else:
                    suffix = "오디오 블록을 늘려 보세요."
            device = list(dict.fromkeys(v.split(" · ")[0] for v in data["devices"].values()))
            if data.get("profile") == "eco":
                device = ["CPU 절약"]
            try:
                save_result(self.base / "reports", data)
                fx = data.get("effects", {})
                ai = f"  ·  잡음 제거 +{fx['noise_delay_ms']:.1f} ms" if fx.get("noise_delay_ms") else ""
                self.detail.configure(text=" + ".join(device)+ai+"  ·  "+suffix+"  결과 저장됨", fg=P.muted)
            except OSError:
                self.detail.configure(text="결과 저장 실패  ·  "+suffix)

    def tick(self):
        if self.installing and self.install_tick():
            return
        if self.process:
            done = not self.process.is_alive()
            try:
                while True:
                    event = self.events.get_nowait()
                    if not self.stop.is_set():
                        self.handle(*event)
            except queue.Empty:
                pass
            if done:
                self.process.join()
                code = self.process.exitcode
                self.events.close()
                self.process.close()
                self.process = None
                if self.exiting:
                    self.root.destroy()
                    return
                if not self.failed and code:
                    msg = ("Beatrice 엔진이 종료됐어요. AVX2와 플러그인 버전을 확인하세요." if self.kind == "beatrice"
                           else "엔진이 종료됐어요. CPU 전용으로 다시 검사해 주세요.")
                    self.status.configure(text=msg, fg=P.red)
                    self.detail.configure(text=f"종료 코드 {code}")
                elif not self.failed and not self.report:
                    self.status.configure(text="정지됨", fg=P.text)
                    self.detail.configure(text="마이크와 출력 장치를 닫았어요.", fg=P.muted)
                self.lock(False)
                self.meter.set(0)
        self.root.after(90, self.tick)

    def close(self):
        self.remember()
        if self.process or self.installing:
            self.exiting = True
            self.toggle()
        else:
            self.root.destroy()


if __name__ == "__main__":
    mp.freeze_support()
    Studio(tk.Tk()).root.mainloop()
