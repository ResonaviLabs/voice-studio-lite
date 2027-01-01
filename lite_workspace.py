"""Voice Studio Lite layout and audio controls. No engine runs on the Tk thread."""
import tkinter as tk
from tkinter import ttk
import webbrowser

from lite_ui import Action, Box, Level, Mark, Slider, Switch, Tabs, P, columns, font, frame, label, line, row
from live_controls import CONTENT_PROFILES, Controls

OFF = "사용 안 함"
ECO = "CPU 절약  ·  구형 PC"
VERSION = "0.4.0"
PITCH_METHODS = ("RMVPE", "AstraF0")
CONTENT_LABELS = {"original": "기존", "balanced": "균형", "fast": "속도", "quality": "음질"}


class Workspace:
    def draw(self, state):
        root = self.root
        root.configure(bg=P.bg)
        # Keep real pixel sizes on small laptop screens. Allow extra room for long device names.
        root.minsize(914, 650)
        root.geometry(f"{min(1040, max(914,root.winfo_screenwidth()-58))}x{min(686, max(650,root.winfo_screenheight()-94))}")
        panel = frame(root)
        panel.pack(fill="both", expand=True, padx=22, pady=(0, 18))
        head = row(panel, height=72)
        head.pack_propagate(False)
        Mark(head).pack(side="left", padx=(0, 10))
        for title, color in (("voice", "text"), (" / ", "knob"), ("studio", "text")):
            label(head, title, 25, color, True, "Segoe UI").pack(side="left", pady=(0, 5))
        chip = Box(head, "lav", 12, "", (4, 1))
        chip.configure(width=53, height=24)
        chip.pack(side="left", padx=10)
        label(chip.inner, "L I T E", 11, "accent", True, "Segoe UI").pack(expand=True)
        self.dark_action = Action(head, "", self.toggle_theme, "outline", width=106, height=34, size=12)
        self.dark_action.pack(side="right")
        self.theme_label()
        Action(head, "사용 안내  ↗", self.help, "plain", width=92, size=12).pack(side="right", padx=(6, 12))
        label(head, f"v{VERSION}  Preview", 12, "muted", False, "Segoe UI").pack(side="right")
        self.device_tag = label(head, "", 12, "accent", True)
        self.device_tag.pack(side="right", padx=(8, 24))
        foot = Box(panel, pad=(19, 12))
        foot.configure(height=90)
        foot.pack(side="bottom", fill="x", pady=(14,0))
        middle = frame(panel)
        middle.pack(fill="both", expand=True)
        left = frame(middle, width=340)
        left.pack(side="left", fill="y", padx=(0, 14))
        left.pack_propagate(False)
        model = Box(left, pad=(18, 12))
        model.configure(height=243)
        model.pack(fill="x", pady=(0, 13))
        card = model.inner
        heading = row(card)
        label(heading, "내 목소리 모델", 16, "text", True).pack(side="left")
        self.pick = Action(heading, "＋ 모델 열기", self.browse, "text", 90, 30, 12)
        self.pick.pack(side="right")
        self.locked.append(self.pick)
        bar = Box(card, "field", 11, "", (3, 3))
        bar.configure(height=39)
        bar.pack(fill="x", pady=(6, 10))
        self.kinds = {}
        for n, (kind, title) in enumerate((("rvc", "RVC · ONNX"), ("sdk", "RVC · SDK"), ("beatrice", "Beatrice 2"))):
            btn = Action(bar.inner, title, lambda k=kind: self.switch(k), "plain", width=1, size=13)
            btn.grid(row=0, column=n, sticky="nsew")
            bar.inner.columnconfigure(n, weight=1, uniform="same")
            bar.inner.rowconfigure(0, weight=1)
            self.kinds[kind] = btn
            self.locked.append(btn)
        self.model_name = self.combo(card)
        self.model_name.bind("<<ComboboxSelected>>", self.choose, add=True)
        sel = row(card, pady=(9, 0))
        col = frame(sel, width=99)
        col.pack(side="right", fill="y", padx=(10,0))
        col.pack_propagate(False)
        other = frame(sel)
        other.pack(side="left", fill="x", expand=True)
        self.engine_title, self.engine = self.select(other, "연산 장치")
        self.engine.bind("<<ComboboxSelected>>", self.show_mode, add=True)
        self.block_title, self.block = self.select(col, "오디오 블록")
        self.block.bind("<<ComboboxSelected>>", self.show_mode, add=True)
        tools = row(card, pady=(6,0))
        self.setup_link = Action(tools, "설치 관리", self.show_setup, "text", 68, 26, 12)
        self.locked.append(self.setup_link)
        self.sdk_link = Action(tools, "SDK 연결", self.connect_sdk, "text", 70, 26, 12)
        self.locked.append(self.sdk_link)
        self.pitch_link = Action(tools, "", lambda: self.tabs.select(2), "text", 108, 26, 12)
        self.hint = label(tools, "", 12, anchor="w", width=1)
        self.hint.pack(side="left", fill="x", expand=True)
        audio = Box(left, pad=(18, 12))
        audio.pack(fill="both", expand=True)
        card = audio.inner
        heading = row(card)
        label(heading, "오디오 연결", 16, "text", True).pack(side="left")
        refresh = Action(heading, "↻  새로고침", self.refresh_all, "text", 88, 28, 12)
        refresh.pack(side="right")
        self.locked.append(refresh)
        _, self.mic = self.select(row(card, (5, 0)), "마이크 입력", "IN")
        _, self.out = self.select(row(card, (8, 0)), "변환 출력", "OUT")
        self.meter = Level(card)
        self.meter.pack(fill="x", pady=(6,0))
        self.audio_note = label(card, "하울링 방지를 위해 이어폰을 사용하세요.", 12)
        self.audio_note.pack(anchor="w", pady=(8,0))
        def fit_note(event):
            if event.height < 196:
                self.audio_note.pack_forget()
            elif not self.audio_note.winfo_manager():
                self.audio_note.pack(anchor="w", pady=(8,0))
        card.bind("<Configure>", fit_note)

        self.work = Box(middle, pad=(20, 17))
        self.work.pack(fill="both", expand=True)
        self.tabs = Tabs(self.work.inner, ("목소리", "잡음 제거", "음역 · 억양", "모니터링", "발음 추출", "발화 실험"))
        self.tabs.pack(fill="both", expand=True)
        self.setup_content()
        self.setup_controls(state)
        self.setup_speakers()
        self.setup_page()
        c = foot.inner
        self.go = Action(c, "▶   변환 시작", self.toggle, "primary", 156, 46, 15)
        self.go.pack(side="right", padx=(10,0))
        self.test = Action(c, "성능 검사", lambda: self.start(True), "soft", 102, 46, 14)
        self.test.pack(side="right")
        self.results = Action(c, "결과 폴더  ↗", self.show_results, "plain", 92, 36, 12)
        self.results.pack(side="right", padx=(0,8))
        self.locked.append(self.test)
        info = frame(c)
        info.pack(side="left", fill="x", expand=True, padx=(0,4))
        self.status = label(info, "", 14, "text", True, width=1, anchor="w")
        self.status.pack(fill="x")
        self.detail = label(info, "", 12, width=1, anchor="w")
        self.detail.pack(fill="x", pady=(5,0))
        self._refresh_devices(state)
        self.refresh_controls()

    def combo(self, parent, *, lock=True):
        field = Box(parent, "field", 9, "border", (6, 3))
        field.configure(height=35)
        field.pack(fill="x")
        box = ttk.Combobox(field.inner, state="readonly", width=1, font=font(13), height=13, cursor="hand2")
        box.pack(fill="both", expand=True)
        box.bind("<<ComboboxSelected>>", lambda e: e.widget.selection_clear())
        box.bind("<MouseWheel>", lambda _: "break")
        box.bind("<FocusIn>", lambda _: self.field_focus(field, True))
        box.bind("<FocusOut>", lambda _: self.field_focus(field, False))
        if lock:
            self.locked.append(box)
        return box

    @staticmethod
    def field_focus(field, active):
        field.border = "knob" if active else "border"
        field.redraw()

    def select(self, parent, title, hint=""):
        top = row(parent, (0, 4))
        cap = label(top, title, 12, "muted", True)
        cap.pack(side="left")
        if hint:
            label(top, hint, 11, "soft", True, "Segoe UI").pack(side="right")
        return cap, self.combo(parent)

    def heading(self, page, title, subtitle, keys=()):
        bar = row(page, (19, 0))
        label(bar, title, 19, "text", True).pack(side="left")
        if keys:
            reset = Action(bar, "↺  초기화", lambda: self.reset(keys), "text", 78, 30, 12)
            reset.pack(side="right")
            self.resets.append(reset)
        label(page, subtitle, 13).pack(anchor="w", pady=(5, 0))

    def reset(self, keys):
        for key in keys:
            if key == "formant" and self.sdk_selected and self.process is not None:
                continue
            self.values[key].set(getattr(Controls(), key))

    def setup_content(self):
        page = self.tabs.pages[4]
        self.heading(page, "발음 추출  ·  ContentVec 실험",
                     "선택한 방식을 기억해요. 지원하지 않는 환경에서는 기존 방식을 써요.")
        self.content_gpu = tk.BooleanVar(value=False)
        self.content_gpu_button = ttk.Checkbutton(page, text="GPU 실험 준비 (추가 메모리 사용)",
                                                 variable=self.content_gpu, style="Content.TCheckbutton")
        self.content_gpu_button.pack(anchor="w", pady=(10, 0))
        self.locked.append(self.content_gpu_button)
        notes = {
            "original": "매번 전체 구간의 발음 특징을 다시 계산해요.",
            "balanced": "이전 계산을 활용하고 4블록마다 전체 구간을 갱신해요.",
            "fast": "최근 구간만 다시 계산하고 이전 결과를 계속 활용해요.",
            "quality": "2블록마다 전체 구간을 다시 계산해요.",
        }
        self.content_buttons = {}
        for index, key in enumerate(CONTENT_PROFILES):
            bar = row(page, (12 if not index else 6, 0))
            btn = Action(bar, CONTENT_LABELS[key], lambda k=key: self.choose_content(k),
                         "outline", width=98, height=36)
            btn.pack(side="left", padx=(0, 15))
            label(bar, notes[key], 13, "text").pack(side="left")
            self.content_buttons[key] = btn
        box = Box(page, "field", 12, "", (14, 9))
        box.configure(height=76)
        box.pack(fill="x", pady=(12, 0))
        self.content_now = label(box.inner, "", 13, "accent", True)
        self.content_now.pack(anchor="w")
        self.content_note = label(box.inner, "", 12, wraplength=430, justify="left")
        self.content_note.pack(anchor="w", pady=(3, 0))

    def setup_controls(self, state):
        main, noise, pitch, monitor = self.tabs.pages[:4]
        self.rvc_tab = pitch
        old = {"pitch": "음높이", "formant": "포먼트", "output_db": "출력 음량"}
        stored = state.get("live")
        stored = stored if isinstance(stored, dict) else {}
        self.values, self.live_widgets, self.resets = {}, {}, []
        defaults = Controls()

        def register(key, lo, hi):
            default = getattr(defaults, key)
            saved = stored.get(key, state.get(old.get(key), default))
            if not isinstance(saved, (float, int)) or not lo <= saved <= hi:
                saved = default
            var = self.values[key] = tk.DoubleVar(value=saved)
            return var

        def slider(parent, key, title, lo, hi, step, unit, ends=None, green=False):
            var = register(key, lo, hi)
            cap = row(parent)
            label(cap, title, 13, "text", True).pack(side="left")
            value = label(cap, "", 13, "green" if green else "accent", True)
            value.pack(side="right")
            scale = Slider(parent, var, lo, hi, step, getattr(defaults, key), green)
            scale.pack(fill="x", pady=(6,0))
            self.live_widgets[key] = scale
            if ends:
                bottom = row(parent)
                for side, txt in zip(("left", "right"), ends):
                    label(bottom, txt, 11, "muted").pack(side=side)

            def change(*_):
                x = var.get()
                if ((key == "gate_db" and x == -90) or (unit == "×" and x == 1)
                        or (unit == "%" and x == 0)):
                    text = "꺼짐"
                elif unit in ("×", "Hz", "%"):
                    text = f"{x:g}{unit}"
                else:
                    text = f"{'+' if x>0 else ''}{x:g} {unit}"
                value.configure(text=text)
                self.live_change(key)
            var.trace_add("write", change)
            change()

        self.heading(main, "목소리 조절", "슬라이더를 두 번 클릭하면 해당 값만 기본으로 돌아가요.",
                     ("pitch", "formant", "input_db", "output_db"))
        top = columns(main, gap=32, pady=(16, 0))
        slider(top[0], "pitch", "음높이", -24, 24, 1, "st", ("낮게", "높게"))
        slider(top[1], "formant", "포먼트", -2, 2, .5, "st", ("묵직하게", "가볍게"))
        line(main, (14, 12))
        vol = columns(main, gap=32)
        slider(vol[0], "input_db", "입력 음량", -30, 18, 1, "dB", ("−30 dB", "+18 dB"), True)
        slider(vol[1], "output_db", "출력 음량", -30, 12, 1, "dB", ("−30 dB", "+12 dB"), True)
        presets = row(main, (7, 4))
        label(presets, "모델별 출력 음량", 12, "text", True).pack(side="left", padx=(0, 10))
        self.volume_delete = Action(presets, "삭제", self.delete_volume, "plain", 48, 32, 12)
        self.volume_save = Action(presets, "저장", self.save_volume, "soft", 56, 32, 12)
        self.volume_load = Action(presets, "불러오기", self.load_volume, "outline", 72, 32, 12)
        for button in (self.volume_delete, self.volume_save, self.volume_load):
            button.pack(side="right", padx=(6, 0))
        names = frame(presets)
        names.pack(side="left", fill="x", expand=True)
        self.volume_name = self.combo(names, lock=False)
        self.volume_name.set("모델 선택 필요")
        strip = Box(main, "field", 12, "", (10,7))
        strip.configure(height=61)
        strip.pack(side="bottom", fill="x", pady=(6, 0))
        self.summary = []
        for i, (cap, tab) in enumerate((("AI 잡음 제거", 1), ("마이크 게이트", 1), ("모니터링", 3))):
            item = frame(strip.inner)
            item.grid(row=0, column=i, sticky="ew")
            strip.inner.columnconfigure(i, weight=1, uniform="summary")
            strip.inner.rowconfigure(0, weight=1)
            first = label(item, cap, 12, cursor="hand2")
            first.pack(fill="x")
            value = label(item, "", 13, "text", True, cursor="hand2")
            value.pack(fill="x", pady=(2,0))
            self.summary.append(value)
            for w in (first, value):
                w.bind("<Button-1>", lambda _, n=tab: self.tabs.select(n))

        self.heading(noise, "잡음 제거", "작은 소리를 줄이거나, 배경 소음에서 목소리를 분리해요.",
                     ("strength","gate_db"))
        bar = row(noise, (23,0))
        self.denoise = tk.BooleanVar(value=state.get("denoise") is True)
        self.noise_button = Switch(bar, "AI 잡음 제거", self.denoise, self.refresh_controls)
        self.noise_button.pack(side="left")
        self.locked.append(self.noise_button)
        label(bar, "FastEnhancer Tiny   ·   CPU   ·   +21.3 ms", 12, "accent").pack(side="right")
        slider(row(noise,(12,0)), "strength", "제거 강도", 5, 100, 5, "%", ("자연스럽게", "강하게"))
        line(noise,(20,16))
        slider(noise, "gate_db", "마이크 게이트", -90, -15, 1, "dB", ("꺼짐", "−15 dB"), True)
        label(noise, "게이트는 기준보다 작은 소리를 줄여요. 말끝이 잘리면 기준을 낮춰 보세요.", 12).pack(anchor="w",pady=(16,0))

        self.heading(pitch, "음역과 억양", "원래 억양을 살리면서 너무 낮거나 높은 부분을 완만하게 조절해요.",
                     ("expand","low_hz","high_hz","low_ratio","high_ratio","keep"))
        method_row = row(pitch, (12, 0))
        label(method_row, "피치 추출기", 13, "text", True).pack(side="left")
        field = frame(method_row, width=132, height=35)
        field.pack(side="left", padx=14)
        field.pack_propagate(False)
        self.pitch_method = self.combo(field)
        self.pitch_method.configure(values=PITCH_METHODS)
        selected = next((m for m in PITCH_METHODS if state.get("pitch_method") == m.lower()), "RMVPE")
        self.pitch_method.set(selected)
        self.pitch_method.bind("<<ComboboxSelected>>", self.show_mode, add=True)
        label(method_row, "변환을 멈춘 뒤 변경할 수 있어요.", 12).pack(side="left")
        a, b = columns(pitch, gap=32, pady=(13, 0))
        slider(a, "expand", "억양 넓히기", 1, 1.5, .05, "×", ("꺼짐", "1.5×"))
        keep = register("keep", 0, 1)
        self.live_widgets["keep"] = Switch(b, "숨·자음 유지", keep, lambda: self.live_change("keep"))
        self.live_widgets["keep"].pack(anchor="w", pady=(12, 0))
        line(pitch, (12, 12))
        a, b = columns(pitch, gap=32)
        slider(a, "low_hz", "저음 기준", 80, 200, 5, "Hz")
        slider(b, "high_hz", "고음 기준", 180, 450, 5, "Hz")
        a, b = columns(pitch, gap=32, pady=(14, 0))
        slider(a, "low_ratio", "저음 보호", 1, 4, .1, "×", ("꺼짐","4×"), True)
        slider(b, "high_ratio", "고음 보호", 1, 4, .1, "×", ("꺼짐","4×"), True)

        speech = self.tabs.pages[5]
        self.heading(speech, "발화 실험", "변환 중에 하나씩 올려 들어보세요. 0%로 내리면 꺼져요.",
                     ("uv", "ending", "micro"))
        for key, title, note in (
            ("uv", "적응형 무성음 보존", "짧은 숨이나 자음에 음높이가 붙는 현상을 줄여요."),
            ("ending", "말끝 자연화", "말끝이 약해질 때 음을 덜 채우고 저음 보호를 완화해요."),
            ("micro", "미세 억양 보존", "음높이가 안정적으로 잡힌 구간의 작은 변화를 살려요."),
        ):
            slider(row(speech, (18, 0)), key, title, 0, 100, 5, "%")
            label(speech, note, 12).pack(anchor="w", pady=(4, 0))

        self.heading(monitor, "내 목소리 듣기", "변환한 소리를 내 이어폰으로도 들을 수 있어요.", ("monitor_db",))
        _, self.monitor = self.select(row(monitor,(25,0)), "모니터링 장치")
        self.monitor.bind("<<ComboboxSelected>>", lambda _: self.refresh_controls(), add=True)
        slider(row(monitor,(26,0)), "monitor_db", "모니터 음량", -60, 0, 1, "dB", ("−60 dB","0 dB"), True)
        line(monitor, (22,18))
        label(monitor, "변환 출력과 다른 장치를 선택하세요. 모니터 음량은 상대방에게 영향을 주지 않아요.", 12).pack(anchor="w")
        self.live_change("low_hz")

    def setup_speakers(self):
        page = self.speaker_tab = frame(self.tabs)
        self.heading(page, "화자 선택", "이름이나 번호로 찾아보세요. 화자 변경은 변환을 멈춘 뒤에 할 수 있어요.")
        search = row(page, (15, 7))
        self.filter = tk.StringVar()
        self.filter.trace_add("write", lambda *_: self.list_speakers())
        self.fav_only = tk.BooleanVar()
        Switch(search, "즐겨찾기만 보기", self.fav_only, self.list_speakers).pack(side="right")
        label(search, "검색", 12, "muted", True).pack(side="left", padx=(0, 10))
        field = Box(search, "field", 9, "border", (8, 4))
        field.configure(height=34)
        field.pack(side="left", fill="x", expand=True, padx=(0, 18))
        self.search_entry = tk.Entry(field.inner, font=font(), textvariable=self.filter, insertbackground=P.text,
                                     bg=P.field, fg=P.text, bd=0, highlightthickness=0)
        self.search_entry.pack(fill="both", expand=True)
        bottom = frame(page)
        bottom.pack(side="bottom", fill="x", pady=(8, 0))
        self.favorite = Action(bottom, "☆  즐겨찾기", self.star, width=139)
        self.favorite.pack(side="right")
        self.speaker_info = label(bottom, "", 12, anchor="w", width=1)
        self.speaker_info.pack(side="left", fill="x", expand=True)
        holder = frame(page)
        holder.pack(fill="both", expand=True)
        self.speakers = tk.Listbox(holder, selectmode="browse", exportselection=False, font=font(15),
                     bg=P.field, fg=P.text, bd=0, highlightthickness=1, highlightbackground=P.line,
                     highlightcolor=P.knob, selectbackground=P.lav, selectforeground=P.link,
                     activestyle="none", height=3, relief="flat", cursor="hand2")
        bar = ttk.Scrollbar(holder, command=self.speakers.yview)
        bar.pack(side="right", fill="y")
        self.speakers.configure(yscrollcommand=bar.set)
        self.speakers.pack(side="left", fill="both", expand=True)
        self.speakers.bind("<<ListboxSelect>>", self.choose_speaker)
        self.locked.append(self.speakers)

    def setup_page(self):
        page = self.install_page = frame(self.work.inner)
        self.heading(page, "Beatrice 2 시작하기", "Windows용 공식 플러그인과 JVS 모델을 Lite에서 함께 설치해요.")
        summary = Box(page, "highlight", 13, "", (18, 12))
        summary.configure(height=90)
        summary.pack(fill="x", pady=(20, 13))
        label(summary.inner, "Beatrice 2   /   JVS", 18, "link", True, "Segoe UI").pack(anchor="w", pady=(3, 7))
        label(summary.inner, "화자 100명    ·    CPU 전용    ·    AVX2 필요    ·    41 MB", 13, "accent").pack(anchor="w")
        label(page, "JVS 모델은 허가 없이 영리 목적으로 사용할 수 없어요.", 13, "text", True).pack(anchor="w")
        actions = row(page, (7, 14))
        for title, url in (("JVS 이용 조건  ↗","jvs_corpus"), ("JVS-MuSiC  ↗","jvs_music")):
            Action(actions, title, lambda key=url: webbrowser.open(
                "https://sites.google.com/site/shinnosuketakamichi/research-topics/"+key), "text", 121, 28, 12).pack(side="left")
        Action(actions, "공식 사이트  ↗", self.official, "text", 110, 28, 12).pack(side="right")
        bar = row(page)
        self.download = Action(bar, "공식 팩 설치", lambda: self.begin_install(), "primary", 147, 40, 14)
        self.download.pack(side="left")
        self.import_zip = Action(bar, "ZIP 가져오기", self.browse_zip, "soft", 124, 40)
        self.import_zip.pack(side="left", padx=8)
        self.locked.extend((self.download, self.import_zip))
        self.install_info = label(page, "", 12, wraplength=445, anchor="w", justify="left")
        self.install_info.pack(fill="x", pady=(13,0))
        self.local_pack = Action(page, "다른 모델 열기  ↗", self.browse, "text", 133, 28, 12)
        self.local_pack.pack(anchor="w",pady=(5,0))
        self.locked.append(self.local_pack)
