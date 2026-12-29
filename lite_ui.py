"""Compact Tk components for Lite. All drawing is event-driven."""
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

LIGHT = dict(bg="#f2f0f7", paper="#fffefd", text="#363347", muted="#706b80", soft="#817a91",
             line="#e4e0ec", field="#f8f7fb", accent="#705997", lav="#ece5f7", link="#614b8b",
             green="#347461", mint="#e1f3ec", knob="#9476bd", teal="#68aa97", track="#e8e3ef",
             red="#a54450", danger="#b74d63", primary="#755da2", hover="#61488f", white="#ffffff",
             border="#dcd6e6", star="#916227", peach="#fae9db", highlight="#f5f1fb")
DARK = dict(bg="#16171f", paper="#20212c", text="#eeeaf5", muted="#bcb6cb", soft="#a9a3b7",
            line="#393a4a", field="#292a38", accent="#c6aff0", lav="#393047", link="#d5bdfd",
            green="#a0d9c1", mint="#263f39", knob="#b499de", teal="#7bc6ad", track="#403b50",
            red="#f2a8b5", danger="#ac4158", primary="#8261b3", hover="#9672c6", white="#ffffff",
            border="#4d4a60", star="#f1c880", peach="#47372e", highlight="#30293e")
P = SimpleNamespace(**LIGHT)


def font(size=13, bold=False, family="맑은 고딕"):
    return (family, -size, "bold" if bold else "normal")


def theme(root, dark):
    old = vars(P).copy()
    new = DARK if dark else LIGHT
    vars(P).update(new)
    root.option_add("*TCombobox*Listbox.font", font())
    root.option_add("*TCombobox*Listbox.background", P.paper)
    root.option_add("*TCombobox*Listbox.foreground", P.text)
    root.option_add("*TCombobox*Listbox.selectBackground", P.lav)
    root.option_add("*TCombobox*Listbox.selectForeground", P.link)
    style = ttk.Style(root)
    if style.theme_use() != "clam":
        style.theme_use("clam")
    style.configure("TCombobox", borderwidth=0, relief="flat", arrowsize=13, padding=(3, 2),
                    arrowcolor=P.muted, background=P.field, foreground=P.text, fieldbackground=P.field,
                    lightcolor=P.field, darkcolor=P.field, bordercolor=P.field, focuscolor=P.field)
    style.map("TCombobox", fieldbackground=[("disabled", P.field), ("readonly", P.field)],
              background=[("active", P.lav), ("readonly", P.field)], bordercolor=[("focus", P.field)],
              selectbackground=[("readonly", P.field)], selectforeground=[("disabled", P.soft), ("readonly", P.text)],
              foreground=[("disabled", P.soft), ("readonly", P.text)])
    style.configure("Vertical.TScrollbar", background=P.track, troughcolor=P.field, arrowcolor=P.muted,
                    lightcolor=P.line, darkcolor=P.line, bordercolor=P.field, arrowsize=13)
    style.map("Vertical.TScrollbar", background=[("active", P.lav)])
    style.configure("Content.TCheckbutton", font=font(12), foreground=P.muted, background=P.paper,
                    indicatorbackground=P.field, indicatorforeground=P.accent,
                    upperbordercolor=P.knob, lowerbordercolor=P.knob)
    style.map("Content.TCheckbutton", background=[("active", P.paper)],
              foreground=[("disabled", P.soft), ("active", P.accent)],
              indicatorbackground=[("disabled", P.track), ("active", P.lav)])
    if new == old:
        return
    colors = {value: new[k] for k, value in old.items()}
    def recolor(w):
        if isinstance(w, ttk.Combobox):
            # The popdown is created by Tcl outside of Tkinter's widget tree.
            lb = w.tk.call("ttk::combobox::PopdownWindow", str(w)) + ".f.l"
            w.tk.call(lb, "configure", "-background", P.paper, "-foreground", P.text,
                      "-selectbackground", P.lav, "-selectforeground", P.link)
        elif not isinstance(w, ttk.Widget):
            opts = {k: colors[str(w[k])] for k in ("background", "foreground", "highlightbackground",
                    "highlightcolor", "insertbackground", "selectbackground", "selectforeground") if k in w.keys() and str(w[k]) in colors}
            if opts:
                w.configure(**opts)
        for child in w.winfo_children():
            recolor(child)
        if hasattr(w, "redraw"):
            w.redraw()
    recolor(root)


def frame(parent, bg=None, **kw):
    return tk.Frame(parent, bg=bg or parent["bg"], bd=0, **kw)


def label(parent, text="", size=13, color="muted", bold=False, family="맑은 고딕", **kw):
    return tk.Label(parent, text=text, fg=getattr(P, color), bg=parent["bg"], padx=0, pady=0,
                    font=font(size, bold, family), **kw)


def row(parent, pady=0, **kw):
    obj = frame(parent, **kw)
    obj.pack(fill="x", pady=pady)
    return obj


def columns(parent, count=2, gap=18, pady=0):
    holder = row(parent, pady=pady)
    result = []
    for i in range(count):
        col = frame(holder)
        col.grid(row=0, column=i, sticky="new", padx=(gap//2 if i else 0, gap//2 if i<count-1 else 0))
        holder.columnconfigure(i, weight=1, uniform="same")
        result.append(col)
    return result


def line(parent, pady=0):
    frame(parent, P.line, height=1).pack(fill="x", pady=pady)


def rounded(c, x, y, w, h, r, color, border=""):
    if w < 1 or h < 1:
        return
    r = min(w/2, h/2, r*1.35)
    a, b = x+w, y+h
    c.create_polygon(x+r,y, a-r,y, a,y, a,y+r, a,b-r, a,b, a-r,b,
                     x+r,b, x,b, x,b-r, x,y+r, x,y, smooth=True, splinesteps=18,
                     fill=color, outline=border)


class Box(tk.Canvas):
    """A rounded surface containing a regular, focusable Tk widget tree."""
    def __init__(self, parent, color="paper", radius=16, border="line", pad=(18, 14), **kw):
        super().__init__(parent, width=1, height=1, bg=parent["bg"], highlightthickness=0, bd=0, **kw)
        self.color, self.radius, self.border = color, radius, border
        self.inner = frame(self, getattr(P, color))
        x, y = pad
        self.inner.place(x=x, y=y, relwidth=1, relheight=1, width=-2*x, height=-2*y)
        self.bind("<Configure>", self.redraw)

    def redraw(self, *_):
        self.delete("all")
        rounded(self, 1, 1, self.winfo_width()-2, self.winfo_height()-2, self.radius,
                getattr(P, self.color), getattr(P, self.border) if self.border else "")


class Action(tk.Canvas):
    def __init__(self, parent, text, command, variant="soft", width=90, height=32, size=13, **kw):
        super().__init__(parent, width=width, height=height, bd=0, highlightthickness=0,
                         bg=parent["bg"], takefocus=1, cursor="hand2", **kw)
        self.text, self.command, self.variant, self.size = text, command, variant, size
        self.hover = False
        self.bind("<Configure>", self.redraw)
        self.bind("<FocusIn>", self.redraw)
        self.bind("<FocusOut>", self.redraw)
        self.bind("<Enter>", lambda _: self.enter(True))
        self.bind("<Leave>", lambda _: self.enter(False))
        self.bind("<Button-1>", self.invoke)
        self.bind("<Return>", self.invoke)
        self.bind("<space>", self.invoke)

    def enter(self, over):
        self.hover = over
        self.redraw()

    def invoke(self, *_):
        if self["state"] != "disabled":
            self.command()
        return "break"

    def configure(self, cnf=None, **kw):
        self.text = kw.pop("text", self.text)
        self.variant = kw.pop("variant", self.variant)
        if "state" in kw:
            kw["cursor"] = "arrow" if kw["state"] == "disabled" else "hand2"
            kw["takefocus"] = int(kw["state"] != "disabled")
        if kw or cnf:
            super().configure(cnf, **kw)
        self.redraw()

    def redraw(self, *_):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        off = self["state"] == "disabled"
        over = self.hover and not off
        bg, fg, edge = {
            "primary": (P.hover if over else P.primary, P.white, ""),
            "stop": (P.danger, P.white, ""),
            "text": (P.lav if over else self["bg"], P.link, ""),
            "plain": (P.lav if over else self["bg"], P.muted, ""),
            "outline": (P.lav if over else P.paper, P.text, P.border),
            "selected": (P.paper, P.link, P.border),
            "active": (P.lav, P.link, ""),
            "soft": (P.track if over else P.lav, P.link, ""),
        }[self.variant]
        if off:
            bg, fg = (P.track if self.variant in ("primary", "stop", "soft") else bg), P.soft
        if self.focus_get() == self:
            edge = P.knob
        rounded(self, 1, 1, w-2, h-2, 10, bg, edge)
        self.create_text(w/2, h/2-1, text=self.text, fill=fg,
                         font=font(self.size, self.variant not in ("plain", "text")), width=max(0, w-4))


class Switch(Action):
    def __init__(self, parent, text, variable, command):
        self.variable = variable
        def change():
            variable.set(0 if variable.get() else 1)
            command()
        super().__init__(parent, text, change, width=174, height=30, size=14)
        variable.trace_add("write", self.redraw)

    def redraw(self, *_):
        self.delete("all")
        enabled = self["state"] != "disabled"
        on = self.variable.get()
        y = self.winfo_height()/2
        rounded(self, 1, y-10, 36, 20, 10, (P.teal if on else P.border) if enabled else P.track,
                P.knob if self.focus_get() == self else "")
        x = 27 if on else 11
        self.create_oval(x-7, y-7, x+7, y+7, fill=P.white, outline="")
        self.create_text(47, y-1, anchor="w", fill=P.text if enabled else P.soft,
                         text=self.text, font=font(self.size, True))


class Slider(tk.Canvas):
    def __init__(self, parent, var, low, high, step, default, green=False):
        super().__init__(parent, width=1, height=25, bg=parent["bg"], cursor="hand2",
                         highlightthickness=0, bd=0, takefocus=True)
        self.var, self.low, self.high, self.step, self.default = var, low, high, step, default
        self.green = green
        var.trace_add("write", self.redraw)
        for event in ("<Configure>", "<FocusIn>", "<FocusOut>"):
            self.bind(event, self.redraw)
        self.bind("<Button-1>", self.change)
        self.bind("<B1-Motion>", self.change)
        self.bind("<Double-Button-1>", lambda _: self.set(default))
        for key, delta in (("Left", -step), ("Right", step), ("Down", -step), ("Up", step)):
            self.bind("<"+key+">", lambda _, d=delta: self.set(var.get()+d))
        self.bind("<Home>", lambda _: self.set(low))
        self.bind("<End>", lambda _: self.set(high))

    def configure(self, cnf=None, **kw):
        if "state" in kw:
            kw["cursor"] = "arrow" if kw["state"] == "disabled" else "hand2"
            kw["takefocus"] = int(kw["state"] != "disabled")
        super().configure(cnf, **kw)
        self.redraw()

    def change(self, event):
        if self["state"] == "normal":
            self.focus_set()
            self.set(self.low+(self.high-self.low)*(event.x-10)/max(1, self.winfo_width()-20))

    def set(self, value):
        if self["state"] == "normal":
            value = self.low + round((value-self.low)/self.step)*self.step
            self.var.set(round(min(self.high, max(self.low, value)), 4))
        return "break"

    def redraw(self, *_):
        self.delete("all")
        w = max(1, self.winfo_width()-20)
        x = round(10 + w*(self.var.get()-self.low)/(self.high-self.low))
        c = P.teal if self.green else P.knob
        if self["state"] != "normal":
            c = P.border
        self.create_line(10,12,10+w,12, fill=P.track, width=5, capstyle="round")
        self.create_line(10,12,x,12, fill=c, width=5, capstyle="round")
        if self.focus_get() == self:
            self.create_oval(x-10,2,x+10,22, outline=c)
        self.create_oval(x-7,5,x+7,19, outline=c, fill=P.paper, width=3)


class Mark(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, width=43, height=43, bg=parent["bg"], highlightthickness=0)
        self.bind("<Configure>", self.redraw)

    def redraw(self, *_):
        self.delete("all")
        rounded(self, 1,1,41,41,14, P.lav, P.paper)
        for i,h in enumerate((9,19,27,19,9)):
            self.create_line(11+i*5,22-h/2,11+i*5,22+h/2,fill=P.accent,width=3,capstyle="round")


class Tabs(tk.Frame):
    def __init__(self, parent, names):
        super().__init__(parent, bg=P.paper)
        self.items, self.pages = [], []
        self.index = 0
        head = frame(self, P.field)
        head.pack(fill="x")
        for i, name in enumerate(names):
            btn = Action(head, name, lambda j=i: self.select(j), "plain", height=35, width=1)
            btn.grid(row=0, column=i, sticky="ew", padx=2, pady=2)
            head.columnconfigure(i, weight=1, uniform="tabs")
            self.items.append(btn)
            self.pages.append(frame(self))
        self.body = frame(self)
        self.body.pack(fill="both", expand=True)
        self.select(0)

    def select(self, idx=None):
        if idx is None:
            return str(self.pages[self.index])
        self.pages[self.index].place_forget()
        self.index = idx
        for i, btn in enumerate(self.items):
            btn.configure(variant="selected" if idx == i else "plain")
        page = self.pages[idx]
        page.place(in_=self.body, relwidth=1, relheight=1)
        page.lift()


class Level(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, width=1, height=7, bg=parent["bg"], highlightthickness=0)
        self.peak = 0.
        self.bind("<Configure>", self.redraw)

    def set(self, value):
        from math import log10
        self.peak = max(0., min(1., 1 + 20*log10(max(.001, value))/60))
        self.redraw()

    def redraw(self, *_):
        self.delete("all")
        w = self.winfo_width() - 6
        self.create_line(3, 3, w+3, 3, width=5, capstyle="round", fill=P.track)
        if self.peak > 0:
            self.create_line(3, 3, 3+w*self.peak, 3, width=5, capstyle="round",
                             fill=P.red if self.peak >= .995 else P.teal)
