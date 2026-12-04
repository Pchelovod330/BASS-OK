#!/usr/bin/env python3
"""
Bass-ok v3: живое превью, много параметров, выбор трека кнопкой, лёгкий дизайн.

Запуск:
    python bassok_gui.py                 (трек выбирается кнопкой)
    python bassok_gui.py "C:\\music\\track.mp3"

Нужно: pip install numpy scipy pedalboard sounddevice
Сборка в exe: build_exe.bat
"""
import math
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import sounddevice as sd
from scipy.signal import butter, correlate, sosfilt, sosfiltfilt
from pedalboard import LowShelfFilter, PeakFilter, Compressor, Limiter, LowpassFilter
from pedalboard.io import AudioFile

try:  # основной декодер: libsndfile (mp3, wav, flac, ogg)
    import soundfile as sf
except Exception:  # noqa: BLE001
    sf = None

MAX_PASSES = 5
BLOCK = 2048  # размер блока для живой обработки

MODES = {
    "Мягкий (tanh)": "soft",
    "Жёсткий (clip)": "hard",
    "Фолдинг (волны)": "fold",
}

# Значения "всё выключено". Пресеты перекрывают только то, что в них указано.
CLEAN = dict(
    boost=0, bass_freq=60, peak=0, peak_q=1.0,
    sub=0, sub_freq=50, sub_sat=0,
    mode="soft", drive=0, dist_band=20000, passes=1,
    comp_on=False, comp_thr=-18, comp_ratio=4,
    lp=20000, mix=100, limit_in=0, ceiling=-3,
)

PRESETS = {
    "Чистый (всё выключено)": {},
    "Лёгкий": dict(boost=8, bass_freq=70, sub=50, comp_on=True, comp_ratio=3),
    "Качает": dict(boost=10, bass_freq=65, peak=2, sub=55, sub_sat=10, drive=2,
                   dist_band=250, comp_on=True, comp_ratio=3, ceiling=-4),
    "Тяжёлый": dict(boost=12, bass_freq=60, peak=3, sub=60, sub_sat=20, drive=5,
                    dist_band=300, comp_on=True, ceiling=-5),
    "Жёсткий": dict(boost=14, bass_freq=58, peak=5, sub=65, sub_sat=30, drive=8,
                    dist_band=400, passes=2, comp_on=True, ceiling=-6),
    "Ад": dict(boost=17, bass_freq=55, peak=6, sub=75, sub_sat=40, drive=13, mode="hard",
               dist_band=500, passes=2, lp=12000, comp_on=True, comp_ratio=6, ceiling=-8),
}

# ---------- цвета и шрифты (две темы: светлая и тёмная) ----------
LIGHT = dict(
    BG="#FFFFFF", SURFACE="#F4F5FA", TEXT="#1B1F2A", MUTED="#8A90A2",
    ACC="#6C5CE7", ACC_HOVER="#5847D6", LINE="#E4E7F0", ACC_OFF="#C9CDE6",
)
DARK = dict(
    BG="#14161C", SURFACE="#1F222B", TEXT="#E8EAF0", MUTED="#8B90A0",
    ACC="#8B7CFF", ACC_HOVER="#A296FF", LINE="#2C303B", ACC_OFF="#3A3D5C",
)
THEMES = {"light": LIGHT, "dark": DARK}
FONT = "Segoe UI"
THEME_FILE = Path.home() / ".bass-ok-theme"


def load_theme():
    try:
        t = THEME_FILE.read_text().strip()
        return t if t in THEMES else "light"
    except Exception:  # noqa: BLE001
        return "light"


def save_theme(name):
    try:
        THEME_FILE.write_text(name)
    except Exception:  # noqa: BLE001
        pass


def db(x: float) -> float:
    return 10 ** (x / 20.0)


# ======================= обработка звука =======================
def distort(x, drive_db, mode):
    y = x * db(drive_db)
    if mode == "hard":
        return np.clip(y, -1.0, 1.0)
    if mode == "fold":
        return np.sin(y * (np.pi / 2))
    return np.tanh(y)


class Stage:
    """Один проход: дисторшн (во всей полосе или только в низах) и компрессор."""

    def __init__(self, sr, ch):
        self.sr = sr
        self.comp = Compressor(threshold_db=-18, ratio=4, attack_ms=5, release_ms=80)
        self.zi = np.zeros((2, ch, 2))
        self.sos = None
        self.band = None
        self.last = None

    def configure(self, p):
        key = (p["comp_thr"], p["comp_ratio"])
        if key != self.last:
            self.comp.threshold_db = p["comp_thr"]
            self.comp.ratio = p["comp_ratio"]
            self.last = key
        if p["dist_band"] < 19000:
            band = min(p["dist_band"], self.sr * 0.45)
            if band != self.band:
                self.sos = butter(4, band, "low", fs=self.sr, output="sos")
                self.band = band

    def run(self, x, p):
        self.configure(p)
        sr = self.sr
        if p["drive"] > 0.05:
            if p["dist_band"] < 19000:
                low, self.zi = sosfilt(self.sos, x, axis=-1, zi=self.zi)
                low = low.astype(np.float32)
                x = distort(low, p["drive"], p["mode"]) + (x - low)
            else:
                x = distort(x, p["drive"], p["mode"])
        if p["comp_on"]:
            x = self.comp(x, sr, reset=False)
        return np.ascontiguousarray(x, dtype=np.float32)


class Engine:
    """Вся цепочка обработки, работает блоками и сохраняет состояние между ними."""

    def __init__(self, sr, ch, in_scale):
        self.sr = sr
        self.in_scale = float(in_scale)
        self.shelf = LowShelfFilter(cutoff_frequency_hz=120, gain_db=0, q=0.8)
        self.peak = PeakFilter(cutoff_frequency_hz=60, gain_db=0, q=1.0)
        self.last_eq = None
        self.stages = [Stage(sr, ch) for _ in range(MAX_PASSES)]
        self.lp = LowpassFilter(cutoff_frequency_hz=20000)
        self.limiter = Limiter(threshold_db=-3.0, release_ms=50.0)
        self.phase = 0.0
        self.last_lp = None
        self.last_ceiling = None

    def process(self, block, env, p):
        sr = self.sr
        x = np.ascontiguousarray(block * self.in_scale, dtype=np.float32)
        dry = x
        if p["ab"]:
            return dry
        n = x.shape[1]

        # 1) буст баса: ОДИН раз (проходы повторяют только дисторшн и компрессор)
        key = (p["bass_freq"], p["boost"], p["peak"], p["peak_q"])
        if key != self.last_eq:
            self.shelf.cutoff_frequency_hz = p["bass_freq"] * 2
            self.shelf.gain_db = p["boost"]
            self.peak.cutoff_frequency_hz = p["bass_freq"]
            self.peak.gain_db = p["peak"]
            self.peak.q = p["peak_q"]
            self.last_eq = key
        x = self.shelf(x, sr, reset=False)
        x = self.peak(x, sr, reset=False)

        # 2) синтезированный саб-бас (после буста, чтобы буст его не умножал)
        if p["sub"] > 0.01:
            inc = 2 * np.pi * p["sub_freq"] / sr
            ph = self.phase + inc * np.arange(1, n + 1)
            self.phase = float(ph[-1] % (2 * np.pi))
            s = np.sin(ph)
            k = p["sub_sat"] / 100.0
            if k > 0.01:
                g = 1 + 8 * k
                s = np.tanh(s * g) / np.tanh(g)
            sub = (s * env[:n] * (p["sub"] / 100.0 * 0.6)).astype(np.float32)
            x = (x + sub[None, :]).astype(np.float32)

        for i in range(int(p["passes"])):
            x = self.stages[i].run(x, p)

        if p["lp"] < 19000:
            if p["lp"] != self.last_lp:
                self.lp.cutoff_frequency_hz = p["lp"]
                self.last_lp = p["lp"]
            x = self.lp(x, sr, reset=False)

        x = np.ascontiguousarray(x * db(p["limit_in"]), dtype=np.float32)
        if p["ceiling"] != self.last_ceiling:
            self.limiter.threshold_db = p["ceiling"]
            self.last_ceiling = p["ceiling"]
        x = self.limiter(x, sr, reset=False)
        c = db(p["ceiling"])
        x = np.clip(x, -c, c)

        m = p["mix"] / 100.0
        if m < 0.999:
            x = dry * (1 - m) + x * m
        return np.ascontiguousarray(x, dtype=np.float32)


def decode(path):
    """Читает файл. Возвращает (аудио[каналы, сэмплы], частота, имя декодера)."""
    ext = Path(path).suffix.lower()
    if sf is not None and ext in (".mp3", ".wav", ".flac", ".ogg", ".aiff", ".aif"):
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return np.ascontiguousarray(data.T), int(sr), "soundfile"
        except Exception:  # noqa: BLE001
            pass  # не вышло, пробуем pedalboard
    with AudioFile(str(path)) as f:
        audio = f.read(f.frames)
        sr = int(f.samplerate)
    return audio, sr, "pedalboard"


def channel_lag_ms(audio, sr):
    """На сколько мс правый канал отстаёт от левого (плюс: отстаёт, минус: опережает)."""
    if audio.shape[0] < 2:
        return 0.0
    n = audio.shape[1]
    start = n // 4
    seg = audio[:2, start:start + sr * 10].astype(np.float64)
    left, right = seg[0], seg[1]
    if len(left) < sr or np.abs(left).max() < 1e-6 or np.abs(right).max() < 1e-6:
        return 0.0
    c = correlate(right, left, mode="full", method="fft")
    mid = len(left) - 1
    maxlag = int(sr * 0.05)  # ищем в пределах ±50 мс
    window = c[mid - maxlag: mid + maxlag + 1]
    return (int(np.argmax(window)) - maxlag) / sr * 1000.0


def load_track(path):
    audio, sr, decoder = decode(path)
    audio = np.ascontiguousarray(audio[:2], dtype=np.float32)
    lag = channel_lag_ms(audio, sr)
    if audio.shape[1] < BLOCK * 4:
        audio = np.pad(audio, ((0, 0), (0, BLOCK * 4 - audio.shape[1])))
    peak = float(np.abs(audio).max())
    in_scale = 0.7 / peak if peak > 0 else 1.0

    # огибающая низов для саб-баса считается один раз
    mono = audio.mean(axis=0).astype(np.float64)
    bass = sosfiltfilt(butter(4, 120, "low", fs=sr, output="sos"), mono)
    env = sosfiltfilt(butter(2, 15, "low", fs=sr, output="sos"), np.abs(bass))
    env = (env / (env.max() + 1e-9)).astype(np.float32)
    return audio, sr, in_scale, env, decoder, lag


def render(audio, env, sr, in_scale, p, normalize):
    """Обработка всего трека той же цепочкой (для сохранения)."""
    eng = Engine(sr, audio.shape[0], in_scale)
    p = dict(p)
    p["ab"] = False
    n = audio.shape[1]
    step = 16384
    chunks = []
    for s in range(0, n, step):
        chunks.append(eng.process(audio[:, s:s + step], env[s:s + step], p))
    out = np.concatenate(chunks, axis=1)
    if normalize:
        peak = float(np.abs(out).max())
        if peak > 0:
            out = out / peak * db(p["ceiling"])
    return out.astype(np.float32)


# ======================= оформление =======================
def apply_theme(root, pal):
    BG, SURFACE, TEXT, MUTED = pal["BG"], pal["SURFACE"], pal["TEXT"], pal["MUTED"]
    ACC, ACC_HOVER, LINE, ACC_OFF = pal["ACC"], pal["ACC_HOVER"], pal["LINE"], pal["ACC_OFF"]

    root.configure(bg=BG)
    st = ttk.Style(root)
    st.theme_use("clam")

    st.configure(".", background=BG, foreground=TEXT, font=(FONT, 10),
                 bordercolor=LINE, focuscolor=BG)
    st.configure("TFrame", background=BG)
    st.configure("TLabel", background=BG, foreground=TEXT)
    st.configure("Title.TLabel", font=(FONT, 18, "bold"), foreground=TEXT)
    st.configure("Muted.TLabel", foreground=MUTED)

    # кнопки
    st.configure("Accent.TButton", background=ACC, foreground="#FFFFFF",
                 bordercolor=ACC, lightcolor=ACC, darkcolor=ACC,
                 borderwidth=0, relief="flat", padding=(18, 9),
                 font=(FONT, 10, "bold"), focuscolor=ACC)
    st.map("Accent.TButton",
           background=[("disabled", ACC_OFF), ("active", ACC_HOVER)],
           bordercolor=[("disabled", ACC_OFF), ("active", ACC_HOVER)],
           lightcolor=[("disabled", ACC_OFF), ("active", ACC_HOVER)],
           darkcolor=[("disabled", ACC_OFF), ("active", ACC_HOVER)],
           foreground=[("disabled", "#FFFFFF")])
    st.configure("Soft.TButton", background=SURFACE, foreground=TEXT,
                 bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE,
                 borderwidth=0, relief="flat", padding=(16, 8), focuscolor=SURFACE)
    st.map("Soft.TButton",
           background=[("disabled", SURFACE), ("active", LINE)],
           bordercolor=[("disabled", SURFACE), ("active", LINE)],
           lightcolor=[("disabled", SURFACE), ("active", LINE)],
           darkcolor=[("disabled", SURFACE), ("active", LINE)],
           foreground=[("disabled", MUTED)])

    # ползунки
    st.configure("Horizontal.TScale", background=ACC, troughcolor=LINE,
                 bordercolor=BG, lightcolor=ACC, darkcolor=ACC, sliderlength=18)
    st.map("Horizontal.TScale", background=[("active", ACC_HOVER)],
           lightcolor=[("active", ACC_HOVER)], darkcolor=[("active", ACC_HOVER)])

    # вкладки
    st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 6))
    st.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(16, 8),
                 borderwidth=0, bordercolor=BG, lightcolor=BG, darkcolor=BG,
                 font=(FONT, 10))
    st.map("TNotebook.Tab",
           foreground=[("selected", ACC)],
           background=[("selected", BG), ("active", BG)],
           lightcolor=[("selected", BG)], bordercolor=[("selected", BG)],
           font=[("selected", (FONT, 10, "bold"))])

    # галочки и выпадающий список
    st.configure("TCheckbutton", background=BG, foreground=TEXT, focuscolor=BG,
                 indicatorbackground=SURFACE, indicatorforeground=ACC)
    st.map("TCheckbutton", background=[("active", BG)], foreground=[("active", ACC)],
           indicatorbackground=[("selected", ACC), ("active", LINE)],
           indicatorforeground=[("selected", "#FFFFFF")])
    st.configure("TCombobox", fieldbackground=SURFACE, background=SURFACE,
                 foreground=TEXT, bordercolor=SURFACE, lightcolor=SURFACE,
                 darkcolor=SURFACE, arrowcolor=MUTED, padding=6)
    st.map("TCombobox", fieldbackground=[("readonly", SURFACE)],
           foreground=[("readonly", TEXT)], selectbackground=[("readonly", SURFACE)],
           selectforeground=[("readonly", TEXT)])
    root.option_add("*TCombobox*Listbox.background", SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACC)
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")


# ======================= интерфейс =======================
class Ctrl:
    def __init__(self, get, set_):
        self.get = get
        self.set = set_


def jump_scale(scale, on_press=None):
    """Клик по ползунку сразу переносит бегунок в эту точку, дальше можно тянуть."""

    def move(event):
        lo, hi = float(scale.cget("from")), float(scale.cget("to"))
        try:
            v = float(scale.get(event.x, event.y))
        except (tk.TclError, ValueError):
            return "break"
        scale.set(min(max(v, lo), hi))
        return "break"

    def press(event):
        if on_press:
            on_press()
        return move(event)

    scale.bind("<Button-1>", press)
    scale.bind("<B1-Motion>", move)


def fmt_hz_full(v):
    return "весь звук" if v >= 19000 else f"{v:.0f} Гц"


def fmt_hz_off(v):
    return "выкл" if v >= 19000 else f"{v:.0f} Гц"


class App:
    def __init__(self, root: tk.Tk, path=None):
        self.root = root
        self.ctrls = {}
        self.combos = []
        self.ready = False
        self.p = None

        # состояние трека (пока трек не выбран, всё пусто)
        self.path = None
        self.audio = None
        self.env = None
        self.engine = None
        self.sr = 44100
        self.in_scale = 1.0
        self.total = 0
        self.out_ch = 2

        self.pos = 0
        self.playing = False
        self.seeking = False
        self.loading = False
        self.error = None
        self.stream = None

        self.theme = load_theme()
        self.pal = THEMES[self.theme]
        apply_theme(root, self.pal)
        root.title("Bass-ok")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        top = ttk.Frame(root, padding=(24, 20))
        top.grid()

        # шапка
        head = ttk.Frame(top)
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(1, weight=1)
        ttk.Label(head, text="Bass-ok", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        self.open_btn = ttk.Button(head, text="Открыть трек…", style="Accent.TButton",
                                   command=self.choose_track)
        self.open_btn.grid(row=0, column=3, sticky="e")
        self.theme_btn = ttk.Button(head, text="", style="Soft.TButton",
                                    command=self.toggle_theme)
        self.theme_btn.grid(row=0, column=2, sticky="e", padx=(0, 10))
        self.name_lbl = ttk.Label(top, text="Трек не выбран", style="Muted.TLabel")
        self.name_lbl.grid(row=1, column=0, sticky="w", pady=(6, 0))

        # плеер
        tr = ttk.Frame(top)
        tr.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        self.play_btn = ttk.Button(tr, text="▶  Играть", style="Soft.TButton", width=11,
                                   command=self.toggle_play)
        self.play_btn.grid(row=0, column=0)
        self.seek_var = tk.DoubleVar(value=0)
        self.seek = ttk.Scale(tr, from_=0, to=1, variable=self.seek_var, length=360)
        self.seek.grid(row=0, column=1, padx=14)
        jump_scale(self.seek, on_press=lambda: setattr(self, "seeking", True))
        self.seek.bind("<ButtonRelease-1>", self.on_seek_release)
        self.time_lbl = ttk.Label(tr, text="0:00 / 0:00", style="Muted.TLabel", width=11)
        self.time_lbl.grid(row=0, column=2)

        # пресеты и A/B
        opts = ttk.Frame(top)
        opts.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        self.preset_var = tk.StringVar(value="Лёгкий")
        cb = ttk.Combobox(opts, textvariable=self.preset_var, values=list(PRESETS),
                          state="readonly", width=24)
        cb.grid(row=0, column=0)
        self.combos.append(cb)
        cb.bind("<<ComboboxSelected>>", lambda e: self.apply_preset(self.preset_var.get()))
        self.make_check(opts, 0, "ab", "A/B: слушать оригинал", False, col=1, padx=(18, 0))

        vol = ttk.Frame(top)
        vol.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.make_slider(vol, 0, "volume", "Громкость прослушивания", 0, 100, 40, "{:.0f}%")

        # вкладки с настройками
        nb = ttk.Notebook(top)
        nb.grid(row=5, column=0, pady=(14, 8), sticky="ew")

        t1 = ttk.Frame(nb, padding=(0, 10))
        t2 = ttk.Frame(nb, padding=(0, 10))
        t3 = ttk.Frame(nb, padding=(0, 10))
        nb.add(t1, text="Бас")
        nb.add(t2, text="Дисторшн")
        nb.add(t3, text="Звук и выход")

        r = 0
        r = self.make_slider(t1, r, "boost", "Буст баса (low-shelf), дБ", 0, 40, 0, "{:.1f}")
        r = self.make_slider(t1, r, "bass_freq", "Частота баса, Гц", 30, 250, 60, "{:.0f}", "log")
        r = self.make_slider(t1, r, "peak", "Пик на частоте баса, дБ", 0, 30, 0, "{:.1f}")
        r = self.make_slider(t1, r, "peak_q", "Добротность пика (Q)", 0.3, 4, 1.0, "{:.2f}")
        r = self.make_slider(t1, r, "sub", "Саб-бас (синтез), %", 0, 100, 0, "{:.0f}")
        r = self.make_slider(t1, r, "sub_freq", "Частота саба, Гц", 25, 90, 50, "{:.0f}")
        r = self.make_slider(t1, r, "sub_sat", "Насыщенность саба, %", 0, 100, 0, "{:.0f}")

        r = 0
        self.make_combo(t2, r, "mode", "Тип дисторшна", MODES, "Мягкий (tanh)")
        r += 1
        r = self.make_slider(t2, r, "drive", "Дисторшн (drive), дБ", 0, 50, 0, "{:.1f}")
        r = self.make_slider(t2, r, "dist_band", "Дисторшн только ниже, Гц", 100, 20000, 20000,
                             fmt_hz_full, "log")
        r = self.make_slider(t2, r, "passes", "Проходы (повтор дисторшна и компрессора)", 1, MAX_PASSES, 1,
                             "{:.0f}", "int")
        self.make_check(t2, r, "comp_on", "Компрессор", False)
        r += 1
        r = self.make_slider(t2, r, "comp_thr", "Порог компрессора, дБ", -40, 0, -18, "{:.0f}")
        r = self.make_slider(t2, r, "comp_ratio", "Степень сжатия", 1, 20, 4, "{:.1f}")

        r = 0
        r = self.make_slider(t3, r, "lp", "Срез верхов (lowpass), Гц", 200, 20000, 20000,
                             fmt_hz_off, "log")
        r = self.make_slider(t3, r, "mix", "Обработка / оригинал, %", 0, 100, 100, "{:.0f}%")
        r = self.make_slider(t3, r, "limit_in", "Усиление перед лимитером, дБ", -12, 24, 0, "{:.1f}")
        r = self.make_slider(t3, r, "ceiling", "Потолок громкости, дБ", -24, -0.1, -3, "{:.1f}")

        # низ окна
        bot = ttk.Frame(top)
        bot.grid(row=6, column=0, sticky="ew", pady=(6, 0))
        bot.columnconfigure(0, weight=1)
        self.norm_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bot, text="Нормализовать при сохранении",
                        variable=self.norm_var).grid(row=0, column=0, sticky="w")
        self.save_btn = ttk.Button(bot, text="Сохранить…", style="Soft.TButton",
                                   command=self.save, state="disabled")
        self.save_btn.grid(row=0, column=1, sticky="e")
        self.status = tk.StringVar(value="Выбери трек, чтобы начать.")
        ttk.Label(top, textvariable=self.status, style="Muted.TLabel", wraplength=520,
                  justify="left").grid(
            row=7, column=0, sticky="w", pady=(10, 0))

        self.refresh_theme_bits()
        self.ready = True
        self.apply_preset("Лёгкий")
        self.sync()
        self.poll()

        if path:
            root.after(200, lambda: self.open_track(path))

    # ---------- построение элементов ----------
    def make_slider(self, parent, row, key, label, lo, hi, default, fmt, kind="lin"):
        var = tk.DoubleVar()
        lbl = ttk.Label(parent, width=10, anchor="e", style="Muted.TLabel")
        if kind == "log":
            lo_s, hi_s = math.log10(lo), math.log10(hi)
        else:
            lo_s, hi_s = lo, hi

        def get():
            v = var.get()
            if kind == "log":
                return 10 ** v
            if kind == "int":
                return int(round(v))
            return v

        def set_(val):
            var.set(math.log10(val) if kind == "log" else val)

        def on_change(*_):
            if kind == "int":
                v = var.get()
                if v != round(v):
                    var.set(round(v))
                    return
            v = get()
            lbl.config(text=fmt(v) if callable(fmt) else fmt.format(v))
            self.sync()

        var.trace_add("write", on_change)
        ttk.Label(parent, text=label, width=30).grid(row=row, column=0, sticky="w", pady=4)
        scale = ttk.Scale(parent, from_=lo_s, to=hi_s, variable=var, length=240)
        scale.grid(row=row, column=1, padx=10)
        jump_scale(scale)
        lbl.grid(row=row, column=2, sticky="e")
        self.ctrls[key] = Ctrl(get, set_)
        set_(default)
        return row + 1

    def make_check(self, parent, row, key, label, default, col=0, padx=0):
        var = tk.BooleanVar(value=default)
        var.trace_add("write", lambda *_: self.sync())
        ttk.Checkbutton(parent, text=label, variable=var).grid(
            row=row, column=col, columnspan=3, sticky="w", pady=4, padx=padx)
        self.ctrls[key] = Ctrl(var.get, var.set)

    def make_combo(self, parent, row, key, label, mapping, default):
        var = tk.StringVar(value=default)
        var.trace_add("write", lambda *_: self.sync())
        ttk.Label(parent, text=label, width=30).grid(row=row, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(parent, textvariable=var, values=list(mapping), state="readonly",
                          width=22)
        cb.grid(row=row, column=1, sticky="w", padx=10)
        self.combos.append(cb)
        rev = {v: k for k, v in mapping.items()}
        self.ctrls[key] = Ctrl(lambda: mapping[var.get()], lambda v: var.set(rev[v]))

    def toggle_theme(self):
        self.theme = "dark" if self.theme == "light" else "light"
        self.pal = THEMES[self.theme]
        apply_theme(self.root, self.pal)
        self.refresh_theme_bits()
        save_theme(self.theme)

    def refresh_theme_bits(self):
        """Обновляет то, что не меняется стилями само: кнопку темы, имя трека, списки."""
        pal = self.pal
        self.theme_btn.config(text="☀  Светлая" if self.theme == "dark" else "☾  Тёмная")
        self.name_lbl.config(foreground=pal["TEXT"] if self.audio is not None else pal["MUTED"])
        for cb in self.combos:
            try:
                pop = self.root.tk.call("ttk::combobox::PopdownWindow", str(cb))
                self.root.tk.call(f"{pop}.f.l", "configure",
                                  "-background", pal["SURFACE"], "-foreground", pal["TEXT"],
                                  "-selectbackground", pal["ACC"], "-selectforeground", "#FFFFFF")
            except tk.TclError:
                pass

    def apply_preset(self, name):
        values = {**CLEAN, **PRESETS[name]}
        for k, v in values.items():
            self.ctrls[k].set(v)
        self.sync()

    def sync(self):
        """Копирует значения ползунков в обычный словарь для аудио-потока."""
        if not self.ready:
            return
        self.p = {k: c.get() for k, c in self.ctrls.items()}

    # ---------- выбор и загрузка трека ----------
    def choose_track(self):
        if self.loading:
            return
        path = filedialog.askopenfilename(
            title="Выбери трек",
            filetypes=[("Аудио", "*.mp3 *.wav *.flac *.ogg *.aiff *.m4a *.aac"),
                       ("Все файлы", "*.*")],
        )
        if path:
            self.open_track(path)

    def open_track(self, path):
        if self.loading:
            return
        self.loading = True
        self.playing = False
        self.play_btn.config(text="▶  Играть", state="disabled")
        self.open_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.status.set("Загрузка трека…")

        def work():
            try:
                data = load_track(path)
                self.root.after(0, lambda: self.track_loaded(Path(path), data))
            except Exception as e:  # noqa: BLE001
                self.root.after(0, lambda: self.track_failed(e))

        threading.Thread(target=work, daemon=True).start()

    def track_loaded(self, path, data):
        audio, sr, in_scale, env, decoder, lag = data
        self.stop_stream()  # поток остановлен: можно безопасно менять данные
        self.path = path
        self.audio, self.sr, self.in_scale, self.env = audio, sr, in_scale, env
        self.total = audio.shape[1]
        self.out_ch = audio.shape[0]
        self.engine = Engine(sr, self.out_ch, in_scale)
        self.pos = 0
        self.seek.configure(to=self.total / sr)
        self.seek_var.set(0)
        self.name_lbl.config(text=path.name, foreground=self.pal["TEXT"])
        self.root.title(f"Bass-ok: {path.name}")

        try:
            self.stream = sd.OutputStream(
                samplerate=sr, channels=self.out_ch, dtype="float32",
                blocksize=BLOCK, callback=self.callback)
            self.stream.start()
            info = f"Загружено ({decoder}, {sr} Гц, {'стерео' if self.out_ch == 2 else 'моно'})."
            if abs(lag) >= 0.2:
                info += f" В файле правый канал {'отстаёт' if lag > 0 else 'опережает'} на {abs(lag):.1f} мс."
            else:
                info += " Каналы синхронны."
            self.status.set(info)
        except Exception as e:  # noqa: BLE001
            self.status.set("Нет звукового устройства")
            messagebox.showerror("Bass-ok", f"Не удалось открыть звуковое устройство:\n{e}")

        self.loading = False
        self.play_btn.config(state="normal")
        self.open_btn.config(state="normal")
        self.save_btn.config(state="normal")

    def track_failed(self, err):
        self.loading = False
        self.play_btn.config(state="normal")
        self.open_btn.config(state="normal")
        self.save_btn.config(state="normal" if self.audio is not None else "disabled")
        self.status.set("Не удалось открыть файл")
        messagebox.showerror("Bass-ok", f"Не удалось открыть файл:\n{err}")

    def stop_stream(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    # ---------- плеер ----------
    def get_block(self, n):
        total, pos = self.total, self.pos
        end = pos + n
        if end <= total:
            blk = self.audio[:, pos:end]
            env = self.env[pos:end]
            self.pos = end % total
        else:
            k = total - pos
            blk = np.concatenate((self.audio[:, pos:], self.audio[:, :n - k]), axis=1)
            env = np.concatenate((self.env[pos:], self.env[:n - k]))
            self.pos = n - k
        return blk, env

    def callback(self, outdata, frames, time_info, status):
        try:
            if not self.playing or self.p is None or self.engine is None:
                outdata.fill(0)
                return
            p = self.p
            blk, env = self.get_block(frames)
            out = self.engine.process(blk, env, p)
            out = out * (p["volume"] / 100.0)
            np.clip(out, -1.0, 1.0, out=out)
            outdata[:] = out.T
        except Exception as e:  # noqa: BLE001
            outdata.fill(0)
            self.playing = False
            self.error = str(e)

    def toggle_play(self):
        if self.engine is None:
            self.choose_track()
            return
        self.playing = not self.playing
        self.play_btn.config(text="⏸  Пауза" if self.playing else "▶  Играть")

    def on_seek_release(self, _event):
        if self.total:
            self.pos = int(min(self.seek_var.get() * self.sr, self.total - 1))
        self.seeking = False

    @staticmethod
    def fmt_time(sec):
        sec = int(sec)
        return f"{sec // 60}:{sec % 60:02d}"

    def poll(self):
        if self.error:
            err, self.error = self.error, None
            self.play_btn.config(text="▶  Играть")
            messagebox.showerror("Bass-ok", f"Ошибка обработки:\n{err}")
        if self.total:
            if not self.seeking:
                self.seek_var.set(self.pos / self.sr)
            cur = self.seek_var.get() if self.seeking else self.pos / self.sr
            self.time_lbl.config(
                text=f"{self.fmt_time(cur)} / {self.fmt_time(self.total / self.sr)}")
        self.root.after(150, self.poll)

    # ---------- сохранение ----------
    def save(self):
        if self.audio is None:
            return
        out = filedialog.asksaveasfilename(
            title="Сохранить трек",
            defaultextension=".wav",
            initialdir=str(self.path.parent),
            initialfile=self.path.stem + "_destroyed.wav",
            filetypes=[("WAV", "*.wav"), ("MP3", "*.mp3"), ("FLAC", "*.flac")],
        )
        if not out:
            return
        p = dict(self.p)
        normalize = bool(self.norm_var.get())
        audio, env, sr, in_scale = self.audio, self.env, self.sr, self.in_scale
        self.save_btn.config(state="disabled")
        self.status.set("Сохранение… (играть можно дальше)")

        def work():
            try:
                res = render(audio, env, sr, in_scale, p, normalize)
                with AudioFile(out, "w", sr, res.shape[0]) as f:
                    f.write(res)
                msg = f"Сохранено: {out}"
            except Exception as e:  # noqa: BLE001
                msg = f"Ошибка сохранения: {e}"
            self.root.after(0, lambda: self.save_done(msg))

        threading.Thread(target=work, daemon=True).start()

    def save_done(self, msg):
        self.save_btn.config(state="normal")
        self.status.set(msg)

    def on_close(self):
        self.playing = False
        self.stop_stream()
        self.root.destroy()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    root = tk.Tk()
    try:
        App(root, path)
    except Exception as e:  # noqa: BLE001
        messagebox.showerror("Bass-ok", f"Не удалось запустить:\n{e}")
        sys.exit(1)
    root.mainloop()


if __name__ == "__main__":
    main()
