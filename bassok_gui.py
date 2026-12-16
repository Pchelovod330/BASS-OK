#!/usr/bin/env python3
"""
Bass-ok v3: живое превью, много параметров, выбор трека кнопкой, лёгкий дизайн.

Запуск:
    python bassok_gui.py                 (трек выбирается кнопкой)
    python bassok_gui.py "C:\\music\\track.mp3"

Нужно: pip install numpy scipy pedalboard sounddevice
Сборка в exe: build_exe.bat
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
import math
from fractions import Fraction
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import sounddevice as sd
from scipy.signal import butter, correlate, istft, resample_poly, sosfilt, sosfiltfilt, stft, welch
from pedalboard import (LowShelfFilter, PeakFilter, HighShelfFilter, HighpassFilter,
                        Compressor, Limiter, LowpassFilter, PitchShift, Reverb, Bitcrush)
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
    hpf=20, eq_low=0, eq_mid=0, eq_pres=0, eq_air=0,
    width=100, mono_bass=20, reverb=0, reverb_room=40, reverb_damp=50,
    bitcrush=16, gate=0, gate_hz=8,
)
PRESET_KEYS = list(CLEAN)  # что сохраняется в пресетах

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
    # ---- жанры ----
    "Hardstyle": dict(boost=13, bass_freq=55, peak=5, peak_q=1.2, sub=70, sub_freq=48,
                      sub_sat=45, mode="hard", drive=14, dist_band=600, passes=2,
                      comp_on=True, comp_thr=-20, comp_ratio=6, hpf=30, eq_pres=3, eq_air=2,
                      mono_bass=120, width=115, reverb=8, reverb_room=35, ceiling=-6),
    "Rawstyle": dict(boost=15, bass_freq=52, peak=6, sub=75, sub_freq=45, sub_sat=60,
                     mode="hard", drive=20, dist_band=900, passes=3, comp_on=True,
                     comp_thr=-22, comp_ratio=8, hpf=30, eq_low=-2, eq_pres=4, eq_air=1,
                     mono_bass=120, width=110, ceiling=-8),
    "Hardtekk": dict(boost=12, bass_freq=68, peak=4, sub=50, sub_freq=55, sub_sat=40,
                     mode="hard", drive=12, dist_band=500, passes=2, comp_on=True,
                     comp_ratio=5, hpf=35, eq_low=-1, eq_pres=3, eq_air=1, mono_bass=100,
                     reverb=6, reverb_room=30, ceiling=-6),
    "Glitchcore": dict(speed=125, boost=8, bass_freq=70, sub=25, sub_sat=20, mode="fold",
                       drive=10, dist_band=2000, comp_on=True, comp_ratio=6, bitcrush=10,
                       gate=35, gate_hz=10, eq_pres=3, eq_air=4, width=135, reverb=12,
                       reverb_room=45, ceiling=-6),
    "Phonk": dict(boost=14, bass_freq=58, peak=5, sub=65, sub_freq=45, sub_sat=55,
                  drive=10, dist_band=450, passes=2, comp_on=True, comp_ratio=5, lp=14000,
                  hpf=28, bitcrush=14, mono_bass=110, reverb=10, reverb_room=50, ceiling=-6),
    "Trap 808": dict(boost=12, bass_freq=50, peak=6, peak_q=1.4, sub=70, sub_freq=42,
                     sub_sat=25, drive=4, dist_band=250, comp_on=True, hpf=25, eq_low=-2,
                     eq_pres=2, mono_bass=120, ceiling=-5),
    "Nightcore": dict(speed=120, boost=5, bass_freq=75, comp_on=True, comp_ratio=2.5,
                      eq_pres=2, eq_air=3, width=115, reverb=5),
    "Slowed + Reverb": dict(speed=85, boost=7, bass_freq=70, sub=30, lp=11000, comp_on=True,
                            comp_ratio=2.5, eq_air=-3, width=120, reverb=32, reverb_room=70,
                            reverb_damp=55, ceiling=-4),
}

# ---------- цвета и шрифты (две темы: светлая и тёмная) ----------
LIGHT = dict(
    BG="#FFFFFF", CARD="#F6F7FB", SURFACE="#EBEDF6", BTN_HOVER="#DDE0EE", TITLE="#F1F2F8",
    TEXT="#1B1F2A", MUTED="#8A90A2", ACC="#6C5CE7", ACC_HOVER="#5847D6",
    LINE="#E4E7F0", ACC_OFF="#C9CDE6", CLOSE="#E5484D",
)
DARK = dict(
    BG="#0E0F14", CARD="#151720", SURFACE="#1E212D", BTN_HOVER="#2A2E3F", TITLE="#0A0B0F",
    TEXT="#E9EBF3", MUTED="#80869A", ACC="#8B7CFF", ACC_HOVER="#A599FF",
    LINE="#262A38", ACC_OFF="#34365A", CLOSE="#E5484D",
)
THEMES = {"light": LIGHT, "dark": DARK}
FONT = "Segoe UI"

# значок: четырёхлучевая звезда на тёмной плитке (PNG, зашит прямо в код)
ICON_B64 = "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"
ICON_SMALL_B64 = "iVBORw0KGgoAAAANSUhEUgAAABQAAAAUCAYAAACNiR0NAAADjElEQVR42m2U3WtbdRjHz22b5OS85SRp3po0SZO2NO26zLXO4SxOLKzrnEXnS8dAmW83GXqxi92Jgh2IIsvOkImdblMYgg4FpZfe+Ae44V+gIAbnpN59fb7POWla2gNfznN+OeeT590woivrT/ppr9Hx3fGu79YD360FKcqpqjxnLPDsisq1y6Gs0a6o49ll39h5ZVLNRYH0Uk4N8jHk41D2QK5dEZUhADh9JUuwk0VRoedYpcVtz/aFiR2e1SFe692T5+0/4btyFxBsswDLzBPqGwxzN6yqdghqIpOaQrmwIJpHxptCOjo7NPsM2rMr+h69tMyc3PMdgznb6Rnh9CjtTWDEn0FxZB6nli6qitl55NJzeOTAc7h1/Z7oV8y1Tmr4yUSO0K7BAgxg1Qg2KbBZlEYeRaNyEp988IuK9mjuKBYOruHGtfvYCHYCR6jAYDUHodYjzwg7gvHyMp5f+RA/fvOfijbPyvljODz3Etozq+JAQ0NOJrJUYLA1mNzQuwayfkvCXJAPT+D40Uv46vqfuHt7S0WbZ3X5rSjeZ1MtqXyVBYEZz8BUIHvMDnPHZBeyhxW2fPx9bFz5A3c+/xd3NiKJzbMTT76HWmlJ8+nZtQEwnhkAmTtN+Ow5vPPmD/ji6gPcvPYQtz99iM27WyraPONvb7/xPdqtlzXflrSNGU9TgcEJYNMSON1cxutnb6K7/js++/iBauPKP/h5c0tFu3/Od86v3cBE7SkFJmJpJBTIUbLKWhSGXModwYHJNVx4bRNX1/9W9SH95wvnf0KreUYiasvkVLXCiVhK5AeGeBew7PSSVc6mprVdmmOncXb1Fj56t7dLa89+qZUmzLProXcSbnzYQzyWIrAccCYJ9aRiaXdCoDNa6UblFF594TusX/pL9cqZb7VghKUcaRezJHnLEoTYsEuoAK3RgH3EmWQe261zkugpCX9aKz5ZW8XFt35TTVRPC+ygwMb3wGJDjgDdwBDPurItdHNUCo/hxZWvpbFb2g6+eJvPHMLSsct4+vHLCmOYtlncAxsesml3CexwW/ShrrSQHa0lJzmq4LHiE6iIXGssapHMHtjwkMXnDnPoc59xW/QVzWU08PlomxSjaqb3hcm9J+fhonWs4qKAeiEk2+/6SNqwYZ8JiNXcDyZni7u2tkB98aYj0C63BgfdTGQCjhMngE3LPmNrsJosAHPGMLc9k+t/tG9HCJtyq7sAAAAASUVORK5CYII="
THEME_FILE = Path.home() / ".bass-ok-theme"


PRESETS_FILE = Path.home() / ".bass-ok-presets.json"
CUSTOM_PREFIX = "★ "


def load_custom_presets():
    try:
        data = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001
        return {}


def save_custom_presets(presets):
    try:
        PRESETS_FILE.write_text(json.dumps(presets, ensure_ascii=False, indent=1),
                                encoding="utf-8")
        return True
    except Exception:  # noqa: BLE001
        return False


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
        self.hpf = HighpassFilter(cutoff_frequency_hz=20)
        self.eq_low = PeakFilter(cutoff_frequency_hz=250, gain_db=0, q=0.9)
        self.eq_mid = PeakFilter(cutoff_frequency_hz=1000, gain_db=0, q=0.9)
        self.eq_pres = PeakFilter(cutoff_frequency_hz=3500, gain_db=0, q=0.9)
        self.eq_air = HighShelfFilter(cutoff_frequency_hz=8000, gain_db=0, q=0.7)
        self.last_hpf = None
        self.pitch = PitchShift(semitones=0.0)
        self.last_semi = None
        self.crush = Bitcrush(bit_depth=16)
        self.last_bits = None
        self.gphase = 0.0
        self.last_tone = None
        self.reverb = Reverb(room_size=0.4, damping=0.5, wet_level=0.0, dry_level=1.0, width=1.0)
        self.last_rev = None
        self.side_sos = None
        self.side_zi = None
        self.last_mb = None
        self.stages = [Stage(sr, ch) for _ in range(MAX_PASSES)]
        self.lp = LowpassFilter(cutoff_frequency_hz=20000)
        self.limiter = Limiter(threshold_db=-3.0, release_ms=50.0)
        self.phase = 0.0
        self.last_lp = None
        self.last_ceiling = None

    def _stereo(self, x, p):
        """Ширина стерео (mid/side) и моно-бас: боковой сигнал ниже заданной частоты убирается."""
        if x.shape[0] != 2:
            return x
        w = p["width"] / 100.0
        mb = p["mono_bass"]
        if abs(w - 1.0) < 0.01 and mb <= 21:
            return x
        mid = (x[0] + x[1]) * 0.5
        side = (x[0] - x[1]) * 0.5
        if mb > 21:
            if mb != self.last_mb:
                self.side_sos = butter(4, min(mb, self.sr * 0.45), "high",
                                       fs=self.sr, output="sos")
                if self.side_zi is None:
                    self.side_zi = np.zeros((self.side_sos.shape[0], 2))
                self.last_mb = mb
            side, self.side_zi = sosfilt(self.side_sos, side, zi=self.side_zi)
        side = side * w
        return np.stack([mid + side, mid - side]).astype(np.float32)

    def process(self, block, env, p):
        sr = self.sr
        x = np.ascontiguousarray(block * self.in_scale, dtype=np.float32)
        speed = p.get("speed", 100) / 100.0
        if p.get("keep_pitch") and abs(speed - 1.0) > 0.01:
            semis = -12.0 * math.log2(speed)  # скорость меняет тон, возвращаем его обратно
            if semis != self.last_semi:
                self.pitch.semitones = semis
                self.last_semi = semis
            x = np.ascontiguousarray(self.pitch(x, sr, reset=False), dtype=np.float32)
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

        # глитч: биткраш и «рубка» звука гейтом
        if p["bitcrush"] < 15.5:
            if p["bitcrush"] != self.last_bits:
                self.crush.bit_depth = p["bitcrush"]
                self.last_bits = p["bitcrush"]
            x = np.ascontiguousarray(self.crush(x, sr, reset=False), dtype=np.float32)
        if p["gate"] > 0.5:
            ph = self.gphase + 2 * np.pi * p["gate_hz"] / sr * np.arange(1, n + 1)
            self.gphase = float(ph[-1] % (2 * np.pi))
            opened = 0.5 * (1 + np.tanh(6 * np.sin(ph)))
            x = (x * (1 - p["gate"] / 100.0 * (1 - opened))[None, :]).astype(np.float32)

        # тембр: срез инфразвука и четыре полосы эквалайзера
        if p["hpf"] > 21:
            if p["hpf"] != self.last_hpf:
                self.hpf.cutoff_frequency_hz = p["hpf"]
                self.last_hpf = p["hpf"]
            x = self.hpf(x, sr, reset=False)
        tone = (p["eq_low"], p["eq_mid"], p["eq_pres"], p["eq_air"])
        if tone != self.last_tone:
            self.eq_low.gain_db, self.eq_mid.gain_db = tone[0], tone[1]
            self.eq_pres.gain_db, self.eq_air.gain_db = tone[2], tone[3]
            self.last_tone = tone
        if any(abs(g) > 0.05 for g in tone):
            for plug in (self.eq_low, self.eq_mid, self.eq_pres, self.eq_air):
                x = plug(x, sr, reset=False)

        if p["lp"] < 19000:
            if p["lp"] != self.last_lp:
                self.lp.cutoff_frequency_hz = p["lp"]
                self.last_lp = p["lp"]
            x = self.lp(x, sr, reset=False)

        # стерео: ширина и моно-бас
        x = self._stereo(x, p)

        # реверберация
        if p["reverb"] > 0.5:
            key = (p["reverb_room"], p["reverb_damp"], p["reverb"])
            if key != self.last_rev:
                self.reverb.room_size = p["reverb_room"] / 100.0
                self.reverb.damping = p["reverb_damp"] / 100.0
                self.reverb.wet_level = p["reverb"] / 100.0 * 0.5
                self.last_rev = key
            x = self.reverb(np.ascontiguousarray(x, dtype=np.float32), sr, reset=False)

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


MATCH_BANDS = {
    "bass": (30, 140), "low": (160, 400), "mid": (600, 1800),
    "pres": (2500, 5000), "air": (6000, 16000),
}


def _band_levels(audio, sr):
    """Средний уровень (дБ) по полосам и кусок трека (минута из середины)."""
    n = audio.shape[1]
    seg = audio[:2, max(0, n // 2 - sr * 30): n // 2 + sr * 30]
    mono = seg.mean(axis=0).astype(np.float64)
    f, pxx = welch(mono, fs=sr, nperseg=8192)
    levels = {}
    for name, (a, b) in MATCH_BANDS.items():
        m = (f >= a) & (f <= min(b, sr * 0.45))
        levels[name] = 10 * np.log10(float(pxx[m].mean()) + 1e-20)
    return levels, seg


def _side_ratio(seg):
    if seg.shape[0] < 2:
        return None
    mid = (seg[0].astype(np.float64) + seg[1]) / 2
    side = (seg[0].astype(np.float64) - seg[1]) / 2
    pm, ps = float(np.mean(mid ** 2)), float(np.mean(side ** 2))
    return math.sqrt(ps / pm) if pm > 1e-12 else None


def match_settings(ref, ref_sr, tgt, tgt_sr, strength=1.0):
    """Подбирает бас, тембр и ширину стерео так, чтобы звучание трека tgt стало похоже на ref.
    Общая громкость не учитывается: сравнивается только баланс частот."""
    lr, rseg = _band_levels(ref, ref_sr)
    lt, tseg = _band_levels(tgt, tgt_sr)
    diff = {k: lr[k] - lt[k] for k in MATCH_BANDS}
    anchor = (diff["low"] + diff["mid"] + diff["pres"]) / 3  # общий уровень не важен
    g = {k: (diff[k] - anchor) * strength for k in diff}
    out = dict(
        boost=float(np.clip(g["bass"], -12, 30)),
        eq_low=float(np.clip(g["low"], -12, 12)),
        eq_mid=float(np.clip(g["mid"], -12, 12)),
        eq_pres=float(np.clip(g["pres"], -12, 12)),
        eq_air=float(np.clip(g["air"], -12, 12)),
    )
    rr, rt = _side_ratio(rseg), _side_ratio(tseg)
    if rr is not None and rt is not None and rt > 0.02:
        out["width"] = float(np.clip(100 * (1 + (rr / rt - 1) * strength), 0, 200))
    return {k: round(v, 1) + 0.0 for k, v in out.items()}  # +0.0 убирает «-0.0»


def _voice_chunk(seg, sr, nper=4096, hop=1024):
    """Голос в куске трека: то, что в стерео стоит по центру (одинаково громко и в фазе)."""
    kw = dict(fs=sr, window="hann", nperseg=nper, noverlap=nper - hop)
    f, _, left = stft(seg[0], boundary="zeros", padded=True, **kw)
    _, _, right = stft(seg[1], boundary="zeros", padded=True, **kw)
    al, ar = np.abs(left), np.abs(right)
    sim = np.minimum(al, ar) / (np.maximum(al, ar) + 1e-9)           # одинаковая громкость
    phase = np.real(left * np.conj(right)) / (al * ar + 1e-9)        # одинаковая фаза
    centre = np.clip(sim * np.clip(phase, 0, 1), 0, 1) ** 2
    top = max(sr / 2, 14001.0)
    w = np.interp(f, [0, 100, 220, 8000, 14000, top], [0, 0, 1, 1, 0.35, 0.1])  # без баса и кика
    _, v = istft(centre * w[:, None] * (left + right) / 2, boundary=True, **kw)
    out = np.zeros(seg.shape[1], np.float32)
    m = min(len(v), len(out))
    out[:m] = v[:m]
    return out


def separate_voice(audio, sr, progress=None):
    """Грубое разделение по панораме. Возвращает (музыка[2, N], голос[1, N]);
    музыка + голос в сумме точно равны исходному треку."""
    n = audio.shape[1]
    chunk, pad = sr * 15, 8192
    voice = np.zeros(n, np.float32)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        a0, a1 = max(0, start - pad), min(n, end + pad)
        v = _voice_chunk(audio[:2, a0:a1].astype(np.float32), sr)
        voice[start:end] = v[start - a0: start - a0 + (end - start)]
        if progress:
            progress(end / n)
    music = (audio[:2] - voice[None, :]).astype(np.float32)
    return music, voice[None, :]


SEP_MODES = {
    "ИИ: быстрый (MDX-Net, намного точнее)": "ai_fast",
    "ИИ: лучший (BS-Roformer, дольше)": "ai_best",
    "По стерео (встроено, грубо)": "stereo",
}
AI_MODELS = {
    "ai_fast": "UVR-MDX-NET-Inst_HQ_3.onnx",
    "ai_best": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
}
AI_INSTALL_HINT = (
    "Для ИИ-режима нужен пакет audio-separator. Открой командную строку (cmd) и выполни:\n\n"
    'py -m pip install "audio-separator[cpu]"\n\n'
    "Потом повтори. Первый запуск скачает модель, нужен интернет. "
    "Пока можно выбрать способ «По стерео».")

# Скрипт запускается отдельным процессом Python: тяжёлая нейросеть не мешает звуку в окне,
# и это работает даже из собранного exe (если на ПК есть Python с пакетом audio-separator).
AI_SCRIPT = r"""
import sys, json
from audio_separator.separator import Separator
src, out_dir, model, model_dir, sr = sys.argv[1:6]
sep = Separator(output_dir=out_dir, output_format="WAV", model_file_dir=model_dir,
                sample_rate=int(sr))
sep.load_model(model_filename=model)
files = sep.separate(src)
print("BASSOK_RESULT " + json.dumps(files))
"""


def find_python():
    """Какой Python запускать для ИИ-разделения."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    for name in ("py", "python3", "python"):  # «py» первым: «python» в Windows может быть заглушкой
        path = shutil.which(name)
        if path:
            return path
    return None


def fit_audio(a, sr_from, sr_to, n, channels=2):
    """Приводит дорожку к частоте, длине и числу каналов основного трека."""
    a = np.asarray(a, dtype=np.float32)
    if a.shape[0] == 1 and channels == 2:
        a = np.vstack([a, a])
    elif a.shape[0] >= 2 and channels == 1:
        a = a[:2].mean(axis=0, keepdims=True)
    a = a[:channels]
    if sr_from != sr_to:
        fr = Fraction(sr_to, sr_from).limit_denominator(1000)
        a = resample_poly(a, fr.numerator, fr.denominator, axis=1).astype(np.float32)
    if a.shape[1] >= n:
        a = a[:, :n]
    else:
        a = np.pad(a, ((0, 0), (0, n - a.shape[1])))
    return np.ascontiguousarray(a)


def run_ai_separation(audio, sr, model, python_cmd, work_dir, script=AI_SCRIPT,
                      write=None, read=None):
    """Разделение нейросетью. Возвращает (музыка, голос) той же длины, что и трек."""
    write = write or write_audio
    read = read or decode
    work = Path(work_dir)
    src, out_dir = work / "input.wav", work / "out"
    out_dir.mkdir(exist_ok=True)
    stereo = audio if audio.shape[0] == 2 else np.vstack([audio[:1], audio[:1]])
    write(str(src), sr, np.ascontiguousarray(stereo, dtype=np.float32))
    model_dir = Path.home() / ".bass-ok-models"
    model_dir.mkdir(exist_ok=True)
    cmd = [python_cmd, "-c", script, str(src), str(out_dir), model, str(model_dir), str(sr)]
    try:
        proc = subprocess.run(cmd, cwd=str(work), capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as e:
        raise RuntimeError(f"Не удалось запустить Python: {e}")
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        if "No module named 'audio_separator'" in err or 'No module named "audio_separator"' in err:
            raise RuntimeError(AI_INSTALL_HINT)
        raise RuntimeError("ИИ-разделение не удалось:\n" + err[-600:])
    files = []
    for line in (proc.stdout or "").splitlines():
        if line.startswith("BASSOK_RESULT "):
            files = json.loads(line[len("BASSOK_RESULT "):])
    paths = []
    for f in files:
        p = Path(f)
        for cand in (p, work / p, out_dir / p.name, work / p.name):
            if cand.is_file():
                paths.append(cand)
                break
    if not paths:  # запасной вариант: просто смотрим, что появилось в папках
        paths = [p for p in sorted(list(out_dir.glob("*.wav")) + list(work.glob("*.wav")))
                 if p.name != "input.wav"]
    vocals = next((p for p in paths if "(vocals)" in p.name.lower()), None)
    inst = next((p for p in paths if "(instrumental)" in p.name.lower()), None)
    if inst is None:
        inst = next((p for p in paths if p != vocals), None)
    if vocals is None or inst is None:
        raise RuntimeError("ИИ не вернул ожидаемые файлы (голос и музыка).")
    n, ch = audio.shape[1], audio.shape[0]
    v, v_sr, _ = read(str(vocals))
    m, m_sr, _ = read(str(inst))
    return fit_audio(m, m_sr, sr, n, ch), fit_audio(v, v_sr, sr, n, ch)


def export_source(audio, env, stems, lo, hi, voice, music):
    """Что сохранять: смесь голоса и музыки (если трек разделён) и только выбранный кусок."""
    src = audio
    if stems is not None and (voice != 1.0 or music != 1.0):
        src = (stems[0] * music + stems[1] * voice).astype(np.float32)
    return np.ascontiguousarray(src[:, lo:hi]), np.ascontiguousarray(env[lo:hi])


def apply_fades(res, sr, fade_in, fade_out):
    n = res.shape[1]
    a, b = min(int(fade_in * sr), n), min(int(fade_out * sr), n)
    if a > 0:
        res[:, :a] *= np.linspace(0, 1, a, dtype=np.float32)
    if b > 0:
        res[:, n - b:] *= np.linspace(1, 0, b, dtype=np.float32)
    return res


def fmt_clock(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def write_audio(out, sr, audio):
    """Пишет файл. Для mp3 сначала пробует высокое качество VBR V0, иначе настройки по умолчанию."""
    ch = audio.shape[0]
    if str(out).lower().endswith(".mp3"):
        try:
            with AudioFile(str(out), "w", sr, ch, quality="V0") as f:
                f.write(audio)
            return
        except Exception:  # noqa: BLE001
            pass
    with AudioFile(str(out), "w", sr, ch) as f:
        f.write(audio)


def render(audio, env, sr, in_scale, p, normalize):
    """Обработка всего трека той же цепочкой (для сохранения)."""
    p = dict(p)
    p["ab"] = False
    speed = p.get("speed", 100) / 100.0
    if abs(speed - 1.0) > 1e-3:  # скорость: качественный ресемплинг всего трека
        fr = Fraction(speed).limit_denominator(200)
        audio = resample_poly(audio, fr.denominator, fr.numerator, axis=1).astype(np.float32)
        env = np.clip(resample_poly(env, fr.denominator, fr.numerator), 0, 1).astype(np.float32)
    eng = Engine(sr, audio.shape[0], in_scale)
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


# ======================= микс из нескольких треков =======================
def audio_duration(path):
    """Длина файла в секундах (или None, если не удалось узнать)."""
    try:
        if sf is not None:
            return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001
        pass
    try:
        with AudioFile(str(path)) as f:
            return f.frames / f.samplerate
    except Exception:  # noqa: BLE001
        return None


def fmt_hms(sec):
    sec = int(round(sec))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def load_for_mix(path):
    audio, sr, in_scale, env, _decoder, _lag = load_track(path)
    return audio, sr, in_scale, env


class MixWriter:
    """Пишет микс кусками, чтобы часовой трек не лежал целиком в памяти."""

    def __init__(self, out, sr):
        self.f = None
        if str(out).lower().endswith(".mp3"):
            try:
                self.f = AudioFile(str(out), "w", sr, 2, quality="V0")
            except Exception:  # noqa: BLE001
                self.f = None
        if self.f is None:
            self.f = AudioFile(str(out), "w", sr, 2)

    def write(self, a):
        if a.shape[1]:
            self.f.write(np.ascontiguousarray(a, dtype=np.float32))

    def close(self):
        self.f.close()


def _to_stereo(a):
    return np.vstack([a, a]) if a.shape[0] == 1 else a[:2]


def trim_edges(a, thresh=0.003):
    """Убирает тишину в начале и в конце (порог около -50 дБ)."""
    idx = np.flatnonzero(np.max(np.abs(a), axis=0) > thresh)
    return a if idx.size == 0 else a[:, idx[0]: idx[-1] + 1]


def level_track(a, target_db=-16.0):
    """Подгоняет среднюю громкость трека к общей (не более чем на +-12 дБ)."""
    rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return a
    return a * float(np.clip(db(target_db) / rms, 0.25, 4.0))


def soft_limit(a, sr):
    try:
        a = np.ascontiguousarray(Limiter(threshold_db=-1.0, release_ms=100.0)(a, sr),
                                 dtype=np.float32)
    except Exception:  # noqa: BLE001
        pass
    return np.clip(a, -0.99, 0.99)


def build_mix(paths, open_writer, loader, p, opts, progress=None, fx=None):
    """Склеивает треки в один микс с плавными переходами. Возвращает длину микса в секундах.
    opts: xfade (сек), level (выровнять громкость), trim (обрезать тишину), fx (обработка)."""
    fx = fx or render
    writer = sr_out = None
    tail = None
    nf = written = 0

    def emit(a):
        nonlocal written
        writer.write(a)
        written += a.shape[1]

    try:
        for i, path in enumerate(paths):
            name = Path(path).name
            if progress:
                progress(i, len(paths), "загрузка")
            try:
                audio, sr, in_scale, env = loader(path)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"Не удалось прочитать «{name}»: {e}")
            if opts.get("fx"):
                if progress:
                    progress(i, len(paths), "обработка")
                audio = fx(audio, env, sr, in_scale, p, False)
            audio = _to_stereo(np.asarray(audio, dtype=np.float32))
            if sr_out is None:
                sr_out = sr
                writer = open_writer(sr_out)
                nf = int(round(max(0.0, opts.get("xfade", 0)) * sr_out))
                tail = np.zeros((2, 0), np.float32)
            elif sr != sr_out:
                fr = Fraction(sr_out, sr).limit_denominator(1000)
                audio = resample_poly(audio, fr.numerator, fr.denominator,
                                      axis=1).astype(np.float32)
            if opts.get("trim", True):
                audio = trim_edges(audio)
            if audio.shape[1] < 2:
                continue  # пустой трек
            if opts.get("level", True):
                audio = level_track(audio)
            audio = soft_limit(audio, sr_out)

            t = tail.shape[1]
            if t:  # переход: конец прошлого трека плавно уходит, начало этого плавно приходит
                m = min(t, audio.shape[1] // 2)
                if t > m:
                    emit(tail[:, :t - m])
                    tail = tail[:, t - m:]
                ramp = np.linspace(0, 1, m, dtype=np.float32) * (np.pi / 2)
                emit(tail * np.cos(ramp) + audio[:, :m] * np.sin(ramp))
                rest = audio[:, m:]
            else:
                rest = audio
            keep = min(nf, rest.shape[1])  # хвост для перехода в следующий трек
            emit(rest[:, :rest.shape[1] - keep])
            tail = rest[:, rest.shape[1] - keep:]
        if tail is not None:
            emit(tail)
    finally:
        if writer is not None:
            writer.close()
    return written / sr_out if sr_out else 0.0


# ======================= оформление =======================
def apply_theme(root, pal):
    BG, CARD, SURFACE, HOVER = pal["BG"], pal["CARD"], pal["SURFACE"], pal["BTN_HOVER"]
    TEXT, MUTED, ACC, ACC_HOVER = pal["TEXT"], pal["MUTED"], pal["ACC"], pal["ACC_HOVER"]
    LINE, ACC_OFF = pal["LINE"], pal["ACC_OFF"]

    root.configure(bg=BG)
    st = ttk.Style(root)
    st.theme_use("clam")

    st.configure(".", background=BG, foreground=TEXT, font=(FONT, 10), bordercolor=LINE,
                 lightcolor=BG, darkcolor=BG, focuscolor=BG, troughcolor=LINE)
    st.configure("TFrame", background=BG)
    st.configure("Card.TFrame", background=CARD)
    st.configure("TLabel", background=BG, foreground=TEXT)
    st.configure("Card.TLabel", background=CARD, foreground=TEXT)
    st.configure("Title.TLabel", font=(FONT, 18, "bold"), foreground=TEXT)
    st.configure("Muted.TLabel", foreground=MUTED)
    st.configure("Card.Muted.TLabel", background=CARD, foreground=MUTED)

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
           background=[("disabled", SURFACE), ("active", HOVER)],
           bordercolor=[("disabled", SURFACE), ("active", HOVER)],
           lightcolor=[("disabled", SURFACE), ("active", HOVER)],
           darkcolor=[("disabled", SURFACE), ("active", HOVER)],
           foreground=[("disabled", MUTED)])

    # кнопки-вкладки
    for name, bgc, fgc, fnt in (("Tab.TButton", BG, MUTED, (FONT, 10)),
                                ("TabOn.TButton", SURFACE, ACC, (FONT, 10, "bold"))):
        st.configure(name, background=bgc, foreground=fgc, bordercolor=bgc, lightcolor=bgc,
                     darkcolor=bgc, borderwidth=0, relief="flat", padding=(8, 7), font=fnt,
                     focuscolor=bgc)
    st.map("Tab.TButton", background=[("active", HOVER)], foreground=[("active", TEXT)],
           bordercolor=[("active", HOVER)], lightcolor=[("active", HOVER)],
           darkcolor=[("active", HOVER)])
    st.map("TabOn.TButton", background=[("active", SURFACE)], foreground=[("active", ACC)],
           bordercolor=[("active", SURFACE)], lightcolor=[("active", SURFACE)],
           darkcolor=[("active", SURFACE)])

    # ползунки: одинаковая тонкая рамка, чтобы не было светлых и тёмных краёв
    for name, edge in (("Horizontal.TScale", BG), ("Card.Horizontal.TScale", CARD)):
        st.configure(name, background=ACC, troughcolor=LINE, bordercolor=edge,
                     lightcolor=LINE, darkcolor=LINE, sliderlength=18)
        st.map(name, background=[("active", ACC_HOVER)])

    # вкладки
    st.configure("TNotebook", background=BG, borderwidth=0, bordercolor=BG,
                 lightcolor=BG, darkcolor=BG, tabmargins=(0, 0, 0, 8))
    st.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(12, 8),
                 borderwidth=0, bordercolor=BG, lightcolor=BG, darkcolor=BG,
                 font=(FONT, 10))
    st.map("TNotebook.Tab",
           foreground=[("selected", ACC), ("active", TEXT)],
           background=[("selected", BG), ("active", BG)],
           lightcolor=[("selected", BG)], bordercolor=[("selected", BG)],
           font=[("selected", (FONT, 10, "bold"))])

    # список треков (микс)
    st.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=TEXT,
                 bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE, borderwidth=0,
                 rowheight=26)
    st.map("Treeview", background=[("selected", ACC)], foreground=[("selected", "#FFFFFF")])
    st.configure("Treeview.Heading", background=CARD, foreground=MUTED, borderwidth=0,
                 relief="flat", bordercolor=CARD, lightcolor=CARD, darkcolor=CARD,
                 padding=(6, 4))
    st.map("Treeview.Heading", background=[("active", CARD)], foreground=[("active", TEXT)])

    # галочки
    for name, bgc in (("TCheckbutton", BG), ("Card.TCheckbutton", CARD)):
        st.configure(name, background=bgc, foreground=TEXT, focuscolor=bgc,
                     indicatorbackground=SURFACE, indicatorforeground=ACC,
                     upperbordercolor=LINE, lowerbordercolor=LINE,
                     indicatormargin=(1, 1, 6, 1))
        st.map(name, background=[("active", bgc)], foreground=[("active", ACC)],
               indicatorbackground=[("selected", ACC), ("active", HOVER)],
               indicatorforeground=[("selected", "#FFFFFF")],
               upperbordercolor=[("selected", ACC)], lowerbordercolor=[("selected", ACC)])

    # выпадающие списки и поля ввода
    st.configure("TCombobox", fieldbackground=SURFACE, background=SURFACE, foreground=TEXT,
                 bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE,
                 arrowcolor=MUTED, padding=6, selectbackground=SURFACE, selectforeground=TEXT)
    st.map("TCombobox",
           fieldbackground=[("readonly", SURFACE), ("active", HOVER)],
           background=[("readonly", SURFACE), ("active", HOVER)],
           foreground=[("readonly", TEXT)],
           bordercolor=[("focus", ACC)], arrowcolor=[("active", TEXT)],
           selectbackground=[("readonly", SURFACE)], selectforeground=[("readonly", TEXT)])
    st.configure("ComboboxPopdownFrame", background=SURFACE, bordercolor=LINE)
    st.configure("TEntry", fieldbackground=SURFACE, foreground=TEXT, bordercolor=LINE,
                 lightcolor=SURFACE, darkcolor=SURFACE, insertcolor=TEXT, padding=7,
                 selectbackground=ACC, selectforeground="#FFFFFF")
    st.map("TEntry", bordercolor=[("focus", ACC)])
    root.option_add("*TCombobox*Listbox.background", SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACC)
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
    root.option_add("*TCombobox*Listbox.borderWidth", 0)


# ======================= интерфейс =======================
class Ctrl:
    def __init__(self, get, set_):
        self.get = get
        self.set = set_


def build_tabs(parent, names, cols=4):
    """Вкладки кнопками в несколько рядов: помещаются всегда, ничего не обрезается.
    Возвращает (список страниц, функция показать(i))."""
    bar = ttk.Frame(parent)
    bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
    holder = ttk.Frame(parent)
    holder.grid(row=1, column=0, sticky="nsew")
    holder.columnconfigure(0, weight=1)
    pages, buttons = [], []

    def show(i):
        pages[i].tkraise()
        for j, b in enumerate(buttons):
            b.configure(style="TabOn.TButton" if j == i else "Tab.TButton")

    for i, name in enumerate(names):
        page = ttk.Frame(holder, style="Card.TFrame", padding=(18, 14))
        page.grid(row=0, column=0, sticky="nsew")  # все страницы в одной клетке, видна верхняя
        pages.append(page)
        btn = ttk.Button(bar, text=name, style="Tab.TButton", takefocus=False,
                         command=lambda i=i: show(i))
        btn.grid(row=i // cols, column=i % cols, sticky="ew", padx=2, pady=2)
        buttons.append(btn)
    for c in range(cols):
        bar.columnconfigure(c, weight=1, uniform="tab")
    show(0)
    return pages, show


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


def fmt_bits(v):
    return "выкл" if v >= 15.5 else f"{v:.1f} бит"


def fmt_hz_min(v):
    return "выкл" if v <= 21 else f"{v:.0f} Гц"


def fmt_hz_off(v):
    return "выкл" if v >= 19000 else f"{v:.0f} Гц"


class App:
    def __init__(self, root: tk.Tk, path=None, native=False):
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

        self.stems = None
        self._sep_running = False
        self._sep_note = ""
        self._sep_t0 = 0.0
        self.trim_lo = 0
        self.trim_hi = 0
        self.trim_ctrls = {}
        self._trim_busy = False
        self.pos = 0
        self.playing = False
        self.seeking = False
        self.loading = False
        self.error = None
        self.stream = None

        self.theme = load_theme()
        self.pal = THEMES[self.theme]
        self.native = native
        self.speed_from_preset = False
        apply_theme(root, self.pal)
        root.title("Bass-ok")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        try:  # значок-звезда для окна и панели задач
            self.icon_big = tk.PhotoImage(data=ICON_B64)
            self.icon_small = tk.PhotoImage(data=ICON_SMALL_B64)
            root.iconphoto(True, self.icon_big)
        except tk.TclError:
            self.icon_big = self.icon_small = None

        shell = tk.Frame(root, highlightthickness=1)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(0, weight=1)
        self.shell = shell
        if not native:
            self.build_titlebar(shell)
        top = ttk.Frame(shell, padding=(24, 18))
        top.grid(row=1, column=0, sticky="nsew")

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

        # пресеты (встроенные и свои)
        opts = ttk.Frame(top)
        opts.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        self.custom = load_custom_presets()
        self.preset_var = tk.StringVar(value="Лёгкий")
        cb = ttk.Combobox(opts, textvariable=self.preset_var, values=self.preset_names(),
                          state="readonly", width=24)
        cb.grid(row=0, column=0)
        self.preset_cb = cb
        self.combos.append(cb)
        cb.bind("<<ComboboxSelected>>", lambda e: self.apply_preset(self.preset_var.get()))
        ttk.Button(opts, text="Сохранить…", style="Soft.TButton",
                   command=self.save_preset).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(opts, text="Удалить", style="Soft.TButton",
                   command=self.delete_preset).grid(row=0, column=2, padx=(6, 0))

        vol = ttk.Frame(top)
        vol.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.make_check(vol, 0, "ab", "A/B: слушать оригинал", False)
        self.make_slider(vol, 1, "volume", "Громкость прослушивания", 0, 100, 40, "{:.0f}%")
        self.make_slider(vol, 2, "speed", "Скорость", 50, 200, 100, "{:.0f}%")
        self.make_check(vol, 3, "keep_pitch", "Сохранять высоту тона (экспериментально)", False)

        # вкладки с настройками
        tabs_box = ttk.Frame(top)
        tabs_box.grid(row=5, column=0, pady=(14, 8), sticky="ew")
        tabs_box.columnconfigure(0, weight=1)
        (t1, t2, t3, t4, t5, t7, t8, t9, t6), self.show_tab = build_tabs(
            tabs_box, ["Бас", "Дисторшн", "Тембр", "Эффекты", "Выход",
                       "Голос", "Обрезка", "Микс", "Подгонка"], cols=5)

        r = 0
        r = self.make_slider(t1, r, "boost", "Буст баса (low-shelf), дБ", -12, 40, 0, "{:.1f}")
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
        r = self.make_slider(t2, r, "passes", "Проходы (повтор дисторшна)", 1, MAX_PASSES, 1,
                             "{:.0f}", "int")
        self.make_check(t2, r, "comp_on", "Компрессор", False)
        r += 1
        r = self.make_slider(t2, r, "comp_thr", "Порог компрессора, дБ", -40, 0, -18, "{:.0f}")
        r = self.make_slider(t2, r, "comp_ratio", "Степень сжатия", 1, 20, 4, "{:.1f}")

        r = 0
        r = self.make_slider(t5, r, "lp", "Срез верхов (lowpass), Гц", 200, 20000, 20000,
                             fmt_hz_off, "log")
        r = self.make_slider(t5, r, "mix", "Обработка / оригинал, %", 0, 100, 100, "{:.0f}%")
        r = self.make_slider(t5, r, "limit_in", "Усиление перед лимитером, дБ", -12, 24, 0, "{:.1f}")
        r = self.make_slider(t5, r, "ceiling", "Потолок громкости, дБ", -24, -0.1, -3, "{:.1f}")

        r = 0
        r = self.make_slider(t3, r, "hpf", "Срез инфразвука (high-pass), Гц", 20, 300, 20,
                             fmt_hz_min, "log")
        r = self.make_slider(t3, r, "eq_low", "Низкая середина, 250 Гц", -12, 12, 0, "{:+.1f} дБ")
        r = self.make_slider(t3, r, "eq_mid", "Середина (вокал), 1 кГц", -12, 12, 0, "{:+.1f} дБ")
        r = self.make_slider(t3, r, "eq_pres", "Присутствие, 3.5 кГц", -12, 12, 0, "{:+.1f} дБ")
        r = self.make_slider(t3, r, "eq_air", "Верха и воздух, от 8 кГц", -12, 12, 0, "{:+.1f} дБ")

        r = 0
        r = self.make_slider(t4, r, "width", "Ширина стерео", 0, 200, 100, "{:.0f}%")
        r = self.make_slider(t4, r, "mono_bass", "Моно-бас ниже, Гц", 20, 300, 20,
                             fmt_hz_min, "log")
        r = self.make_slider(t4, r, "reverb", "Реверберация", 0, 100, 0, "{:.0f}%")
        r = self.make_slider(t4, r, "reverb_room", "Размер комнаты", 0, 100, 40, "{:.0f}%")
        r = self.make_slider(t4, r, "reverb_damp", "Глушение верхов в ревербе", 0, 100, 50,
                             "{:.0f}%")

        r = self.make_slider(t4, r, "bitcrush", "Биткраш (глубина звука)", 4, 16, 16, fmt_bits)
        r = self.make_slider(t4, r, "gate", "Рубка звука (гейт), глубина", 0, 100, 0, "{:.0f}%")
        r = self.make_slider(t4, r, "gate_hz", "Частота рубки, Гц", 1, 32, 8, "{:.1f}", "log")

        # --- голос и музыка ---
        ttk.Label(t7, style="Card.Muted.TLabel", wraplength=480, justify="left",
                  text="Делит трек на голос и музыку. «ИИ» работает через нейросеть и справляется "
                       "намного лучше, но нужен пакет audio-separator, интернет при первом запуске "
                       "и пара минут. «По стерео» встроен и работает сразу, но грубо: голос ищется "
                       "по центру панорамы.").grid(row=0, column=0, columnspan=3, sticky="w",
                                                    pady=(0, 8))
        self.make_combo(t7, 1, "sep_mode", "Способ разделения", SEP_MODES,
                        "ИИ: быстрый (MDX-Net, намного точнее)", width=36)
        self.sep_btn = ttk.Button(t7, text="Разделить на голос и музыку", style="Accent.TButton",
                                  command=self.separate_start)
        self.sep_btn.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 8))
        self.make_slider(t7, 3, "voice", "Голос", 0, 200, 100, "{:.0f}%")
        self.make_slider(t7, 4, "music", "Музыка", 0, 200, 100, "{:.0f}%")
        qb = ttk.Frame(t7, style="Card.TFrame")
        qb.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))
        for i, (txt, v, m) in enumerate((("Минус (без голоса)", 0, 100),
                                         ("Только голос", 100, 0), ("Сбросить", 100, 100))):
            ttk.Button(qb, text=txt, style="Soft.TButton",
                       command=lambda v=v, m=m: self.set_mix(v, m)).grid(
                row=0, column=i, padx=(0, 8))

        # --- обрезка ---
        ttk.Label(t8, style="Card.Muted.TLabel", wraplength=480, justify="left",
                  text="Выбери кусок трека: плеер будет крутить только его, и сохранится тоже "
                       "только он. Во время проигрывания можно нажать «Начало здесь» и "
                       "«Конец здесь» в нужные моменты.").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.make_trim_slider(t8, 1, "Начало", "start")
        self.make_trim_slider(t8, 2, "Конец", "end")
        tb = ttk.Frame(t8, style="Card.TFrame")
        tb.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 8))
        for i, (txt, cmd) in enumerate((("⇤  Начало здесь", lambda: self.trim_here("start")),
                                        ("Конец здесь  ⇥", lambda: self.trim_here("end")),
                                        ("Сбросить", self.trim_reset))):
            ttk.Button(tb, text=txt, style="Soft.TButton", command=cmd).grid(
                row=0, column=i, padx=(0, 8))
        self.make_slider(t8, 4, "fade_in", "Плавное начало при сохранении", 0, 10, 0, "{:.1f} с")
        self.make_slider(t8, 5, "fade_out", "Плавный конец при сохранении", 0, 10, 0, "{:.1f} с")

        # --- микс из нескольких треков ---
        self.mix_items = []
        self._mix_running = False
        self._mix_note = ""
        self._mix_t0 = 0.0
        self._mix_last_xf = None
        self.mix_tree = ttk.Treeview(t9, columns=("name", "dur"), show="headings", height=4,
                                     selectmode="browse")
        self.mix_tree.heading("name", text="Трек")
        self.mix_tree.heading("dur", text="Длина")
        self.mix_tree.column("name", width=420, anchor="w")
        self.mix_tree.column("dur", width=80, anchor="e")
        self.mix_tree.grid(row=0, column=0, columnspan=3, sticky="ew")
        self.mix_total = ttk.Label(t9, text="Треков нет", style="Card.Muted.TLabel")
        self.mix_total.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 6))
        mb = ttk.Frame(t9, style="Card.TFrame")
        mb.grid(row=2, column=0, columnspan=3, sticky="w")
        for i, (txt, cmd) in enumerate((("Добавить треки…", self.mix_add),
                                        ("Убрать", self.mix_remove),
                                        ("▲", lambda: self.mix_move(-1)),
                                        ("▼", lambda: self.mix_move(1)),
                                        ("Очистить", self.mix_clear))):
            ttk.Button(mb, text=txt, style="Soft.TButton", command=cmd).grid(
                row=0, column=i, padx=(0, 6))
        self.make_slider(t9, 3, "mix_xfade", "Плавный переход между треками", 0, 30, 8,
                         "{:.0f} с")
        chk = ttk.Frame(t9, style="Card.TFrame")
        chk.grid(row=4, column=0, columnspan=3, sticky="w")
        self.make_check(chk, 0, "mix_level", "Выровнять громкость", True, col=0)
        self.make_check(chk, 0, "mix_trim", "Обрезать тишину по краям", True, col=3, padx=(16, 0))
        self.make_check(chk, 1, "mix_fx", "Применить текущие настройки обработки к каждому треку",
                        False, col=0)
        self.mix_btn = ttk.Button(t9, text="Собрать микс…", style="Accent.TButton",
                                  command=self.mix_start)
        self.mix_btn.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))

        ttk.Label(t6, style="Card.Muted.TLabel", wraplength=480, justify="left",
                  text="Открой основной трек, потом выбери трек-образец: программа сравнит "
                       "баланс частот и ширину стерео и выставит бас, тембр и ширину под "
                       "образец. Громкость и дисторшн не копируются. После подгонки всё "
                       "можно подправить вручную.").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.make_slider(t6, 1, "match_strength", "Сила подгонки", 0, 100, 100, "{:.0f}%")
        self.match_btn = ttk.Button(t6, text="Взять звучание с трека…", style="Accent.TButton",
                                    command=self.match_reference)
        self.match_btn.grid(row=2, column=0, columnspan=3, sticky="w", pady=(10, 0))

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

        if not native:
            self.center_window()
            root.overrideredirect(True)
            root.after(80, self.fix_taskbar)

        if path:
            root.after(300, lambda: self.open_track(path))

    # ---------- построение элементов ----------
    @staticmethod
    def _is_card(parent):
        try:
            return str(parent.cget("style")) == "Card.TFrame"
        except tk.TclError:
            return False

    def make_slider(self, parent, row, key, label, lo, hi, default, fmt, kind="lin"):
        card = self._is_card(parent)
        var = tk.DoubleVar()
        lbl = ttk.Label(parent, width=10, anchor="e",
                        style="Card.Muted.TLabel" if card else "Muted.TLabel")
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
        ttk.Label(parent, text=label, width=36,
                  style="Card.TLabel" if card else "TLabel").grid(
            row=row, column=0, sticky="w", pady=4)
        scale = ttk.Scale(parent, from_=lo_s, to=hi_s, variable=var, length=240,
                          style="Card.Horizontal.TScale" if card else "Horizontal.TScale")
        scale.grid(row=row, column=1, padx=10)
        jump_scale(scale)
        lbl.grid(row=row, column=2, sticky="e")
        self.ctrls[key] = Ctrl(get, set_)
        set_(default)
        return row + 1

    def make_check(self, parent, row, key, label, default, col=0, padx=0):
        var = tk.BooleanVar(value=default)
        var.trace_add("write", lambda *_: self.sync())
        ttk.Checkbutton(parent, text=label, variable=var,
                        style="Card.TCheckbutton" if self._is_card(parent) else "TCheckbutton").grid(
            row=row, column=col, columnspan=3, sticky="w", pady=4, padx=padx)
        self.ctrls[key] = Ctrl(var.get, var.set)

    def make_combo(self, parent, row, key, label, mapping, default, width=22):
        var = tk.StringVar(value=default)
        var.trace_add("write", lambda *_: self.sync())
        ttk.Label(parent, text=label, width=36,
                  style="Card.TLabel" if self._is_card(parent) else "TLabel").grid(
            row=row, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(parent, textvariable=var, values=list(mapping), state="readonly",
                          width=width)
        cb.grid(row=row, column=1, sticky="w", padx=10)
        self.combos.append(cb)
        rev = {v: k for k, v in mapping.items()}
        self.ctrls[key] = Ctrl(lambda: mapping[var.get()], lambda v: var.set(rev[v]))

    # ---------- обрезка ----------
    def make_trim_slider(self, parent, row, label, which):
        var = tk.DoubleVar(value=0.0)
        lbl = ttk.Label(parent, width=10, anchor="e", style="Card.Muted.TLabel")
        ttk.Label(parent, text=label, width=36, style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=4)
        scale = ttk.Scale(parent, from_=0, to=1, variable=var, length=240,
                          style="Card.Horizontal.TScale")
        scale.grid(row=row, column=1, padx=10)
        jump_scale(scale)
        lbl.grid(row=row, column=2, sticky="e")
        self.trim_ctrls[which] = (var, scale, lbl)
        var.trace_add("write", lambda *_: self.on_trim_change(which))
        lbl.config(text=fmt_clock(0))

    def on_trim_change(self, which):
        var, _scale, lbl = self.trim_ctrls[which]
        t = var.get()
        lbl.config(text=fmt_clock(t))
        if self._trim_busy or self.audio is None:
            return
        sr, gap = self.sr, BLOCK * 4  # кусок не короче нескольких блоков
        self._trim_busy = True
        try:
            if which == "start":
                lo = max(0, min(int(round(t * sr)), self.trim_hi - gap))
                self.trim_lo = lo
                if abs(lo / sr - t) > 1e-6:
                    var.set(lo / sr)
                if self.pos < lo:
                    self.pos = float(lo)
            else:
                hi = min(self.total, max(int(round(t * sr)), self.trim_lo + gap))
                self.trim_hi = hi
                if abs(hi / sr - t) > 1e-6:
                    var.set(hi / sr)
        finally:
            self._trim_busy = False

    def trim_here(self, which):
        if self.audio is None:
            self.show_info("Сначала открой трек кнопкой «Открыть трек…».")
            return
        self.trim_ctrls[which][0].set(min(self.pos, self.total) / self.sr)

    def trim_reset(self):
        if self.audio is None:
            return
        self.trim_ctrls["start"][0].set(0.0)
        self.trim_ctrls["end"][0].set(self.total / self.sr)

    # ---------- голос и музыка ----------
    def set_mix(self, voice, music):
        if self.stems is None:
            self.status.set("Сначала нажми «Разделить на голос и музыку».")
            return
        self.ctrls["voice"].set(voice)
        self.ctrls["music"].set(music)

    def separate_start(self):
        if self.audio is None:
            self.show_info("Сначала открой трек кнопкой «Открыть трек…».")
            return
        if self._sep_running:
            return
        mode = self.ctrls["sep_mode"].get()
        audio, sr = self.audio, self.sr
        if mode == "stereo":
            if audio.shape[0] < 2:
                self.show_info("Трек моно: по положению в стерео голос отделить нельзя. "
                               "Выбери способ «ИИ».")
                return

            def job():
                def progress(frac):
                    self._sep_note = f"Разделение по стерео: {int(frac * 100)}%"
                self._sep_note = "Разделение по стерео: 0%"
                return separate_voice(audio, sr, progress)
        else:
            python_cmd = find_python()
            if python_cmd is None:
                self.show_info("Не найден Python: для ИИ-режима он нужен. Поставь Python с "
                               "python.org (с галочкой Add to PATH) и пакет audio-separator.")
                return
            model = AI_MODELS[mode]

            def job():
                self._sep_note = ("ИИ разделяет трек (при первом запуске скачивается модель, "
                                  "это может занять несколько минут)")
                with tempfile.TemporaryDirectory(prefix="bassok_") as tmp:
                    return run_ai_separation(audio, sr, model, python_cmd, tmp)

        self._sep_running = True
        self._sep_t0 = time.time()
        self.sep_btn.config(state="disabled")
        self._sep_tick()

        def work():
            try:
                stems = job()
                self.root.after(0, lambda: self.separate_done(audio, stems))
            except Exception as e:  # noqa: BLE001
                self.root.after(0, lambda: self.separate_failed(e))

        threading.Thread(target=work, daemon=True).start()

    def _sep_tick(self):
        if not self._sep_running:
            return
        el = int(time.time() - self._sep_t0)
        self.status.set(f"{self._sep_note}… {el // 60}:{el % 60:02d}")
        self.root.after(500, self._sep_tick)

    def separate_done(self, audio, stems):
        self._sep_running = False
        self.sep_btn.config(state="normal")
        if audio is not self.audio:  # трек успели сменить
            return
        self.stems = stems
        self.status.set("Готово. Двигай «Голос» и «Музыка» или нажми «Минус (без голоса)».")

    def separate_failed(self, err):
        self._sep_running = False
        self.sep_btn.config(state="normal")
        self.status.set("Не удалось разделить трек")
        self.show_error(str(err))

    # ---------- собственная полоса окна ----------
    def build_titlebar(self, shell):
        bar = tk.Frame(shell, height=34)
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_propagate(False)
        bar.columnconfigure(1, weight=1)
        self.titlebar = bar
        if self.icon_small is not None:
            icon = tk.Label(bar, image=self.icon_small, bd=0)
        else:
            icon = tk.Label(bar, text="✦", bd=0)
        icon.grid(row=0, column=0, padx=(12, 8))
        self.title_icon = icon
        self.title_lbl = tk.Label(bar, text="Bass-ok", font=(FONT, 9), bd=0, anchor="w")
        self.title_lbl.grid(row=0, column=1, sticky="ew")
        self.min_btn = tk.Label(bar, text="—", font=(FONT, 11), width=5, bd=0)
        self.min_btn.grid(row=0, column=2, sticky="ns")
        self.close_btn = tk.Label(bar, text="✕", font=(FONT, 10), width=5, bd=0)
        self.close_btn.grid(row=0, column=3, sticky="ns")
        for w in (bar, icon, self.title_lbl):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
        for btn, cmd, hover in ((self.min_btn, self.minimize, "BTN_HOVER"),
                                (self.close_btn, self.on_close, "CLOSE")):
            btn.bind("<Button-1>", lambda e, c=cmd: c())
            btn.bind("<Enter>", lambda e, b=btn, h=hover: b.config(
                bg=self.pal[h], fg="#FFFFFF" if h == "CLOSE" else self.pal["TEXT"]))
            btn.bind("<Leave>", lambda e, b=btn: b.config(
                bg=self.pal["TITLE"], fg=self.pal["MUTED"]))

    def apply_titlebar_colors(self):
        pal = self.pal
        self.shell.config(bg=pal["BG"], highlightbackground=pal["LINE"],
                          highlightcolor=pal["LINE"])
        if self.native:
            return
        self.titlebar.config(bg=pal["TITLE"])
        self.title_icon.config(bg=pal["TITLE"])
        self.title_lbl.config(bg=pal["TITLE"], fg=pal["TEXT"])
        for b in (self.min_btn, self.close_btn):
            b.config(bg=pal["TITLE"], fg=pal["MUTED"])

    def _drag_start(self, e):
        self._dx = e.x_root - self.root.winfo_x()
        self._dy = e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def fix_taskbar(self):
        """У окна без системной рамки по умолчанию нет кнопки в панели задач: возвращаем её."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.GetParent.argtypes = [ctypes.c_void_p]
            user32.GetParent.restype = ctypes.c_void_p
            user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
            user32.GetWindowLongW.restype = ctypes.c_long
            user32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
            self.root.update_idletasks()
            hwnd = user32.GetParent(self.root.winfo_id())
            style = user32.GetWindowLongW(hwnd, -20)             # GWL_EXSTYLE
            style = (style & ~0x00000080) | 0x00040000           # без TOOLWINDOW, с APPWINDOW
            user32.SetWindowLongW(hwnd, -20, style)
            self.root.withdraw()
            self.root.after(10, self.root.deiconify)
        except Exception:  # noqa: BLE001
            pass

    def minimize(self):
        if self.native:
            self.root.iconify()
            return
        self.root.update_idletasks()
        self.root.overrideredirect(False)  # свернуть можно только окно с системной рамкой
        self.root.iconify()

        def restore(event):
            if event.widget is self.root and self.root.state() == "normal":
                self.root.unbind("<Map>", self._map_id)
                self.root.overrideredirect(True)
                self.root.after(10, self.fix_taskbar)

        self._map_id = self.root.bind("<Map>", restore, add="+")

    def center_window(self):
        self.root.update_idletasks()
        w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        x = (self.root.winfo_screenwidth() - w) // 2
        y = max(0, (self.root.winfo_screenheight() - h) // 3)
        self.root.geometry(f"+{x}+{y}")

    # ---------- свои окна сообщений (в цвет темы) ----------
    def _dialog(self, title, text, buttons=("OK",), entry=False, initial=""):
        pal = self.pal
        dlg = tk.Toplevel(self.root)
        dlg.withdraw()
        dlg.configure(bg=pal["LINE"])
        dlg.transient(self.root)
        if self.native:
            dlg.title(title)
        else:
            dlg.overrideredirect(True)
        box = tk.Frame(dlg, bg=pal["BG"])
        box.pack(fill="both", expand=True, padx=1, pady=1)
        if not self.native:
            bar = tk.Frame(box, bg=pal["TITLE"], height=34)
            bar.pack(fill="x")
            bar.pack_propagate(False)
            tk.Label(bar, text=title, bg=pal["TITLE"], fg=pal["TEXT"],
                     font=(FONT, 9)).pack(side="left", padx=14)
        body = ttk.Frame(box, padding=(24, 18))
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=text, wraplength=380, justify="left").pack(anchor="w")
        var = tk.StringVar(value=initial)
        ent = None
        if entry:
            ent = ttk.Entry(body, textvariable=var, width=36)
            ent.pack(anchor="w", pady=(12, 0))
        row = ttk.Frame(body)
        row.pack(anchor="e", pady=(16, 0))
        res = {"i": None}

        def pick(i):
            res["i"] = i
            dlg.destroy()

        btns = []
        for i, name in enumerate(buttons):
            b = ttk.Button(row, text=name, command=lambda i=i: pick(i),
                           style="Accent.TButton" if i == 0 else "Soft.TButton")
            b.pack(side="left", padx=(0 if i == 0 else 8, 0))
            btns.append(b)
        dlg.bind("<Escape>", lambda e: pick(len(buttons) - 1))
        dlg.bind("<Return>", lambda e: pick(0))

        dlg.update_idletasks()
        w, h = dlg.winfo_reqwidth(), dlg.winfo_reqheight()
        x = self.root.winfo_x() + (self.root.winfo_width() - w) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - h) // 3
        dlg.geometry(f"+{max(0, x)}+{max(0, y)}")
        dlg.deiconify()
        dlg.update()
        try:
            dlg.grab_set()
        except tk.TclError:
            pass
        (ent or btns[0]).focus_force()
        if ent is not None:
            ent.select_range(0, "end")
        self.root.wait_window(dlg)
        return res["i"], var.get()

    def show_info(self, text, title="Bass-ok"):
        self._dialog(title, text)

    def show_error(self, text, title="Ошибка"):
        self._dialog(title, text)

    def ask_yes_no(self, text, title="Bass-ok"):
        return self._dialog(title, text, ("Да", "Нет"))[0] == 0

    def ask_text(self, title, prompt, initial=""):
        i, val = self._dialog(title, prompt, ("Сохранить", "Отмена"), entry=True, initial=initial)
        return val if i == 0 else None

    def toggle_theme(self):
        self.theme = "dark" if self.theme == "light" else "light"
        self.pal = THEMES[self.theme]
        apply_theme(self.root, self.pal)
        self.refresh_theme_bits()
        save_theme(self.theme)

    def refresh_theme_bits(self):
        """Обновляет то, что не меняется стилями само: полосу окна, кнопку темы, имя трека, списки."""
        pal = self.pal
        self.apply_titlebar_colors()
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

    def preset_names(self):
        return list(PRESETS) + [CUSTOM_PREFIX + n for n in sorted(self.custom)]

    def apply_preset(self, name):
        if name.startswith(CUSTOM_PREFIX):
            base = self.custom.get(name[len(CUSTOM_PREFIX):], {})
        else:
            base = PRESETS.get(name, {})
        values = {**CLEAN, **base}
        # скорость трогают только пресеты, у которых она задана (и свои); потом возвращаем 100%
        if "speed" in base:
            values.setdefault("keep_pitch", False)
        elif self.speed_from_preset:
            values["speed"], values["keep_pitch"] = 100, False
        self.speed_from_preset = "speed" in base
        for k, v in values.items():
            try:
                self.ctrls[k].set(v)
            except Exception:  # noqa: BLE001
                pass
        self.sync()

    def save_preset(self):
        cur = self.preset_var.get()
        default = cur[len(CUSTOM_PREFIX):] if cur.startswith(CUSTOM_PREFIX) else ""
        name = self.ask_text("Сохранить пресет", "Название пресета:", default)
        name = (name or "").strip()[:30]
        if not name:
            return
        if name in PRESETS:
            name += " (мой)"
        self.custom[name] = {k: self.ctrls[k].get() for k in PRESET_KEYS + ["speed", "keep_pitch"]}
        ok = save_custom_presets(self.custom)
        self.preset_cb["values"] = self.preset_names()
        self.preset_var.set(CUSTOM_PREFIX + name)
        self.status.set(f"Пресет «{name}» сохранён." if ok
                        else "Не удалось записать файл пресетов (пресет есть только до закрытия).")

    def delete_preset(self):
        cur = self.preset_var.get()
        if not cur.startswith(CUSTOM_PREFIX):
            self.show_info("Удалять можно только свои пресеты (со звёздочкой).")
            return
        name = cur[len(CUSTOM_PREFIX):]
        if not self.ask_yes_no(f"Удалить пресет «{name}»?"):
            return
        self.custom.pop(name, None)
        save_custom_presets(self.custom)
        self.preset_cb["values"] = self.preset_names()
        self.preset_var.set("Свои настройки")
        self.status.set(f"Пресет «{name}» удалён.")

    # ---------- подгонка под трек-образец ----------
    def match_reference(self):
        if self.audio is None:
            self.show_info("Сначала открой основной трек кнопкой "
                                "«Открыть трек…», потом выбери образец.")
            return
        path = filedialog.askopenfilename(
            title="Трек-образец: с него скопируется звучание",
            filetypes=[("Аудио", "*.mp3 *.wav *.flac *.ogg *.aiff *.m4a *.aac"),
                       ("Все файлы", "*.*")])
        if not path:
            return
        strength = self.ctrls["match_strength"].get() / 100.0
        tgt, tgt_sr = self.audio, self.sr
        self.match_btn.config(state="disabled")
        self.status.set("Анализ трека-образца…")

        def work():
            try:
                ref, ref_sr, _ = decode(path)
                ref = np.ascontiguousarray(ref[:2], dtype=np.float32)
                res = match_settings(ref, ref_sr, tgt, tgt_sr, strength)
                self.root.after(0, lambda: self.match_done(Path(path).name, res))
            except Exception as e:  # noqa: BLE001
                self.root.after(0, lambda: self.match_failed(e))

        threading.Thread(target=work, daemon=True).start()

    def match_done(self, name, res):
        self.match_btn.config(state="normal")
        for k, v in res.items():
            self.ctrls[k].set(v)
        self.sync()
        parts = [f"бас {res['boost']:+.1f} дБ", f"низ-середина {res['eq_low']:+.1f}",
                 f"середина {res['eq_mid']:+.1f}", f"присутствие {res['eq_pres']:+.1f}",
                 f"верха {res['eq_air']:+.1f}"]
        if "width" in res:
            parts.append(f"стерео {res['width']:.0f}%")
        self.status.set(f"Подогнано под «{name}»: " + ", ".join(parts) + ".")

    def match_failed(self, err):
        self.match_btn.config(state="normal")
        self.status.set("Не удалось проанализировать образец")
        self.show_error(f"Не удалось прочитать образец:\n{err}")

    def sync(self):
        """Копирует значения ползунков в обычный словарь для аудио-потока."""
        if not self.ready:
            return
        self.p = {k: c.get() for k, c in self.ctrls.items()}
        if hasattr(self, "mix_total") and self.p.get("mix_xfade") != self._mix_last_xf:
            self._mix_last_xf = self.p.get("mix_xfade")
            self.mix_update_total()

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
        self.stems = None
        self.ctrls["voice"].set(100)
        self.ctrls["music"].set(100)
        self.trim_lo, self.trim_hi = 0, self.total
        self._trim_busy = True
        for which, val in (("start", 0.0), ("end", self.total / sr)):
            var, scale, _lbl = self.trim_ctrls[which]
            scale.configure(to=self.total / sr)
            var.set(val)
        self._trim_busy = False
        self.seek.configure(to=self.total / sr)
        self.seek_var.set(0)
        self.name_lbl.config(text=path.name, foreground=self.pal["TEXT"])
        self.root.title(f"Bass-ok: {path.name}")
        if not self.native:
            self.title_lbl.config(text=f"Bass-ok   ·   {path.name}")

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
            self.show_error(f"Не удалось открыть звуковое устройство:\n{e}")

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
        self.show_error(f"Не удалось открыть файл:\n{err}")

    def stop_stream(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    # ---------- плеер ----------
    def get_block(self, n, speed=1.0, voice=1.0, music=1.0):
        """Берёт n выходных сэмплов из выбранного куска трека по кругу. При speed != 1 читает
        источник быстрее/медленнее с линейной интерполяцией (меняется и скорость, и тон).
        Если трек разделён на голос и музыку, смешивает их с заданной громкостью."""
        lo, hi = self.trim_lo, self.trim_hi
        span = hi - lo
        pos = self.pos
        if pos < lo or pos >= hi:
            pos = float(lo)
        idx = lo + (pos - lo + np.arange(n) * speed) % span
        if speed == 1.0 and pos == int(pos):
            i0 = idx.astype(np.int64)

            def take(a):
                return a[..., i0]
        else:
            i0 = np.floor(idx).astype(np.int64)
            fr = (idx - i0).astype(np.float32)
            i1 = np.where(i0 + 1 >= hi, lo, i0 + 1)

            def take(a):
                return a[..., i0] * (1 - fr) + a[..., i1] * fr
        self.pos = float(lo + (pos - lo + n * speed) % span)
        if self.stems is not None and (voice != 1.0 or music != 1.0):
            blk = take(self.stems[0]) * music + take(self.stems[1]) * voice
        else:
            blk = take(self.audio)
        return np.asarray(blk, dtype=np.float32), np.asarray(take(self.env), dtype=np.float32)

    def callback(self, outdata, frames, time_info, status):
        try:
            if not self.playing or self.p is None or self.engine is None:
                outdata.fill(0)
                return
            p = self.p
            blk, env = self.get_block(frames, p["speed"] / 100.0, p["voice"] / 100.0,
                                      p["music"] / 100.0)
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
            self.pos = float(min(max(self.seek_var.get() * self.sr, self.trim_lo),
                                 self.trim_hi - 1))
        self.seeking = False

    @staticmethod
    def fmt_time(sec):
        sec = int(sec)
        return f"{sec // 60}:{sec % 60:02d}"

    def poll(self):
        if self.error:
            err, self.error = self.error, None
            self.play_btn.config(text="▶  Играть")
            self.show_error(f"Ошибка обработки:\n{err}")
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
            defaultextension=".mp3",
            initialdir=str(self.path.parent),
            initialfile=self.path.stem + "_destroyed.mp3",
            filetypes=[("MP3", "*.mp3"), ("WAV", "*.wav"), ("FLAC", "*.flac")],
        )
        if not out:
            return
        p = dict(self.p)
        normalize = bool(self.norm_var.get())
        audio, env = export_source(self.audio, self.env, self.stems, self.trim_lo, self.trim_hi,
                                   p["voice"] / 100.0, p["music"] / 100.0)
        sr, in_scale = self.sr, self.in_scale
        fade_in, fade_out = p["fade_in"], p["fade_out"]
        self.save_btn.config(state="disabled")
        self.status.set("Сохранение… (играть можно дальше)")

        def work():
            try:
                res = render(audio, env, sr, in_scale, p, normalize)
                res = apply_fades(res, sr, fade_in, fade_out)
                write_audio(out, sr, res)
                msg = f"Сохранено: {out}"
            except Exception as e:  # noqa: BLE001
                msg = f"Ошибка сохранения: {e}"
            self.root.after(0, lambda: self.save_done(msg))

        threading.Thread(target=work, daemon=True).start()

    def save_done(self, msg):
        self.save_btn.config(state="normal")
        self.status.set(msg)

    # ---------- микс ----------
    def mix_update_total(self):
        n = len(self.mix_items)
        if not n:
            self.mix_total.config(text="Треков нет")
            return
        total = sum(it["dur"] or 0 for it in self.mix_items)
        est = total - (n - 1) * float(self.ctrls["mix_xfade"].get())
        self.mix_total.config(text=f"{n} тр., в миксе будет примерно {fmt_hms(max(est, 0))}")

    def mix_refresh(self, select=None):
        self.mix_tree.delete(*self.mix_tree.get_children())
        for i, it in enumerate(self.mix_items):
            dur = fmt_hms(it["dur"]) if it["dur"] else "?"
            self.mix_tree.insert("", "end", iid=str(i),
                                 values=(f"{i + 1}. {Path(it['path']).name}", dur))
        if select is not None and 0 <= select < len(self.mix_items):
            self.mix_tree.selection_set(str(select))
        self.mix_update_total()

    def mix_selected(self):
        sel = self.mix_tree.selection()
        return int(sel[0]) if sel else None

    def mix_add(self):
        paths = filedialog.askopenfilenames(
            title="Добавь треки для микса",
            filetypes=[("Аудио", "*.mp3 *.wav *.flac *.ogg *.aiff *.m4a *.aac"),
                       ("Все файлы", "*.*")])
        for path in paths:
            self.mix_items.append({"path": path, "dur": audio_duration(path)})
        self.mix_refresh(select=len(self.mix_items) - 1 if paths else None)

    def mix_remove(self):
        i = self.mix_selected()
        if i is None:
            return
        self.mix_items.pop(i)
        self.mix_refresh(select=min(i, len(self.mix_items) - 1))

    def mix_move(self, d):
        i = self.mix_selected()
        if i is None or not 0 <= i + d < len(self.mix_items):
            return
        self.mix_items[i], self.mix_items[i + d] = self.mix_items[i + d], self.mix_items[i]
        self.mix_refresh(select=i + d)

    def mix_clear(self):
        self.mix_items.clear()
        self.mix_refresh()

    def mix_start(self):
        if self._mix_running:
            return
        if len(self.mix_items) < 2:
            self.show_info("Добавь в список минимум два трека.")
            return
        out = filedialog.asksaveasfilename(
            title="Сохранить микс", defaultextension=".mp3", initialfile="mix.mp3",
            filetypes=[("MP3", "*.mp3"), ("WAV", "*.wav"), ("FLAC", "*.flac")])
        if not out:
            return
        paths = [it["path"] for it in self.mix_items]
        p = dict(self.p)
        p["ab"] = False
        opts = dict(xfade=float(p["mix_xfade"]), level=bool(p["mix_level"]),
                    trim=bool(p["mix_trim"]), fx=bool(p["mix_fx"]))

        def progress(i, n, note):
            self._mix_note = f"Микс: трек {i + 1} из {n} ({note})"

        self._mix_running = True
        self._mix_t0 = time.time()
        self._mix_note = "Микс: подготовка"
        self.mix_btn.config(state="disabled")
        self._mix_tick()

        def work():
            try:
                seconds = build_mix(paths, lambda sr: MixWriter(out, sr), load_for_mix, p, opts,
                                    progress)
                self.root.after(0, lambda: self.mix_done(out, seconds))
            except Exception as e:  # noqa: BLE001
                self.root.after(0, lambda: self.mix_failed(e))

        threading.Thread(target=work, daemon=True).start()

    def _mix_tick(self):
        if not self._mix_running:
            return
        el = int(time.time() - self._mix_t0)
        self.status.set(f"{self._mix_note}… {el // 60}:{el % 60:02d}")
        self.root.after(500, self._mix_tick)

    def mix_done(self, out, seconds):
        self._mix_running = False
        self.mix_btn.config(state="normal")
        self.status.set(f"Микс готов ({fmt_hms(seconds)}): {out}")

    def mix_failed(self, err):
        self._mix_running = False
        self.mix_btn.config(state="normal")
        self.status.set("Не удалось собрать микс")
        self.show_error(str(err))

    def on_close(self):
        self.playing = False
        self.stop_stream()
        self.root.destroy()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    native = "--native" in sys.argv or os.environ.get("BASSOK_NATIVE") == "1"
    path = args[0] if args else None
    root = tk.Tk()
    try:
        App(root, path, native=native)
    except Exception as e:  # noqa: BLE001
        messagebox.showerror("Bass-ok", f"Не удалось запустить:\n{e}")
        sys.exit(1)
    root.mainloop()


if __name__ == "__main__":
    main()
