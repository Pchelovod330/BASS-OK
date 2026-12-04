#!/usr/bin/env python3
"""
Bass-ok: экстремальный бассбуст.

Установка:
    pip install numpy scipy pedalboard

Примеры:
    python bassok.py track.mp3
    python bassok.py track.mp3 -i 90 -f 50 -p 3 -o hell.wav
    python bassok.py track.wav -i 40 --no-sub
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from pedalboard import (
    Pedalboard,
    LowShelfFilter,
    PeakFilter,
    Distortion,
    Compressor,
    Limiter,
)
from pedalboard.io import AudioFile


def make_subbass(audio: np.ndarray, sr: int, freq: float, amount: float) -> np.ndarray:
    """Синтезирует саб-бас: синусоида, громкость которой повторяет низы трека."""
    mono = audio.mean(axis=0)

    # выделяем низы и берём их огибающую
    sos_low = butter(4, 120, btype="low", fs=sr, output="sos")
    bass = sosfiltfilt(sos_low, mono)
    sos_env = butter(2, 15, btype="low", fs=sr, output="sos")
    env = sosfiltfilt(sos_env, np.abs(bass))
    env = env / (env.max() + 1e-9)

    t = np.arange(mono.shape[0]) / sr
    sub = np.sin(2 * np.pi * freq * t) * env
    return (sub * amount).astype(np.float32)


def destroy(
    audio: np.ndarray,
    sr: int,
    intensity: float,
    freq: float,
    passes: int,
    use_sub: bool,
    ceiling_db: float,
) -> np.ndarray:
    k = intensity / 100.0
    boost_db = 6 + 24 * k      # 6..30 дБ
    drive_db = 5 + 30 * k      # 5..35 дБ дисторшна

    # входной уровень, чтобы не работать с уже перегруженным сигналом
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.7

    if use_sub:
        sub = make_subbass(audio, sr, freq, amount=0.4 + 0.6 * k)
        audio = audio + sub[np.newaxis, :]

    board = Pedalboard([
        LowShelfFilter(cutoff_frequency_hz=freq * 2, gain_db=boost_db, q=0.8),
        PeakFilter(cutoff_frequency_hz=freq, gain_db=boost_db / 2, q=1.0),
        Distortion(drive_db=drive_db),
        Compressor(threshold_db=-18, ratio=4, attack_ms=5, release_ms=80),
    ])

    for _ in range(passes):
        audio = board(audio, sr)

    # финальный лимитер и потолок громкости (защита ушей и колонок)
    audio = Limiter(threshold_db=ceiling_db, release_ms=50)(audio, sr)
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * (10 ** (ceiling_db / 20))
    return audio.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="Bass-ok: экстремальный бассбуст")
    p.add_argument("input", help="входной файл (wav/mp3/flac)")
    p.add_argument("-o", "--output", help="выходной файл (по умолчанию <имя>_destroyed.wav)")
    p.add_argument("-i", "--intensity", type=float, default=70, help="разрушение 0-100 (по умолчанию 70)")
    p.add_argument("-f", "--freq", type=float, default=55, help="частота баса в Гц (по умолчанию 55)")
    p.add_argument("-p", "--passes", type=int, default=2, help="число проходов буст+дисторшн (по умолчанию 2)")
    p.add_argument("--no-sub", action="store_true", help="не добавлять синтезированный саб-бас")
    p.add_argument("--ceiling", type=float, default=-3.0, help="потолок громкости в дБ (по умолчанию -3)")
    args = p.parse_args()

    src = Path(args.input)
    out = Path(args.output) if args.output else src.with_name(src.stem + "_destroyed.wav")
    intensity = float(np.clip(args.intensity, 0, 100))

    if intensity > 70:
        print("Внимание: очень жёсткая обработка. Сделай тише перед первым прослушиванием.")

    with AudioFile(str(src)) as f:
        audio = f.read(f.frames)  # форма: (каналы, сэмплы)
        sr = int(f.samplerate)

    result = destroy(
        audio,
        sr,
        intensity=intensity,
        freq=args.freq,
        passes=max(1, args.passes),
        use_sub=not args.no_sub,
        ceiling_db=args.ceiling,
    )

    with AudioFile(str(out), "w", sr, result.shape[0]) as f:
        f.write(result)

    print(f"Готово: {out}")


if __name__ == "__main__":
    main()
