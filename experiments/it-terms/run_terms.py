#!/usr/bin/env python3
"""IT-термины: GigaAM v4 e2e против GigaAM-Dev на придуманных фразах.

Запуск: .venv/bin/python experiments/it-terms/run_terms.py [--rate 170 --rate 220]

Фразы и ожидаемые термины — phrases.tsv: слева текст так, как его произносят,
справа термины латиницей. Озвучивает `say -v Milena` (macOS), поэтому это
проверка написания, а не живой речи. Энкодер у моделей общий: он считается один
раз, а декодер и joint — у каждой свои.

Термин засчитан, если стоит в тексте отдельным словом; регистр, дефисы и пробелы
не важны (`README`, `Readme` — оба верны).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "skills/transcriber/scripts"))

from audio_transcription.catalog import GIGAAM_DEV, GIGAAM_RUSSIAN  # noqa: E402
from audio_transcription.weights import fetch  # noqa: E402


def load(entry, download=None):
    import onnx_asr

    return onnx_asr.load_model(
        entry.library_name, fetch(entry, download=download).path, providers=["CPUExecutionProvider"]
    )


def squash(text: str) -> str:
    return re.sub(r"[\s\-_]+", "", text).lower()


def has_term(text: str, term: str) -> bool:
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9.]+", text.replace("-", " "))
    want, size = squash(term), len(term.split())
    return any(
        squash("".join(words[i : i + n])).rstrip(".") == want
        for n in (size, size + 1)
        for i in range(len(words) - n + 1)
    )


def speak(text: str, rate: int, folder: Path) -> np.ndarray:
    path = folder / "phrase.wav"
    subprocess.run(
        ["say", "-v", "Milena", "-r", str(rate), "--data-format=LEI16@16000", "-o", str(path), text],
        check=True,
    )
    with wave.open(str(path)) as fh:
        return np.frombuffer(fh.readframes(fh.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def main(download=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=int, action="append")
    parser.add_argument("--show", action="store_true", help="напечатать обе расшифровки")
    args = parser.parse_args()
    base, dev = load(GIGAAM_RUSSIAN, download), load(GIGAAM_DEV, download)
    # Второй раз тот же энкодер не считаем: подменяем его результатом первого прогона.
    encoded = {}
    encode = base.asr._encode

    def remember(*a, **k):
        encoded["last"] = encode(*a, **k)
        return encoded["last"]

    base.asr._encode = remember
    dev.asr._encode = lambda *a, **k: encoded["last"]
    rows = [line.split("\t") for line in (HERE / "phrases.tsv").read_text(encoding="utf-8").splitlines()]
    total = hit_base = hit_dev = only_base = only_dev = 0
    with tempfile.TemporaryDirectory() as folder:
        for rate in args.rate or [170, 220]:
            for said, terms in rows:
                wave_ = speak(said, rate, Path(folder))
                a, b = (str(m.recognize(wave_, sample_rate=16000)) for m in (base, dev))
                for term in terms.split("|"):
                    x, y = has_term(a, term), has_term(b, term)
                    total += 1
                    hit_base += x
                    hit_dev += y
                    only_base += x and not y
                    only_dev += y and not x
                if args.show:
                    print(f"[{terms}]\n  v4  {a}\n  dev {b}")
    print(f"терминов {total}: v4 {hit_base}, dev {hit_dev}; только v4 {only_base}, только dev {only_dev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
