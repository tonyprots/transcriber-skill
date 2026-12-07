#!/usr/bin/env python3
"""Время прогона transcribe.py на открытых записях — таблица «Замеры» в README.

Запуск: .venv/bin/python experiments/speed-benchmark/run_speed.py
Записи: пятиминутные фрагменты ютьюб-бенчмарка (лекция на русском, TED на
английском) и диалоги experiments/dialogs-e2e (два голоса; длинная запись —
три диалога подряд). Модели в кэше, кэш гипотез выключен (--no-cache), словарь
выключен. Время — от запуска до выхода процесса; для --early-text ещё момент,
когда появился файл с текстом основной модели. Результат — results.json рядом.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRANSCRIBE = ROOT / "skills/transcriber/scripts/transcribe.py"
YT = ROOT / "experiments/youtube-benchmark/corpus/audio"
DIALOGS = ROOT / "experiments/dialogs-e2e/corpus"


def duration(path: Path) -> float:
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], text=True))


def long_dialog(work: Path) -> Path:
    target = work / "dialogs-3.wav"
    parts = sorted(DIALOGS.iterdir())[:3]
    listing = work / "list.txt"
    listing.write_text("".join(f"file '{p / 'audio.wav'}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(target)], check=True)
    return target


def run(audio: Path, language: str, mode: str, extra: list[str], work: Path) -> dict:
    out = Path(tempfile.mkdtemp(dir=work))
    early = work / f"early-{out.name}.txt"
    flags = [item for flag in extra for item in ([flag, str(early)] if flag == "--early-text" else [flag])]
    command = [sys.executable, str(TRANSCRIBE), str(audio), "--mode", mode, "--language", language,
               "--no-cache", "--no-learn", "--no-glossary", "--quiet", "--output", str(out / "result"), *flags]
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    early_at = None
    while process.poll() is None:
        if early_at is None and early.exists():
            early_at = time.monotonic() - started
        time.sleep(0.2)
    total = time.monotonic() - started
    if process.returncode:
        raise SystemExit(f"сбой {audio.name} {mode} {extra}: {process.stderr.read()[-600:]}")
    return {"seconds": round(total, 1), "early_seconds": round(early_at, 1) if early_at else None}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        lecture, ted = YT / "ru-RvCOu0RKt48.wav", YT / "en-R1vskiVDwl4.wav"
        dialog, long = sorted(DIALOGS.iterdir())[0] / "audio.wav", long_dialog(work)
        plan = [
            ("1 голос, ru", lecture, "ru", "fast", []),
            ("1 голос, ru", lecture, "ru", "max", []),
            ("1 голос, ru, --early-text", lecture, "ru", "max", ["--early-text"]),
            ("1 голос, ru, --diarize", lecture, "ru", "max", ["--diarize"]),
            ("2 голоса, ru, --diarize", dialog, "ru", "max", ["--diarize"]),
            ("2 голоса, ru, --diarize", long, "ru", "max", ["--diarize"]),
            ("1 голос, en", ted, "en", "max", []),
        ]
        results = []
        for label, audio, language, mode, extra in plan:
            row = {"label": label, "file": audio.name, "mode": mode, "audio_seconds": round(duration(audio), 1),
                   **run(audio, language, mode, extra, work)}
            row["rtf"] = round(row["seconds"] / row["audio_seconds"], 2)
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
