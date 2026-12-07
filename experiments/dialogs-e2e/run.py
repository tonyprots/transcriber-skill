#!/usr/bin/env python3
"""Сквозной прогон transcribe.py --diarize по диалогам corpus/ (см. build_corpus.py).

Запуск: .venv/bin/python experiments/dialogs-e2e/run.py [--expected 2] [--mode max]
Результат: runs/<mode>[-eN]/<id>/ — обычный каталог скилла, время в runs/.../time.txt.
Словарь выключен (--no-learn --no-glossary): меряется конвейер, а не память о прошлых записях.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRANSCRIBE = ROOT / "skills/transcriber/scripts/transcribe.py"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="max", choices=("max", "fast"))
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    tag = args.mode + (f"-e{args.expected}" if args.expected else "")
    for folder in sorted((HERE / "corpus").iterdir()):
        out = HERE / "runs" / tag / folder.name
        if (out / "segments.json").exists():
            continue
        command = [sys.executable, str(TRANSCRIBE), str(folder / "audio.wav"), "--mode", args.mode,
                   "--language", "ru", "--diarize", "--no-learn", "--no-glossary", "--quiet",
                   "--output", str(out)]
        if args.expected:
            command += ["--expected-speakers", str(args.expected)]
        started = time.monotonic()
        done = subprocess.run(command, capture_output=True, text=True)
        elapsed = time.monotonic() - started
        if done.returncode == 0:
            (out / "time.txt").write_text(f"{elapsed:.1f}\n")
        status = "ok" if done.returncode == 0 else f"FAIL {done.returncode}: {done.stderr.strip()[-400:]}"
        print(f"{tag} {folder.name} {elapsed:.0f}s {status}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
