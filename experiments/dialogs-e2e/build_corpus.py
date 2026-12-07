#!/usr/bin/env python3
"""Двухголосые диалоги из открытого корпуса langswap «Dialogs» для сквозной проверки.

Запуск: python3 build_corpus.py [--minutes 4] [--out corpus]

Корпус — langswap/dialogs-ru-emotional-conversations (Interspeech 2026,
лицензия OpenRAIL): три актёра разыгрывают бытовые диалоги лицом к лицу, каждая
реплика — отдельный WAV с меткой говорящего и текстом. Реплики одной части идут
подряд, поэтому склейка по номеру восстанавливает диалог с настоящей сменой
говорящих. Между репликами — пауза 0,3–1,0 с (seed 7). Наложений голосов нет:
это проверка конвейера на чистых сменах, а не на перебивании.

На выходе corpus/<id>/: audio.wav (16 кГц моно), reference.json — список
{speaker, start, end, text} — и reference.rttm. Звук в git не входит.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations/resolve/main/"
HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/transcriber-eval/langswap"
# Части с бытовым разговором, по очереди пары голосов. Стихи, скороговорки и
# шёпот — не разговор, такие реплики пропускаются.
PARTS = ["masha_dima_part3", "masha_sveta_part2", "masha_dima_part4", "masha_sveta_part4",
         "masha_dima_part6", "masha_sveta_part7", "masha_dima_part7", "masha_sveta_part8"]
SKIP = {"poem", "sgorogovrki", "whisper"}


def fetch(name: str) -> Path | None:
    """Файл из репозитория корпуса; None, если его там нет (у части реплик метаданные без WAV)."""
    target = CACHE / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(REPO + name, target)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=4.0)
    parser.add_argument("--out", type=Path, default=HERE / "corpus")
    args = parser.parse_args()
    rows = list(csv.DictReader(fetch("metadata.csv").open(encoding="utf-8"), delimiter="|"))
    by_part: dict[str, list[tuple[int, dict]]] = {}
    for row in rows:
        match = re.match(r"wavs/(.+)_(\d+)\.wav$", row["audio_path"])
        by_part.setdefault(match.group(1), []).append((int(match.group(2)), row))
    rng = random.Random(7)
    for part in PARTS:
        folder = args.out / part
        folder.mkdir(parents=True, exist_ok=True)
        picked, total = [], 0.0
        for _, row in sorted(by_part[part], key=lambda item: item[0]):
            if row["emotion"] in SKIP or fetch(row["audio_path"]) is None:
                continue
            picked.append(row)
            total += float(row["duration"])
            if total >= args.minutes * 60:
                break
        listing, reference, clock = [], [], 0.0
        for index, row in enumerate(picked):
            wav = fetch(row["audio_path"])
            pause = rng.uniform(0.3, 1.0) if index else 0.5
            listing.append(f"anullsrc:{pause:.3f}")
            clock += pause
            duration = float(subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)], text=True))
            listing.append(str(wav))
            reference.append({"speaker": row["speaker_id"], "start": round(clock, 3),
                              "end": round(clock + duration, 3), "text": row["text"]})
            clock += duration
        inputs, filters = [], []
        for n, item in enumerate(listing):
            if item.startswith("anullsrc:"):
                inputs += ["-f", "lavfi", "-t", item.split(":")[1], "-i", "anullsrc=r=16000:cl=mono"]
            else:
                inputs += ["-i", item]
            filters.append(f"[{n}:a]aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono[a{n}]")
        graph = ";".join(filters) + ";" + "".join(f"[a{n}]" for n in range(len(listing))) \
            + f"concat=n={len(listing)}:v=0:a=1[out]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph,
                        "-map", "[out]", "-ar", "16000", "-ac", "1", str(folder / "audio.wav")], check=True)
        (folder / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=1), encoding="utf-8")
        (folder / "reference.rttm").write_text("".join(
            f"SPEAKER {part} 1 {r['start']:.3f} {r['end'] - r['start']:.3f} <NA> <NA> {r['speaker']} <NA> <NA>\n"
            for r in reference))
        print(f"{part}: реплик {len(reference)}, {clock / 60:.1f} мин", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
