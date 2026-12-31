#!/usr/bin/env python3
"""Находит ли проверка голосов неверно подписанные реплики.

Для каждой записи `<корпус>/<id>/{audio.wav,reference.rttm}` повторяет путь
конвейера без распознавания: диаризация → окна VAD, разрезанные по голосам →
`voice_doubts`. Метка сопоставляется с человеком эталона по общему времени;
реплика неверна, если 80 % её речи в эталоне принадлежит не ему. Смешанные
реплики в счёт не идут: одной меткой их верно не подписать.

    .venv/bin/python experiments/speaker-doubts/run.py КОРПУС --out runs.jsonl [--only ID,ID]
    .venv/bin/python experiments/speaker-doubts/run.py --report runs.jsonl

Корпус — VoxConverse dev: аудио с mm.kaist.ac.kr, разметка joonson/voxconverse.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "skills/transcriber/scripts"))

from audio_transcription.audio import split_speech_windows  # noqa: E402
from audio_transcription.catalog import choose_fluidaudio_binary  # noqa: E402
from audio_transcription.diarization import (  # noqa: E402
    drop_ghost_speakers,
    number_by_first_appearance,
    split_chunks_by_diarization,
    voice_doubts,
)
from audio_transcription.diarization_worker import _run_fluidaudio  # noqa: E402
from audio_transcription.models import Segment, SpeakerTurn  # noqa: E402

PURE = 0.8


def shared(a: float, b: float, c: float, d: float) -> float:
    return max(0.0, min(b, d) - max(a, c))


def evaluate(item: Path, binary: str | None) -> dict:
    rows = [line.split() for line in (item / "reference.rttm").read_text().splitlines() if line.strip()]
    reference = [(float(row[3]), float(row[3]) + float(row[4]), row[7]) for row in rows]
    audio = item / "audio.wav"
    with tempfile.TemporaryDirectory(prefix="speaker-doubts-") as folder:
        config = {"threshold": 0.7, "offline": True, "binary": binary}
        found = _run_fluidaudio(audio, config, Path(folder) / "progress.json", Path(folder) / "result.json")
        left = [path.name for path in Path(folder).iterdir() if "voices" in path.name]
        assert not left, "файл с векторами должен быть стёрт"
    turns = number_by_first_appearance(drop_ghost_speakers(found.turns))
    chunks = split_chunks_by_diarization(audio, split_speech_windows(audio, pack=False, offline=True), turns)
    segments = [Segment(chunk.start, chunk.end, "—", speakers=chunk.speakers) for chunk in chunks]
    raw = [SpeakerTurn.from_dict(turn) for turn in found.metadata["raw_turns"]]
    doubted = {row["start"] for row in voice_doubts(segments, turns, raw, found.metadata["voice_windows"])}

    seconds: Counter[tuple[str, str]] = Counter()
    for turn in turns:
        for start, end, person in reference:
            for label in turn.speakers:
                seconds[label, person] += shared(turn.start, turn.end, start, end)
    who: dict[str, str] = {}
    for (label, person), _ in seconds.most_common():
        if label not in who and person not in who.values():
            who[label] = person
    result = []
    for segment in segments:
        heard: Counter[str] = Counter()
        for start, end, person in reference:
            heard[person] += shared(segment.start, segment.end, start, end)
        total = sum(heard.values())
        if total < 0.3 or heard.most_common(1)[0][1] < PURE * total:
            continue
        wrong = heard.most_common(1)[0][0] not in {who.get(label) for label in segment.speakers}
        result.append([round(segment.end - segment.start, 2), wrong, segment.start in doubted])
    return {
        "id": item.name,
        "people": len({person for *_, person in reference}),
        "labels": len({label for turn in turns for label in turn.speakers}),
        "turns": result,
    }


def report(path: Path) -> None:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    turns = [turn for record in records for turn in record["turns"]]
    wrong = [turn for turn in turns if turn[1]]
    raised = [turn for turn in turns if turn[2]]
    right = [turn for turn in raised if turn[1]]
    print(f"записей {len(records)}, реплик {len(turns)}, неверных {len(wrong)} ({100 * len(wrong) / len(turns):.1f} %)")
    print(
        f"поднято {len(raised)} ({100 * len(raised) / len(turns):.1f} %), из них неверных {len(right)} "
        f"({100 * len(right) / max(1, len(raised)):.0f} %); найдено {100 * len(right) / max(1, len(wrong)):.0f} % неверных"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("corpus", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", help="id через запятую")
    parser.add_argument("--binary", help="fluidaudiocli, если в папке скилла его нет")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        report(args.report)
        return 0
    only = set(args.only.split(",")) if args.only else None
    chosen = choose_fluidaudio_binary(args.binary, offline=True)
    items = sorted(path.parent for path in args.corpus.glob("*/audio.wav"))
    done = {json.loads(line)["id"] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    with args.out.open("a", encoding="utf-8") as target:
        for item in items:
            if item.name in done or (only and item.name not in only):
                continue
            target.write(json.dumps(evaluate(item, str(chosen.path) if chosen.path else None)) + "\n")
            target.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
