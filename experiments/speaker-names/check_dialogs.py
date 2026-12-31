#!/usr/bin/env python3
"""Имена по разговору на открытых диалогах, где известно, кто говорит.

Берёт готовые прогоны `experiments/dialogs-e2e/runs/max` и эталоны рядом с аудио,
перебирает все подписи «метка — имя — реплика с этим именем», какие мог бы
предложить агент, и считает, сколько верных и неверных пропустила проверка.

    .venv/bin/python experiments/speaker-names/check_dialogs.py [папка dialogs-e2e]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "skills/transcriber/scripts"))

from audio_transcription.models import Segment  # noqa: E402
from audio_transcription.speaker_names import check, conversation, find_mentions, name_forms  # noqa: E402

NAMES = {"masha": "Мария", "dima": "Дмитрий", "sveta": "Светлана"}


def truth(segments: list[Segment], rttm: Path) -> dict[str, str]:
    """Метка → кто под ней говорит дольше всех."""
    reference = [line.split() for line in rttm.read_text(encoding="utf-8").splitlines() if line.strip()]
    seconds: Counter[tuple[str, str]] = Counter()
    for segment in segments:
        for row in reference:
            start, end = float(row[3]), float(row[3]) + float(row[4])
            for speaker in segment.speakers:
                seconds[speaker, row[7]] += max(0.0, min(end, segment.end) - max(start, segment.start))
    result = {}
    for (speaker, person), _ in seconds.most_common():
        result.setdefault(speaker, person)
    return result


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "dialogs-e2e"
    total: Counter[str] = Counter()
    for run in sorted((root / "runs" / "max").iterdir()):
        segments = [Segment.from_dict(item) for item in json.loads((run / "segments.json").read_text())["readable"]]
        who = truth(segments, root / "corpus" / run.name / "reference.rttm")
        if len(who) < 2:
            continue  # голоса слились: подписывать нечего
        turns, row = conversation(segments), Counter()
        for person in {key for key in NAMES if key in run.name}:
            for mention in find_mentions(turns, name_forms(NAMES[person])):
                words = turns[mention.turn].text.split()
                at = next(i for i, word in enumerate(words) if mention.word in word)
                quote = " ".join(words[max(0, at - 2) : at + 3])
                for speaker, actual in who.items():
                    accepted, _ = check(segments, [{"speaker": speaker, "name": NAMES[person], "quote": quote}])
                    row[("верная" if person.startswith(actual.lower()) else "неверная") + (" принята" if accepted else " отклонена")] += 1
        print(run.name, dict(row), who)
        total += row
    print("итого", dict(total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
