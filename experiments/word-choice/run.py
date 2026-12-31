"""Лист спорных мест для слепого судьи и счёт его ответа против эталона.

    .venv/bin/python experiments/word-choice/run.py sheet КАТАЛОГ
    .venv/bin/python experiments/word-choice/run.py score КАТАЛОГ ОТВЕТ.json

`sheet` берёт опубликованные фразы `experiments/public-benchmark/results`, пишет
`sheet.txt` (фразы вперемешку, без эталона) и `key.json` (насколько каждый
вариант меняет число ошибок). Судья читает только `sheet.txt` и отвечает
списком номеров, где взял бы второй вариант.
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "skills" / "transcriber" / "scripts"))

from audio_transcription.fillers import strip_filler_segments  # noqa: E402
from audio_transcription.models import Hypothesis, Segment  # noqa: E402
from audio_transcription.reconcile import find_review_items, normalize_text  # noqa: E402
from audio_transcription.word_choice import apply_choices, find_choices, in_context  # noqa: E402

SEED = 11


def word_errors(reference: str, text: str) -> int:
    left, right = normalize_text(reference).split(), normalize_text(text).split()
    row = list(range(len(right) + 1))
    for i, word in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(row[j] + 1, current[-1] + 1, row[j - 1] + (word != other)))
        row = current
    return row[-1]


def sheet(directory: Path) -> None:
    places, total = [], collections.Counter()
    for name in ("cv", "fleurs"):
        source = ROOT / "experiments" / "public-benchmark" / "results" / f"{name}-utterances.jsonl"
        for line in source.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row["gigaam"].strip() or not row["whisper"].strip():
                continue
            ours, theirs = ([Segment(0, 20, row[model])] for model in ("gigaam", "whisper"))
            items = find_review_items(
                Hypothesis("gigaam", "ru", 0, ours), Hypothesis("whisper", "ru", 0, theirs), comparison_label="whisper"
            )
            readable, _ = strip_filler_segments(ours, "ru")
            errors = word_errors(row["gold"], readable[0].text)
            total["фраз"] += 1
            total["слов"] += len(normalize_text(row["gold"]).split())
            total["ошибок"] += errors
            for choice in find_choices(readable, items, "ru"):
                changed = apply_choices(readable, [choice])[0].text
                places.append(
                    {
                        "line": f"{in_context(readable, choice)} → {choice.variant}",
                        "delta": word_errors(row["gold"], changed) - errors,
                    }
                )
    random.Random(SEED).shuffle(places)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sheet.txt").write_text(
        "".join(f"{number}. {place['line']}\n" for number, place in enumerate(places, 1)), encoding="utf-8"
    )
    deltas = [place["delta"] for place in places]
    (directory / "key.json").write_text(json.dumps({"total": total, "deltas": deltas}, ensure_ascii=False))
    print(dict(total), "мест", len(places), verdicts(deltas))


def verdicts(deltas: list[int]) -> dict[str, int]:
    return {
        "лучше": sum(delta < 0 for delta in deltas),
        "хуже": sum(delta > 0 for delta in deltas),
        "без разницы": sum(delta == 0 for delta in deltas),
        "ошибок": sum(deltas),
    }


def score(directory: Path, answer: Path) -> None:
    key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
    taken = [key["deltas"][number - 1] for number in set(json.loads(answer.read_text(encoding="utf-8")))]
    print("взято", len(taken), "из", len(key["deltas"]), verdicts(taken))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "sheet":
        sheet(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "score":
        score(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
