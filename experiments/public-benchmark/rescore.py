#!/usr/bin/env python3
"""Пересчёт v3 против v4 по сохранённым гипотезам, без нового прогона.

E2E-голова v4 пишет числа цифрами, эталоны CV и FLEURS — словами, поэтому
сравнение на всех фразах наказывает v4 за запись, а не за слух. Здесь
считается общее подмножество: фразы без цифр в эталоне и во всех гипотезах
(v3, v4, Whisper обоих прогонов) — оно одно для всех моделей.

Отдельно — «хвосты»: гипотеза длиннее эталона на 1–2 слова в конце, а
остальное совпадает. Так выглядит слово, придуманное на тишине в конце окна.

    .venv/bin/python experiments/public-benchmark/rescore.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "skills" / "transcriber" / "scripts"))

from audio_transcription.reconcile import normalize_text  # noqa: E402

DIGIT = re.compile(r"\d")


def edit_distance(hypothesis: list[str], reference: list[str]) -> int:
    previous = list(range(len(reference) + 1))
    for i, word in enumerate(hypothesis, 1):
        current = [i]
        for j, gold in enumerate(reference, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (word != gold)))
        previous = current
    return previous[-1]


def load(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}


def interval(rows: list[tuple[int, int]], seed: int = 7, rounds: int = 2000) -> tuple[float, float]:
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        values.append(sum(e for e, _ in sample) / sum(w for _, w in sample))
    values.sort()
    return values[int(rounds * 0.025)], values[int(rounds * 0.975)]


def paired(a: list[int], b: list[int], seed: int = 7, rounds: int = 2000) -> tuple[float, float, float]:
    """Относительная разница b к a (b/a − 1) с парным бутстрэпом по фразам."""
    rng = random.Random(seed)
    point = sum(b) / sum(a) - 1
    values = []
    for _ in range(rounds):
        idx = [rng.randrange(len(a)) for _ in a]
        values.append(sum(b[i] for i in idx) / max(1, sum(a[i] for i in idx)) - 1)
    values.sort()
    return point, values[int(rounds * 0.025)], values[int(rounds * 0.975)]


def tail(hypothesis: str, gold: str) -> bool:
    hyp, ref = normalize_text(hypothesis).split(), normalize_text(gold).split()
    extra = len(hyp) - len(ref)
    return 1 <= extra <= 2 and hyp[: len(ref)] == ref


def main() -> int:
    report = {}
    for dataset in ("cv", "fleurs"):
        old = load(HERE / "results" / "v3" / f"{dataset}-utterances.jsonl")
        new = load(HERE / "results" / f"{dataset}-utterances.jsonl")
        ids = [i for i in new if i in old]
        common = [
            i for i in ids
            if not DIGIT.search(old[i]["gold"] + old[i]["gigaam"] + new[i]["gigaam"] + old[i]["whisper"] + new[i]["whisper"])
        ]
        result = {"utterances": len(ids), "common_no_digits": len(common)}
        for label, subset in (("all", ids), ("no_digits", common)):
            words = [len(normalize_text(old[i]["gold"]).split()) for i in subset]
            errors = {}
            for name, source, key in (("v3", old, "gigaam"), ("v4", new, "gigaam"), ("whisper", new, "whisper")):
                errors[name] = [edit_distance(normalize_text(source[i][key]).split(), normalize_text(source[i]["gold"]).split()) for i in subset]
            block = {"words": sum(words)}
            for name, values in errors.items():
                low, high = interval(list(zip(values, words)))
                block[name] = {"wer": sum(values) / sum(words), "ci95": [low, high]}
            block["v4_vs_v3"] = dict(zip(("point", "low", "high"), paired(errors["v3"], errors["v4"])))
            block["whisper_to_v4"] = sum(errors["whisper"]) / sum(errors["v4"])
            result[label] = block
        result["tails"] = {
            "v3": sum(tail(old[i]["gigaam"], old[i]["gold"]) for i in ids),
            "v4": sum(tail(new[i]["gigaam"], new[i]["gold"]) for i in ids),
            "whisper": sum(tail(new[i]["whisper"], new[i]["gold"]) for i in ids),
            "v4_examples": sorted({normalize_text(new[i]["gigaam"]).split()[-1] for i in ids if tail(new[i]["gigaam"], new[i]["gold"])}),
        }
        report[dataset] = result
    out = HERE / "results" / "v3-vs-v4.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
