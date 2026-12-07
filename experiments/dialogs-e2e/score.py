#!/usr/bin/env python3
"""Оценка прогонов runs/: cpWER и WER по эталону реплик, DER по reference.rttm.

Запуск: ~/.venvs/diar-eval/bin/python experiments/dialogs-e2e/score.py
(нужны meeteval и pyannote.metrics; в зависимости скилла они не входят).
cpWER сравнивает текст каждого найденного голоса с текстом каждого настоящего
при лучшем сопоставлении; WER — тот же текст одним потоком в порядке речи.
Разница cpWER − WER — цена ошибок «кто сказал». DER с допуском 0,5 с на границах.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from meeteval.wer import cp_word_error_rate
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

HERE = Path(__file__).resolve().parent


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е")))


def main() -> int:
    for run in sorted((HERE / "runs").iterdir()):
        totals, rows = defaultdict(float), []
        metric = DiarizationErrorRate(collar=0.5, skip_overlap=False)
        exact = 0
        for out in sorted(run.iterdir()):
            if not (out / "segments.json").exists():
                continue
            reference = json.loads((HERE / "corpus" / out.name / "reference.json").read_text(encoding="utf-8"))
            readable = json.loads((out / "segments.json").read_text(encoding="utf-8"))["readable"]
            ref_by, hyp_by = defaultdict(list), defaultdict(list)
            for turn in reference:
                ref_by[turn["speaker"]].append(turn["text"])
            for item in readable:
                hyp_by[item["speakers"][0] if item.get("speakers") else "unknown"].append(item["text"])
            cp = cp_word_error_rate([normalize(" ".join(v)) for v in ref_by.values()],
                                    [normalize(" ".join(v)) for v in hyp_by.values()])
            plain = cp_word_error_rate([normalize(" ".join(t["text"] for t in reference))],
                                       [normalize(" ".join(i["text"] for i in readable))])
            ref_ann, hyp_ann = Annotation(), Annotation()
            for turn in reference:
                ref_ann[Segment(turn["start"], turn["end"])] = turn["speaker"]
            for item in readable:
                if item.get("speakers"):
                    hyp_ann[Segment(item["start"], item["end"])] = item["speakers"][0]
            der = metric(ref_ann, hyp_ann)
            exact += len(hyp_by) == len(ref_by)
            seconds = float((out / "time.txt").read_text()) if (out / "time.txt").exists() else 0.0
            length = reference[-1]["end"]
            totals["cp"] += cp.errors
            totals["plain"] += plain.errors
            totals["words"] += cp.length
            totals["seconds"] += seconds
            totals["audio"] += length
            rows.append(f"  {out.name}: cpWER {cp.error_rate:.1%}, WER {plain.error_rate:.1%}, DER {der:.1%}, "
                        f"голосов {len(hyp_by)}, {length / 60:.1f} мин")
        if rows:
            print(f"{run.name}: cpWER {totals['cp'] / totals['words']:.1%}, WER {totals['plain'] / totals['words']:.1%}, "
                  f"DER {abs(metric):.1%}, число голосов верно {exact}/{len(rows)}, слов {totals['words']:.0f}")
            print("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
