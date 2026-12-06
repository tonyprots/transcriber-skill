#!/usr/bin/env python3
"""GigaAM v3 и v4 по протоколу Сбера (evaluation.md) на открытых наборах.

Цель — проверить саму установку: если наш ONNX-v4 через onnx-asr повторяет
опубликованные WER Сбера, то модель загружена и запущена правильно, и
расхождения на личном корпусе объясняются методикой, а не сборкой.

Модели — четыре головы через onnx-asr (коммит bfb74a8, колесо в vendor/wheels), каждая фраза целиком,
без VAD и без конвейера: v3/v4 × сырая RNN-T / E2E RNN-T.

Нормализация `sber` — по их протоколу: регистр, ё/е, пунктуация, затем
словарь эквивалентов русское ↔ английское (`word_substitutions.tsv` из их
репозитория). Для E2E-голов цифры переводятся в слова (num2words): сырые
головы и эталоны Golos пишут числа словами, иначе E2E штрафуется за запись.

    .venv/bin/python experiments/gigaam-v4-public/eval_public.py --dataset golos-crowd --limit 600
    .venv/bin/python experiments/gigaam-v4-public/eval_public.py --report
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path.home() / ".cache/transcriber-eval/sber-protocol"
OUT = HERE / "results"
DATASETS = {
    "golos-crowd": ("sberdevices_golos_10h_crowd.parquet", "transcription"),
    "golos-farfield": ("sberdevices_golos_100h_farfield.parquet", "transcription"),
    "ruls": ("russian_librispeech.parquet", "text"),
}
MODELS = ["gigaam-v3-rnnt", "gigaam-v3-e2e-rnnt", "gigaam-v4-rnnt", "gigaam-v4-e2e-rnnt"]
# Опубликованные Сбером WER сырых RNN-T голов (evaluation.md, full-context).
PUBLISHED = {
    "golos-crowd": {"gigaam-v3-rnnt": 7.43, "gigaam-v4-rnnt": 4.56},
    "golos-farfield": {"gigaam-v3-rnnt": 4.97, "gigaam-v4-rnnt": 3.62},
    "ruls": {"gigaam-v3-rnnt": 5.77, "gigaam-v4-rnnt": 3.69},
}


def load_substitutions() -> list[tuple[list[str], list[str]]]:
    pairs = []
    for line in (HERE / "word_substitutions.tsv").read_text(encoding="utf-8").splitlines():
        canon, variant = line.split("\t")
        pairs.append((variant.split(), canon.split()))
    return sorted(pairs, key=lambda p: -len(p[0]))


SUBS = load_substitutions()


def digits_to_words(text: str) -> str:
    from num2words import num2words

    return re.sub(r"\d+", lambda m: " " + num2words(int(m.group()), lang="ru") + " ", text)


def basic(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.sub(r"[^0-9a-zа-я]+", " ", text).split()


def sber_norm(text: str, digits: bool = True) -> list[str]:
    words = basic(digits_to_words(text) if digits else text)
    out, i = [], 0
    while i < len(words):
        for variant, canon in SUBS:
            if words[i : i + len(variant)] == variant:
                out += canon
                i += len(variant)
                break
        else:
            out.append(words[i])
            i += 1
    return out


def distance(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, other in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (word != other))
    return row[-1]


def items(dataset: str, limit: int | None, seed: int) -> list[dict]:
    import pyarrow.parquet as pq
    import soundfile as sf

    name, text_col = DATASETS[dataset]
    table = pq.read_table(DATA / name)
    rows = table.to_pylist()
    rows = [r for r in rows if r[text_col] and r[text_col].strip()]
    random.Random(seed).shuffle(rows)
    rows = rows[:limit] if limit else rows
    out = []
    for index, row in enumerate(rows):
        audio = row["audio"]
        wave, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if rate != 16000:
            raise ValueError(f"{dataset}: частота {rate}")
        out.append({"id": audio.get("path") or f"{dataset}-{index}", "ref": row[text_col], "wave": wave})
    return out


def run(dataset: str, limit: int | None, seed: int, models: list[str]) -> None:
    import onnx_asr

    OUT.mkdir(exist_ok=True)
    data = items(dataset, limit, seed)
    seconds = sum(len(x["wave"]) for x in data) / 16000
    print(f"{dataset}: {len(data)} фраз, {seconds / 60:.1f} мин", flush=True)
    for model_name in models:
        path = OUT / f"{dataset}.{model_name}.jsonl"
        done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
        todo = [x for x in data if x["id"] not in done]
        if not todo:
            continue
        model = onnx_asr.load_model(model_name, providers=["CPUExecutionProvider"])
        started = time.monotonic()
        with path.open("a", encoding="utf-8") as fh:
            for x in todo:
                hyp = str(model.recognize(x["wave"], sample_rate=16000)).strip()
                fh.write(json.dumps({"id": x["id"], "ref": x["ref"], "hyp": hyp,
                                     "dur": round(len(x["wave"]) / 16000, 2)}, ensure_ascii=False) + "\n")
        print(f"  {model_name}: {time.monotonic() - started:.0f} с", flush=True)


def scored(path: Path, e2e: bool) -> list[tuple[int, int]]:
    rows = [json.loads(l) for l in path.open()]
    return {r["id"]: (distance(sber_norm(r["ref"]), sber_norm(r["hyp"], digits=e2e)), len(sber_norm(r["ref"])))
            for r in rows}


def bootstrap(pairs: list[tuple[int, int]], rounds: int = 2000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    e = np.array([p[0] for p in pairs]); w = np.array([p[1] for p in pairs])
    idx = rng.integers(0, len(pairs), (rounds, len(pairs)))
    rates = e[idx].sum(1) / w[idx].sum(1)
    return float(np.percentile(rates, 2.5)) * 100, float(np.percentile(rates, 97.5)) * 100


def paired(a: dict, b: dict, rounds: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """Относительная разница WER b к a (−35 % = b на 35 % лучше) с 95 % интервалом."""
    keys = sorted(set(a) & set(b))
    ea = np.array([a[k][0] for k in keys]); eb = np.array([b[k][0] for k in keys]); w = np.array([a[k][1] for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (rounds, len(keys)))
    rel = eb[idx].sum(1) / np.maximum(ea[idx].sum(1), 1) - 1
    return (eb.sum() / max(ea.sum(), 1) - 1) * 100, float(np.percentile(rel, 2.5)) * 100, float(np.percentile(rel, 97.5)) * 100


def report() -> None:
    print("| Набор | Модель | Фраз | WER, % [95 %] | Сбер, % |")
    print("|---|---|---|---|---|")
    for dataset in DATASETS:
        res = {}
        for m in MODELS:
            path = OUT / f"{dataset}.{m}.jsonl"
            if path.exists():
                res[m] = scored(path, e2e="e2e" in m)
        for m, rows in res.items():
            e = sum(v[0] for v in rows.values()); w = sum(v[1] for v in rows.values())
            lo, hi = bootstrap(list(rows.values()))
            pub = PUBLISHED.get(dataset, {}).get(m, "")
            print(f"| {dataset} | {m} | {len(rows)} | {100 * e / w:.2f} [{lo:.2f}–{hi:.2f}] | {pub} |")
        for a, b in (("gigaam-v3-rnnt", "gigaam-v4-rnnt"), ("gigaam-v3-e2e-rnnt", "gigaam-v4-e2e-rnnt")):
            if a in res and b in res:
                d, lo, hi = paired(res[a], res[b])
                print(f"| {dataset} | {b} к {a} | | {d:+.1f} % [{lo:+.1f}…{hi:+.1f}] | |")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model", action="append")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.dataset:
        run(args.dataset, args.limit, args.seed, args.model or MODELS)
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
