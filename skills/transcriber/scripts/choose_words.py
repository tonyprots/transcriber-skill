#!/usr/bin/env python3
"""Выбор слова по смыслу фразы там, где модели услышали разное.

Запуск:
    <python из .venv> scripts/choose_words.py КАТАЛОГ
    <python из .venv> scripts/choose_words.py КАТАЛОГ --apply ОТВЕТ.json

Без `--apply` печатает пронумерованные места: что стоит в тексте и что услышала
проверяющая модель:

    12. [00:03:14.200] … мастер вернулся с [[отчилкой]] и начал … → точилкой

Агент читает фразы и отвечает списком мест, где второй вариант лучше:

    [{"id": 12, "take": "точилкой"}]

Файл `-` — ответ со стандартного ввода. Вносится только вариант, который
проверяющая действительно написала: `take` должен совпасть с ним дословно,
остальное вернётся в `refused`. Ответ — полный список: повторный запуск заменяет
прежний выбор, пустой список `[]` возвращает исходный текст.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audio_transcription.exiting import exit_after_flush  # noqa: E402
from audio_transcription.render import choose_words, format_timestamp, load_result, word_choices  # noqa: E402
from audio_transcription.word_choice import Choice, in_context  # noqa: E402


def _answer(source: str) -> list[dict[str, Any]]:
    text = sys.stdin.read() if source == "-" else Path(source).expanduser().read_text(encoding="utf-8")
    items = json.loads(text)
    if not isinstance(items, list) or not all(isinstance(item, dict) and {"id", "take"} <= item.keys() for item in items):
        raise ValueError("Ответ — список объектов {id, take}")
    return items


def _check(choices: list[Choice], answer: list[dict[str, Any]]) -> tuple[list[Choice], list[dict[str, Any]]]:
    """Номер и вариант вместе: сдвиг нумерации иначе внёс бы слово в чужую фразу."""
    by_number = {str(number): choice for number, choice in enumerate(choices, 1)}
    taken: dict[str, Choice] = {}
    refused = []
    for item in answer:
        number, variant = str(item["id"]).strip(), str(item["take"]).strip()
        choice = by_number.get(number)
        if choice is None:
            refused.append({**item, "reason": "места с таким номером нет"})
        elif variant != choice.variant:
            refused.append({**item, "reason": f"проверяющая написала «{choice.variant}»"})
        else:
            taken[number] = choice
    return list(taken.values()), refused


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Выбрать слово по смыслу фразы, где модели разошлись")
    parser.add_argument("output", type=Path, help="Каталог результата transcribe.py")
    parser.add_argument("--apply", metavar="ОТВЕТ.json", help="Внести выбранные варианты; - — stdin")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    try:
        heard, choices = word_choices(*load_result(output))
        if args.apply is None:
            for number, choice in enumerate(choices, 1):
                print(f"{number}. [{format_timestamp(choice.start)}] {in_context(heard, choice)} → {choice.variant}")
            if not choices:
                print("Выбирать нечего: таких мест нет, либо запись не русская, либо режим не max", file=sys.stderr)
            return 0
        taken, refused = _check(choices, _answer(args.apply))
        # Ответ, где не подошло ничего, — ошибка в номерах, а не просьба всё вернуть.
        applied = [] if refused and not taken else choose_words(output, taken)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"applied": applied, "refused": refused}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    exit_after_flush(main())
