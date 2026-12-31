#!/usr/bin/env python3
"""Имена говорящих по самому разговору — без пересчёта звука.

Запуск:
    <python из .venv> scripts/name_speakers.py КАТАЛОГ [--people "Вера Ким, Тимур"]
    <python из .venv> scripts/name_speakers.py КАТАЛОГ --apply ОТВЕТ.json

Без `--apply` печатает реплики, где кто-то представился или к кому-то
обратились. По ним агент решает, кто за какой меткой, и отдаёт ответ списком:

    [{"speaker": 2, "name": "Вера", "quote": "Вера, а ты что думаешь"}]

Файл `-` — ответ со стандартного ввода. Метка подписывается, только если цитата
дословно есть в расшифровке и доказывает имя; остальное вернётся в `refused` с
причиной — это вопросы человеку. Имена и цитаты запоминаются в manifest.json
(`speaker_names`, `speaker_name_evidence`). Имя, известное от человека, ставит
rename_speakers.py: ему доказательства не нужны.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audio_transcription.exiting import exit_after_flush  # noqa: E402
from audio_transcription.models import Segment  # noqa: E402
from audio_transcription.render import rename_speakers  # noqa: E402
from audio_transcription.speaker_names import check, clues  # noqa: E402


def _speaker(value: object) -> str:
    text = str(value).strip().lower().removeprefix("спикер").strip()
    return f"speaker_{int(text)}" if text.isdigit() else text


def _proposals(source: str) -> list[dict[str, str]]:
    text = sys.stdin.read() if source == "-" else Path(source).expanduser().read_text(encoding="utf-8")
    items = json.loads(text)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("Ответ — список объектов {speaker, name, quote}")
    missing = [key for item in items for key in ("speaker", "name", "quote") if not str(item.get(key) or "").strip()]
    if missing:
        raise ValueError(f"В ответе не хватает поля {missing[0]}")
    return [
        {"speaker": _speaker(item["speaker"]), "name": " ".join(str(item["name"]).split()), "quote": str(item["quote"])}
        for item in items
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Назвать говорящих по обращениям и самопредставлениям")
    parser.add_argument("output", type=Path, help="Каталог результата transcribe.py --diarize")
    parser.add_argument("--people", default="", help="Участники через запятую, если пользователь их назвал")
    parser.add_argument("--apply", metavar="ОТВЕТ.json", help="Проверить ответ и подписать метки; - — stdin")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    manifest_path = output / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored = json.loads((output / "segments.json").read_text(encoding="utf-8"))
        segments = [Segment.from_dict(item) for item in stored["readable"]]
        named = {key: name for key, name in (manifest.get("speaker_names") or {}).items() if name}
        labels = sorted({speaker for segment in segments for speaker in segment.speakers} - {"unknown"})
        if not labels:
            raise ValueError("В этой расшифровке нет разметки по говорящим: запускали без --diarize")
        if args.apply is None:
            people = [name.strip() for name in args.people.split(",") if name.strip()]
            result = {
                "unnamed": [label for label in labels if label not in named],
                "named": named,
                "clues": clues(segments, people),
            }
        else:
            accepted, refused = check(segments, _proposals(args.apply), named)
            if accepted:
                rename_speakers(
                    output,
                    {item["speaker"]: item["name"] for item in accepted},
                    evidence={
                        item["speaker"]: {"name": item["name"], "quote": item["quote"], "start": item["start"]}
                        for item in accepted
                    },
                )
            result = {"applied": accepted, "refused": refused}
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    exit_after_flush(main())
