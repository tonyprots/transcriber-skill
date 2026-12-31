from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .audio import SAMPLE_RATE, MediaToolError
from .models import Correction, Diarization, Hypothesis, MediaInfo, ReviewItem, Section, Segment
from .reconcile import MINOR_KINDS, normalize_text
from .speaker_names import clues
from .word_choice import Choice, apply_choices, find_choices


def format_timestamp(seconds: float, *, srt: bool = False) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    separator = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


SpeakerNames = dict[str, str]


def parse_speaker_names(text: str) -> SpeakerNames:
    """`1=Антон,2=Мария` → {"speaker_1": "Антон", "speaker_2": "Мария"}.

    Номер тот же, что в «Спикер 1» готовой расшифровки: по нему имя и
    назначают, прочитав текст. `unknown=…` переименовывает неразмеченную речь.
    """
    names: SpeakerNames = {}
    for part in filter(None, (item.strip() for item in text.split(","))):
        key, separator, name = part.partition("=")
        key, name = key.strip(), name.strip()
        if not separator or not key or not name:
            raise ValueError(f"Имя спикера задаётся как НОМЕР=ИМЯ, а не «{part}»")
        if key.isdigit():
            key = f"speaker_{int(key)}"
        elif key.lower() in {"unknown", "неизвестный"}:
            key = "unknown"
        elif not (key.startswith("speaker_") and key[8:].isdigit()):
            raise ValueError(f"Непонятный номер спикера: «{key}»; ожидался 1, 2, … или unknown")
        names[key] = name
    if not names:
        raise ValueError("Не задано ни одного имени спикера")
    return names


def _speaker_name(identifier: str, names: SpeakerNames | None = None) -> str:
    if names and identifier in names:
        return names[identifier]
    if identifier == "unknown":
        return "Неизвестный спикер"
    if identifier.startswith("speaker_") and identifier[8:].isdigit():
        return f"Спикер {int(identifier[8:])}"
    return identifier


def _speaker_prefix(segment: Segment, names: SpeakerNames | None = None) -> str:
    if not segment.speakers:
        return ""
    # Одно имя у двух меток — один человек: так склеивают голос, который
    # диаризация раздвоила (`rename_speakers.py 1=Антон,3=Антон`). Без этого
    # выходило «Перекрытие (Антон + Антон)».
    people = list(dict.fromkeys(_speaker_name(item, names) for item in segment.speakers))
    label = " + ".join(people)
    return f"{label}: " if len(people) == 1 else f"Перекрытие ({label}): "


def _markdown(segments: list[Segment], title: str, names: SpeakerNames | None = None) -> str:
    lines = [f"# {title}", ""]
    for segment in segments:
        prefix = _speaker_prefix(segment, names)
        lines.append(f"[{format_timestamp(segment.start)}] {prefix}{segment.text.strip()}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _srt(segments: list[Segment], names: SpeakerNames | None = None) -> str:
    blocks = []
    for index, segment in enumerate(segments, start=1):
        blocks.append(
            "\n".join(
                [
                    str(index),
                    f"{format_timestamp(segment.start, srt=True)} --> {format_timestamp(segment.end, srt=True)}",
                    f"{_speaker_prefix(segment, names)}{segment.text.strip()}",
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _vtt(segments: list[Segment], names: SpeakerNames | None = None) -> str:
    blocks = ["WEBVTT"]
    for segment in segments:
        blocks.append(
            "\n".join(
                [
                    f"{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}",
                    f"{_speaker_prefix(segment, names)}{segment.text.strip()}",
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


# Сколько строк раздела разворачивать. На диктовке в 8 минут было 67 мест
# «Слушать», на встрече в 15 минут — 247 (2026-10-01); дальше первых сорока
# строк их не читал ни человек, ни агент. Остальное не пропадает: все места
# лежат в `segments.json` → `review_items`.
REVIEW_SECTION_LIMIT = 25


def _pair_key(item: ReviewItem) -> tuple[str, ...] | None:
    if item.primary_span or item.verifier_span:
        key = (normalize_text(item.primary_span), normalize_text(item.verifier_span))
    else:
        key = tuple(normalize_text(token) for token in item.differing_tokens)
    # Место без пары («низкая уверенность модели») ни с чем не сводится.
    return key if any(key) else None


def _folded(items: list[ReviewItem]) -> list[list[ReviewItem]]:
    """Одинаковые пары — одной строкой со всеми метками времени.

    Повтор уже показанной пары тратил лимит в 25 строк: в подсказках словаря
    так было 45 % строк. Место строки — по старшему весу, затем по первой
    метке. `segments.json` остаётся поштучным.
    """
    groups: dict[object, list[ReviewItem]] = {}
    for item in sorted(items, key=lambda current: current.start):
        key = _pair_key(item)
        groups.setdefault(key if key is not None else id(item), []).append(item)
    return sorted(
        groups.values(),
        key=lambda group: (-max(item.weight for item in group), group[0].start),
    )


def _limited(
    groups: list[list[ReviewItem]], heading: str
) -> tuple[list[list[ReviewItem]], str]:
    """Первые 25 строк; заголовок считает места, а не строки."""
    shown = groups[:REVIEW_SECTION_LIMIT]
    total = sum(len(group) for group in groups)
    visible = sum(len(group) for group in shown)
    if total == visible:
        return shown, f"## {heading} — {total}"
    return shown, f"## {heading} — {total}, здесь первые {visible}"


def _minute_ranges(items: list[ReviewItem]) -> str:
    minutes = sorted({int(item.start // 60) for item in items})
    ranges: list[list[int]] = []
    for minute in minutes:
        if ranges and minute == ranges[-1][1] + 1:
            ranges[-1][1] = minute
        else:
            ranges.append([minute, minute])
    return ", ".join(str(first) if first == last else f"{first}–{last}" for first, last in ranges)


def _rest_line(
    groups: list[list[ReviewItem]], shown: int, *, minutes: bool = False
) -> list[str]:
    rest = [item for group in groups[shown:] for item in group]
    if not rest:
        return []
    line = f"Ещё {len(rest)} — в `segments.json` → `review_items`."
    if minutes:
        # Хвост очереди без минут не прочесть вовсе: человек переслушивает
        # минутами, и «ещё 70» не говорит, куда мотать.
        line += f" Они на минутах: {_minute_ranges(rest)}."
    return ["", line]


# Виды мест, которые отчёт показывает отдельно от разделов расхождений.
LISTEN_KINDS = frozenset({"substantive", "window"})
STATUS_KINDS = frozenset({"unverified", "primary_gap"})


def review_counts(items: list[ReviewItem]) -> dict[str, int]:
    """Сколько мест в каждом разделе `review-needed.md`.

    Один `review_count` смешивал всё: на встрече mts-link он был 317 при
    95 местах «Слушать», а на диктовке без проверяющей — 39 окон «verifier
    недоступен». Агенту нужно число мест, которые стоит слушать, — `listen`.
    """
    kinds = Counter(item.kind for item in items)
    return {
        "listen": sum(kinds[kind] for kind in LISTEN_KINDS),
        "spelling": kinds["spelling"],
        "dropped": kinds["verifier_only"],
        "minor": sum(kinds[kind] for kind in MINOR_KINDS),
        "taken": kinds["verifier_canonical"],
        "unverified": kinds["unverified"],
        "primary_gap": kinds["primary_gap"],
    }


def _review_sections(items: list[ReviewItem]) -> list[str]:
    """Очередь порядком важности, а не порядком записи.

    Элемент очереди — разошедшееся место, а не окно: слушать нужно секунду, а
    не двадцать. Сначала идёт то, где модели услышали разные слова, потом
    разное написание одного слова, и одной строкой — мелочь вроде «uh».
    """
    minor = [item for item in items if item.kind in MINOR_KINDS]
    spelling = [item for item in items if item.kind == "spelling"]
    listen = _folded([item for item in items if item.kind in LISTEN_KINDS])
    lines: list[str] = []
    if listen:
        shown, heading = _limited(listen, "Слушать")
        lines.extend(
            [
                heading,
                "",
                "Сверху те места, где расхождение длиннее: одно слово может "
                "оказаться опечаткой, развалившаяся фраза — потерянной мыслью. "
                "Метка времени внутри окна оценена по позиции слова.",
                "",
            ]
        )
        lines.extend(_review_line(group) for group in shown)
        lines.extend(_rest_line(listen, len(shown), minutes=True))
        lines.append("")
    if spelling:
        # Сначала самые весомые, показываются — порядком записи.
        spelling_groups = _folded(spelling)
        shown, heading = _limited(spelling_groups, "То же слово записано иначе")
        lines.extend(
            [
                heading,
                "",
                "Слушать нечего: модели согласны, что слово прозвучало, и "
                "расходятся в написании. Отсюда берутся записи словаря.",
                "",
            ]
        )
        lines.extend(
            _review_line(group) for group in sorted(shown, key=lambda group: group[0].start)
        )
        lines.extend(_rest_line(spelling_groups, len(shown)))
        lines.append("")
    if minor:
        lines.extend(
            [
                f"## Мелкие расхождения — {len(minor)}",
                "",
                "Слова-паразиты, разная запись чисел («Q4» против «Q four») и "
                "типовые выдумки проверяющей («Продолжение следует...»). "
                "В отчёт не разворачиваются, но лежат целиком в `segments.json`.",
                "",
            ]
        )
    return lines


def _stamps(starts: list[float]) -> str:
    return ", ".join(f"[{format_timestamp(start)}]" for start in starts)


def _times(count: int) -> str:
    return f" (×{count})" if count > 1 else ""


def _review_line(group: list[ReviewItem]) -> str:
    item = group[0]
    difference = ", ".join(item.differing_tokens) or item.reason.split(": ", 1)[-1]
    context = item.readable_text.strip()
    line = f"- {_stamps([member.start for member in group])} {difference}{_times(len(group))}"
    return f"{line} — в контексте: {context}" if context else line


def _speaker_section(doubts: list[dict[str, Any]], names: SpeakerNames | None = None) -> list[str]:
    if not doubts:
        return []
    lines = [
        f"## Кто говорит: проверить — {len(doubts)}",
        "",
        "Голос этих реплик ближе к другой метке, чем к своей. Метки в тексте "
        "прежние: сигнал ошибается примерно в одном случае из четырёх. Чужие "
        "слова под этими метками не цитируйте без проверки.",
        "",
    ]
    for item in doubts:
        own = " + ".join(_speaker_name(speaker, names) for speaker in item["speakers"])
        text = item["text"] if len(item["text"]) <= 120 else item["text"][:120].rstrip() + "…"
        lines.append(
            f"- [{format_timestamp(item['start'])}] подписано «{own}», голос ближе к "
            f"«{_speaker_name(item['closer_to'], names)}»: {text}"
        )
    return [*lines, ""]


def _review_markdown(
    items: list[ReviewItem],
    suggestions: list[dict[str, Any]],
    learned: dict[str, Any] | None = None,
    corrections: list[Correction] | None = None,
    speaker_doubts: list[dict[str, Any]] | None = None,
    names: SpeakerNames | None = None,
) -> str:
    lines = ["# Требует проверки", ""]
    unverified = [item for item in items if item.kind == "unverified"]
    if unverified:
        # Одной строкой и первой: без проверяющей очередь пуста не потому,
        # что модели согласны, а потому, что сверять было не с чем.
        cause = unverified[0].reason.split(": ", 1)[-1]
        lines.extend(
            [
                f"Не сверено: проверяющая остановлена ({cause}); окон без сверки — "
                f"{len(unverified)}, текст только от основной модели.",
                "",
            ]
        )
    taken = [item for item in corrections or [] if item.rule == "verifier_canonical"]
    # Включившаяся замена — первое, что человек должен увидеть: дальше она
    # будет молча применяться к каждой расшифровке, и «молча» здесь опаснее
    # любого расхождения в очереди.
    promoted = list((learned or {}).get("promoted", []))
    if promoted:
        lines.extend(
            [
                "## Скилл начал заменять",
                "",
                "Термины повторились в нескольких записях, и с этого прогона "
                "скилл правит их сам. Если написание неверно — поправьте запись "
                f"в {(learned or {}).get('path') or 'словаре скилла'}, ручная "
                "правка сильнее автоматики.",
                "",
            ]
        )
        lines.extend(f"- {term}" for term in promoted)
        lines.append("")
    if taken:
        # Правка текста по второй модели — то же «молча», что и включённая
        # замена, поэтому стоит наверху, а не теряется среди расхождений.
        lines.extend(
            [
                f"## Взято у проверяющей — {len(taken)}",
                "",
                "Модели разошлись, и проверяющая написала термин так, как он "
                "записан в словаре, а основная — похожее по звучанию. В тексте "
                "стоит термин; в очередь эти места не попали.",
                "",
            ]
        )
        lines.extend(
            f"- [{format_timestamp(item.start)}] «{item.before}» → {item.after}" for item in taken
        )
        lines.append("")
    gaps = sorted((item for item in items if item.kind == "primary_gap"), key=lambda item: item.start)
    if gaps:
        # Без лимита: таких окон единицы, и каждое — дыра в тексте, а не спор.
        lines.extend(
            [
                f"## Окна без текста основной модели — {len(gaps)}",
                "",
                "Основная модель не распознала окно или распознала его часть, даже "
                "разрезав пополам. Текста здесь может не хватать — это место переслушать.",
                "",
            ]
        )
        lines.extend(
            f"- [{format_timestamp(item.start)}–{format_timestamp(item.end)}] "
            + (
                f"распознано частично: {item.readable_text.strip()}"
                if item.readable_text.strip()
                else "не распознано"
            )
            for item in gaps
        )
        lines.append("")
    dropped = sorted(
        (item for item in items if item.kind == "verifier_only"), key=lambda item: item.start
    )
    if dropped:
        # Текст здесь не правится (вставка у проверяющей на эталоне вредит),
        # но выпавшее название меняет смысл фразы — поэтому место наверху.
        lines.extend(
            [
                f"## Возможно, выпало из текста — {len(dropped)}",
                "",
                "Здесь у основной модели пусто, а проверяющая услышала название или "
                "термин словаря. В текст это не вставлено: проверяющая иногда "
                "дописывает то, чего не было. ∅ — место пропуска.",
                "",
            ]
        )
        lines.extend(
            f"- [{format_timestamp(item.start)}] «{item.verifier_span.strip()}» — в контексте: "
            f"{item.readable_text.strip()}"
            for item in dropped
        )
        lines.append("")
    lines.extend(_speaker_section(speaker_doubts or [], names))
    items = [
        item
        for item in items
        if item.kind not in {"verifier_canonical", "verifier_only"} | STATUS_KINDS
    ]
    if not items and not suggestions:
        if promoted or taken or dropped or gaps or unverified or speaker_doubts:
            return "\n".join(lines).rstrip() + "\n"
        return "# Требует проверки\n\nРасхождений между гипотезами не найдено.\n"
    lines.extend(_review_sections(items))
    if suggestions:
        lines.extend(["## Возможные термины из словаря", ""])
        same: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for suggestion in suggestions:
            key = (normalize_text(suggestion["heard"]), normalize_text(suggestion["canonical"]))
            same.setdefault(key, []).append(suggestion)
        for group in same.values():
            first = group[0]
            lines.append(
                f"- {_stamps([float(member['start']) for member in group])} "
                f"«{first['heard']}» → «{first['canonical']}» "
                f"(сходство {float(first['similarity']):.1%}){_times(len(group))}"
            )
    waiting = list((learned or {}).get("pending", []))
    if waiting:
        lines.extend(
            [
                "",
                "## Правильное написание знает только человек",
                "",
                "Термин слышно, но правильно его не написала ни одна модель. "
                "Скилл запомнил варианты и ждёт: назовите написание — и он "
                "начнёт его держать.",
                "",
            ]
        )
        lines.extend(f"- {term}" for term in waiting)
    return "\n".join(lines).rstrip() + "\n"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def ensure_output_available(output_dir: Path, *, overwrite: bool = False) -> Path:
    """Проверяет каталог результата до тяжёлой работы и возвращает нормальный путь.

    Проверка стоит и здесь, и в начале прогона: без ранней проверки отказ
    «каталог уже существует» приходил после всей расшифровки.
    """
    output_dir = output_dir.expanduser().resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() and not output_dir.is_dir():
        raise FileExistsError(f"Путь результата уже занят файлом: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Каталог уже существует: {output_dir}. "
            "Укажите пустой каталог или добавьте --overwrite."
        )
    return output_dir


def ensure_disk_space(
    work_dir: Path,
    duration_seconds: float | None,
    *,
    headroom_bytes: int = 2 * 1024**3,
) -> None:
    """Ставит отказ до расшифровки, а не после часа работы.

    Прогон 2026-09-04 умер на 92-м окне из 536, когда на диске осталось 140 МБ:
    воркер убило молча, а текст ошибки пришёл через 13 минут уборки. Тогда окна
    лежали на диске отдельными WAV и занимали три длительности записи; теперь
    на диске только prepared.wav — одна длительность при 16 кГц моно.
    """
    if duration_seconds is None:
        return
    needed = int(duration_seconds * SAMPLE_RATE * 2) + headroom_bytes
    free = shutil.disk_usage(work_dir).free
    if free < needed:
        raise MediaToolError(
            f"Мало места на диске: свободно {free / 1024**3:.1f} ГБ, "
            f"на запись длиной {duration_seconds / 60:.0f} мин нужно "
            f"{needed / 1024**3:.1f} ГБ вместе с запасом. "
            "Освободите место и повторите — кэш гипотез сохранится."
        )


def _write_texts(
    directory: Path,
    lexical_segments: list[Segment],
    readable_segments: list[Segment],
    *,
    scope: str,
    names: SpeakerNames | None,
) -> None:
    """Четыре файла, которые читает человек: в них и только в них живут имена."""
    # Про фрагмент говорит заголовок: без него таймкоды с 00:10:50
    # выглядят как потерянное начало записи.
    (directory / "verbatim.md").write_text(
        _markdown(lexical_segments, f"Дословная расшифровка{scope}", names), encoding="utf-8"
    )
    (directory / "readable.md").write_text(
        _markdown(readable_segments, f"Читаемая расшифровка{scope}", names), encoding="utf-8"
    )
    (directory / "subtitles.srt").write_text(_srt(readable_segments, names), encoding="utf-8")
    (directory / "subtitles.vtt").write_text(_vtt(readable_segments, names), encoding="utf-8")


def load_result(output_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """`manifest.json` и `segments.json` готового результата."""
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Нет manifest.json: {output_dir} — это не результат transcriber")
    return (
        json.loads(manifest_path.read_text(encoding="utf-8")),
        json.loads((output_dir / "segments.json").read_text(encoding="utf-8")),
    )


def _lexical_segments(output_dir: Path, stored: dict[str, Any]) -> list[Segment]:
    # До схемы 7 гипотезы лежали и в `segments.json`; теперь только в `raw.json`.
    hypotheses = stored.get("hypotheses") or json.loads(
        (output_dir / "raw.json").read_text(encoding="utf-8")
    )["hypotheses"]
    return [Segment.from_dict(item) for item in hypotheses[0]["segments"]]


def _scope(manifest: dict[str, Any]) -> str:
    section = (manifest.get("source") or {}).get("section")
    if not isinstance(section, dict):
        return ""
    return f" (фрагмент {Section(float(section['start']), float(section['end'])).label})"


def rename_speakers(
    output_dir: Path,
    names: SpeakerNames,
    *,
    evidence: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Переписывает готовый результат с именами вместо «Спикер N».

    Имена обычно известны только после чтения текста, поэтому пересборка
    идёт из `segments.json`, без пересчёта звука. Машинные файлы (`raw.json`,
    `segments.json`, `speakers.json`) хранят исходные метки: имя — подпись для
    человека, а не данные. Возвращает метки, которых в записи нет.

    `evidence` — цитаты, по которым имя нашёл `name_speakers.py`. Имя, заданное
    человеком поверх, цитату этой метки снимает: она больше ничего не доказывает.
    """
    output_dir = output_dir.expanduser().resolve()
    manifest, stored = load_result(output_dir)
    readable = [Segment.from_dict(item) for item in stored["readable"]]
    lexical = _lexical_segments(output_dir, stored)
    present = {speaker for segment in readable + lexical for speaker in segment.speakers}
    if not present:
        raise ValueError("В этой расшифровке нет разметки по говорящим: запускали без --diarize")
    before = manifest.get("speaker_names") or {}
    merged = {**before, **names}
    _write_texts(output_dir, lexical, readable, scope=_scope(manifest), names=merged)
    # Отчёт называет метки в одном разделе, остальное в нём от имён не зависит.
    doubts = stored.get("speaker_doubts") or []
    review = output_dir / "review-needed.md"
    if doubts and review.is_file():
        old, new = ("\n".join(_speaker_section(doubts, item)) for item in (before, merged))
        review.write_text(review.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    manifest["speaker_names"] = merged
    proofs = {key: item for key, item in (manifest.get("speaker_name_evidence") or {}).items() if key not in names}
    proofs |= evidence or {}
    manifest.pop("speaker_name_evidence", None)
    if proofs:
        manifest["speaker_name_evidence"] = proofs
    _write_json(output_dir / "manifest.json", manifest)
    return sorted(set(names) - present)


def word_choices(manifest: dict[str, Any], stored: dict[str, Any]) -> tuple[list[Segment], list[Choice]]:
    """Текст до выбора и места, где слово можно выбрать по смыслу.

    Считается всегда по исходному тексту: номера мест не съезжают после
    внесения, и второй ответ заменяет первый, а не ложится поверх.
    """
    heard = [Segment.from_dict(item) for item in stored.get("readable_heard") or stored["readable"]]
    items = [ReviewItem.from_dict(item) for item in stored.get("review_items") or []]
    language = (manifest.get("language_route") or {}).get("language") or ""
    return heard, _choices(heard, items, language, str(manifest.get("mode")))


def _choices(segments: list[Segment], items: list[ReviewItem], language: str, mode: str) -> list[Choice]:
    # У режима `fast` проверяющая лёгкая: выбор из её вариантов не замеряли.
    return find_choices(segments, items, language) if mode == "max" else []


def _chosen_section(chosen: list[dict[str, Any]]) -> list[str]:
    if not chosen:
        return []
    return [
        f"## Выбрано по смыслу — {len(chosen)}",
        "",
        "Модели услышали разное, прежнее слово к фразе не подходило, и агент взял "
        "вариант проверяющей. Звука он не слышал. Слева — что было в тексте.",
        "",
        *(f"- [{format_timestamp(item['start'])}] «{item['before']}» → «{item['after']}»" for item in chosen),
        "",
    ]


def choose_words(output_dir: Path, taken: list[Choice]) -> list[dict[str, Any]]:
    """Вносит выбранные по смыслу слова в готовый результат.

    `taken` — полный список: повторный вызов заменяет прежний выбор, пустой
    возвращает исходный текст. Он хранится в `segments.json` → `readable_heard`;
    `raw.json` не меняется.
    """
    output_dir = output_dir.expanduser().resolve()
    manifest, stored = load_result(output_dir)
    heard, _ = word_choices(manifest, stored)
    readable = apply_choices(heard, taken)
    before = manifest.get("chosen_words") or []
    chosen = [
        {"start": item.start, "before": item.heard, "after": item.variant}
        for item in sorted(taken, key=lambda choice: choice.start)
    ]
    _write_texts(
        output_dir,
        _lexical_segments(output_dir, stored),
        readable,
        scope=_scope(manifest),
        names=manifest.get("speaker_names") or {},
    )
    stored["readable"] = [segment.to_dict() for segment in readable]
    stored.pop("readable_heard", None)
    if chosen:
        stored["readable_heard"] = [segment.to_dict() for segment in heard]
    _write_json(output_dir / "segments.json", stored)
    review = output_dir / "review-needed.md"
    if review.is_file():
        title, _, rest = review.read_text(encoding="utf-8").partition("\n\n")
        old, new = ("".join(f"{line}\n" for line in _chosen_section(item)) for item in (before, chosen))
        review.write_text(f"{title}\n\n{new}{rest.removeprefix(old)}", encoding="utf-8")
    manifest["chosen_words"] = chosen
    _write_json(output_dir / "manifest.json", manifest)
    return chosen


def _name_clue_count(segments: list[Segment], names: SpeakerNames | None) -> int:
    unnamed = {speaker for segment in segments for speaker in segment.speakers} - {"unknown", *(names or {})}
    return len(clues(segments)) if unnamed else 0


def write_bundle(
    output_dir: Path,
    *,
    media: MediaInfo,
    hypotheses: list[Hypothesis],
    lexical_segments: list[Segment],
    readable_segments: list[Segment],
    review_items: list[ReviewItem],
    corrections: list[Correction],
    suggestions: list[dict[str, Any]],
    learned: dict[str, Any] | None = None,
    mode: str,
    offline: bool,
    route: dict[str, Any] | None = None,
    diarization: Diarization | None = None,
    warnings: list[str] | None = None,
    overwrite: bool = False,
    prepared_audio: Path | None = None,
    timings: dict[str, float] | None = None,
    generator: str | None = None,
    fillers_removed: int = 0,
    model_revisions: dict[str, str | None] | None = None,
    speaker_names: SpeakerNames | None = None,
    glossary_sources: dict[str, Any] | None = None,
    speaker_doubts: list[dict[str, Any]] | None = None,
) -> Path:
    output_dir = ensure_output_available(output_dir, overwrite=overwrite)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    try:
        raw = {
            "source": media.to_dict(),
            "hypotheses": [hypothesis.to_dict() for hypothesis in hypotheses],
            "review_items": [item.to_dict() for item in review_items],
            "corrections": [correction.to_dict() for correction in corrections],
            "glossary_suggestions": suggestions,
            "warnings": warnings or [],
            "language_route": route,
            "diarization": diarization.to_dict() if diarization else None,
        }
        files = [
            "manifest.json",
            "raw.json",
            "verbatim.md",
            "readable.md",
            "subtitles.srt",
            "subtitles.vtt",
            "segments.json",
            "glossary-audit.json",
            "review-needed.md",
        ]
        if prepared_audio is not None:
            files.append("prepared.wav")
        if diarization is not None:
            files.append("speakers.json")
        manifest = {
            "schema_version": 9,
            "generator": generator,
            "created_at": datetime.now().astimezone().isoformat(),
            "mode": mode,
            "offline": offline,
            "source": media.to_dict(),
            "models": [hypothesis.model for hypothesis in hypotheses],
            # Имя модели не определяет веса: репозиторий на хабе могут
            # перезалить, и тот же прогон даст другой текст. Здесь коммиты,
            # которыми посчитан результат: закреплённые в каталоге или, при
            # TRANSCRIBER_UNPIN и пропавшем с Hub коммите, фактические.
            "model_revisions": model_revisions or {},
            # Какие словари правили текст: свой словарь общий для всех
            # прогонов пользователя, и без этой строки не понять, откуда
            # взялась автозамена в чужой по теме записи.
            "glossary": glossary_sources,
            "language_route": route,
            # Всё, кроме взятого у проверяющей: и мелочь, и окна без сверки.
            # Оставлено для совместимости; по разделам — `review_counts`.
            "review_count": sum(item.kind != "verifier_canonical" for item in review_items),
            "review_counts": review_counts(review_items),
            "automatic_correction_count": len(corrections),
            "fillers_removed": fillers_removed,
            "warnings": warnings or [],
            "diarization_model": diarization.model if diarization else None,
            "speaker_count": len(diarization.speakers) if diarization else None,
            "speaker_names": speaker_names or {},
            # Реплики, чей голос ближе к чужой метке; сами они — в `segments.json`.
            "speaker_doubts": len(speaker_doubts or []),
            # Сколько реплик подсказывают имена ещё не подписанных меток:
            # ненулевое число — повод запустить `name_speakers.py`.
            "name_clues": _name_clue_count(readable_segments, speaker_names) if diarization else 0,
            # Места, где слово можно выбрать по смыслу фразы: ненулевое число —
            # повод запустить `choose_words.py`.
            "word_choices": len(
                _choices(readable_segments, review_items, str((route or {}).get("language") or ""), mode)
            ),
            "timings_seconds": timings or {},
            "files": files,
        }
        _write_json(staging / "manifest.json", manifest)
        _write_json(staging / "raw.json", raw)
        # Про фрагмент говорит заголовок: без него таймкоды с 00:10:50
        # выглядят как потерянное начало записи.
        _write_texts(
            staging,
            lexical_segments,
            readable_segments,
            scope=f" (фрагмент {media.section.label})" if media.section else "",
            names=speaker_names,
        )
        _write_json(
            staging / "segments.json",
            # Гипотезы моделей — только в `raw.json`: до схемы 7 здесь лежала
            # их полная копия, половина веса файла (180 КБ на 9 минут).
            {
                "readable": [segment.to_dict() for segment in readable_segments],
                "review_items": [item.to_dict() for item in review_items],
                "speaker_doubts": speaker_doubts or [],
            },
        )
        _write_json(
            staging / "glossary-audit.json",
            {
                "corrections": [correction.to_dict() for correction in corrections],
                "suggestions": suggestions,
                # Что скилл дописал в свой словарь на этой записи: без этого
                # блока автозамена, включившаяся сама, выглядела бы в отчёте
                # правкой без причины.
                "learned": learned,
            },
        )
        if diarization is not None:
            _write_json(staging / "speakers.json", diarization.to_dict())
        (staging / "review-needed.md").write_text(
            _review_markdown(review_items, suggestions, learned, corrections, speaker_doubts, speaker_names),
            encoding="utf-8",
        )
        if prepared_audio is not None:
            shutil.copy2(prepared_audio, staging / "prepared.wav")
        if output_dir.exists() and any(output_dir.iterdir()):
            archive = output_dir.with_name(
                f"{output_dir.name}.archive-{datetime.now():%Y%m%d-%H%M%S-%f}"
            )
            os.replace(output_dir, archive)
        if output_dir.exists():
            output_dir.rmdir()
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output_dir
