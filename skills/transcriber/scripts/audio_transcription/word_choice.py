"""Места, где слово можно выбрать по смыслу фразы, и внесение выбранного.

Модели услышали разное, и решает не звук, а смысл: «мастер вернулся с точилкой»
против «с отчилкой». Сплошная подстановка второй модели портит текст
(`references/decisions.md`), поэтому выбирает агент, прочитав фразу, а скрипт
вносит только вариант, который проверяющая действительно написала. Числа,
отрицания, имена и названия сюда не попадают: смысл их не подскажет, а ошибка
меняет дело.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Iterable

from .fillers import is_filler_token
from .glossary import _disputed_match, _item_context, _trim
from .models import ReviewItem, Segment
from .phonetic import _ratio, _skeleton, phonetic_codes
from .reconcile import normalize_text

# Языки, на которых выбор по смыслу помогает (`experiments/word-choice`).
# Английского нет: там ухудшений вышло почти столько же, сколько улучшений.
LANGUAGES = frozenset({"ru"})
KINDS = frozenset({"substantive", "spelling"})
MAX_WORDS = 4
MAX_EXTRA_WORDS = 2
# Ниже спорят уже разные куски речи: сдвиг пары или выдумка одной из моделей.
MIN_SOUND = 0.5
# Сколько слов показывать с каждой стороны от спорного места.
CONTEXT_WORDS = 15
# Имя или название: большая буква либо латиница. В начале фразы большая буква
# ничего не говорит, но и пользы от этих мест в замере не было.
_PROPER = re.compile(r"[A-ZА-ЯЁa-z]")
# Числительное в любом падеже, порядковое и составное («двухлетний»), а ещё
# июнь с июлем: на слух они рядом, а из фразы дату не понять. Лишнее слово вроде
# «первенства» здесь не беда: место просто останется в очереди.
_NUMERAL = re.compile(
    r".*\d.*|\w+надцат\w*|"
    # Начала, после которых годится любое окончание.
    r"(?:нол|нул|перв|двух|двес|двумст|двадц|трет|трех|трем|трид|трист|четыр|четвер|пять|пяти|"
    r"шесть|шести|седьм|семи(?!нар|т)|восем|восьм|девят|девян|десят|сорок|сотн|тысяч|миллион|миллиард|"
    r"триллион|полов|полтор|июн|июл)\w*|"
    # Короткие основы — только своими формами: «однако», «двор», «семья» не числа.
    r"од(?:ин|н(?:а|о|и|у|ой|ою|ого|ому|ом|им|их|ими))|дв(?:а|е|ум|умя|ое|оих|оим|оими)|"
    r"об(?:а|е|оих|оим|оими|еих|еим|еими)|втор(?:ой|ая|ое|ые|ого|ому|ым|ом|ых|ую|ыми)|"
    r"тр(?:и|ое|оих|оим|оими)|(?:пят|шест)(?:ый|ой|ая|ое|ые|ого|ому|ым|ом|ых|ую|ыми|еро|ерых|ерым)|"
    r"сем(?:ь|ью|еро|ерых|ерым|ьсот|ьдесят\w*|ьюст\w+)|ст(?:о|а)|сот(?:ый|ая|ое|ые|ого|ому|ым|ом|ых|ую|ен)"
)
_NEGATIONS = frozenset(
    "не ни нет нету без нельзя никто ничто ничего никогда нигде никак никакой никакая никакие".split()
)
_NEGATIVE_PREFIXES = ("не", "ни", "без", "бес")


@dataclass(frozen=True)
class Choice:
    """Место: что написано в тексте и что вместо этого услышала проверяющая."""

    segment: int
    start: float
    position: int
    heard: str
    variant: str
    kind: str


def _bare(span: str) -> str:
    """Фрагмент без паразитов и пунктуации по краям."""
    words = span.split()
    while words and (not _trim(words[0]) or is_filler_token(words[0])):
        words.pop(0)
    while words and (not _trim(words[-1]) or is_filler_token(words[-1])):
        words.pop()
    return _trim(" ".join(words))


def _tokens(text: str) -> list[str]:
    return [_trim(word).casefold().replace("ё", "е") for word in text.split()]


def _negations(words: list[str]) -> list[str]:
    return [word for word in words if word in _NEGATIONS]


def _flips_meaning(heard: list[str], variant: list[str]) -> bool:
    """«Работает» / «не работает», «правильно» / «неправильно», «ни» / «не»."""
    if _negations(heard) != _negations(variant):
        return True
    return any(
        long == prefix + short
        for one, other in ((heard, variant), (variant, heard))
        for long in one
        for short in other
        for prefix in _NEGATIVE_PREFIXES
    )


def _sound(left: str, right: str) -> float:
    return max(
        (
            min(_ratio(_skeleton(one), _skeleton(other)), _ratio(one, other))
            for one in phonetic_codes(normalize_text(left))
            for other in phonetic_codes(normalize_text(right))
        ),
        default=0.0,
    )


def find_choices(segments: list[Segment], items: Iterable[ReviewItem], language: str) -> list[Choice]:
    """Места, где выбор за смыслом, порядком записи."""
    if language not in LANGUAGES:
        return []
    found: list[Choice] = []
    for item in sorted(items, key=lambda entry: entry.start):
        heard, variant = _bare(item.primary_span), _bare(item.verifier_span)
        if item.kind not in KINDS or not heard or not variant:
            continue
        ours, theirs = _tokens(heard), _tokens(variant)
        if max(len(ours), len(theirs)) > MAX_WORDS or abs(len(ours) - len(theirs)) > MAX_EXTRA_WORDS:
            continue
        if normalize_text(heard).replace(" ", "") == normalize_text(variant).replace(" ", ""):
            continue
        if _PROPER.search(heard + variant) or _flips_meaning(ours, theirs):
            continue
        if any(_NUMERAL.fullmatch(part) for word in ours + theirs for part in word.split("-")):
            continue
        if _sound(heard, variant) < MIN_SOUND:
            continue
        words = item.primary_span.split()
        size = len(heard.split())
        at = next(i for i in range(len(words)) if _trim(" ".join(words[i : i + size])) == heard)
        for index, segment in enumerate(segments):
            if not segment.start <= item.start < segment.end:
                continue
            match = _disputed_match(segment.text, heard, _item_context(item, at, at + size))
            if match is None:
                continue
            if not any(choice.segment == index and choice.position == match.start() for choice in found):
                found.append(Choice(index, item.start, match.start(), heard, variant, item.kind))
            break
    return found


def in_context(segments: list[Segment], choice: Choice) -> str:
    """Место внутри фразы: `… вернулся с [[отчилкой]] и начал …`.

    Окно распознавания режет речь где придётся, поэтому у края сегмента
    слова берутся и из соседнего.
    """
    text = segments[choice.segment].text
    around = [" ".join(item.text for item in part) for part in (
        segments[max(0, choice.segment - 1) : choice.segment],
        segments[choice.segment + 1 : choice.segment + 2],
    )]
    before = f"{around[0]} {text[: choice.position]}".split(" ")
    after = f"{text[choice.position + len(choice.heard) :]} {around[1]}".split(" ")
    return (
        " ".join(before[-CONTEXT_WORDS - 1 :]) + f"[[{choice.heard}]]" + " ".join(after[: CONTEXT_WORDS + 1])
    ).strip()


def apply_choices(segments: list[Segment], choices: Iterable[Choice]) -> list[Segment]:
    """Текст с выбранными вариантами; порядок справа налево, чтобы места не съезжали."""
    texts = [segment.text for segment in segments]
    for choice in sorted(choices, key=lambda item: (item.segment, item.position), reverse=True):
        text, end = texts[choice.segment], choice.position + len(choice.heard)
        if text[choice.position : end] != choice.heard:
            raise ValueError(f"Текст изменился: на месте «{choice.heard}» его больше нет")
        texts[choice.segment] = text[: choice.position] + choice.variant + text[end:]
    return [replace(segment, text=text) for segment, text in zip(segments, texts)]
