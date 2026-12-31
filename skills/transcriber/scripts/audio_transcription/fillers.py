"""Удаление филлеров из читаемой расшифровки.

Дословная гипотеза остаётся как есть; из readable убираются «э-э-э», «а-а»,
«хмм», «ам», «um» и подобные звуки, которые модель честно распознала, но
которые в читаемом тексте только мешают. Слово после убранного филлера в
начале предложения получает заглавную букву. Заодно расставляются пробелы,
которые GigaAM теряет у тире и кавычек.

В паузах, вздохах и шуме русской речи GigaAM слышит английские междометия:
«Mhm.», «Okay.», «Yeah.» — чаще всего последним предложением окна. На русском
маршруте снимаются и они (`strip_foreign_interjections`), в английской речи
остаются.
"""
from __future__ import annotations

import re

from .models import Segment

_TOKEN = re.compile(
    r"(?<![\w-])(?:э(?:-э)*|а(?:-а)+|и(?:-и)+|м(?:-м)+|м{2,}|х+м+|ам|эм+|uh+|um+|erm|hmm+)(?![\w-])",
    re.IGNORECASE,
)
# В других языках «um», «am», «ам» и «и» бывают словами (немецкое «um 8 Uhr»,
# португальское «um dia»): там снимаются только звуки, которые словом не бывают.
_TOKEN_OTHER = re.compile(
    r"(?<![\w-])(?:uh+m*|h?m{3,}|hmm+|э(?:-э)+|а(?:-а)+|м(?:-м)+)(?![\w-])", re.IGNORECASE
)
_RULED = (None, "ru", "en")
_SENTENCE_END = ".!?…"
# Закрывающая кавычка сама предложение не кончает: «да» э, потом — середина
# фразы, а «Да!» э, потом — уже новое предложение.
_CLOSING_QUOTES = '»"”'
_OWN_SENTENCE = re.compile(r"[.!?…]+\s*")
# «5 мм» и «пять мм» — миллиметры, а не мычание: после числа «мм» остаётся.
_NUMBER_BEFORE = re.compile(
    r"(?:\d|(?<!\w)(?:ноль|нуля|од(?:ин|н)\w*|дв(?:а|е|ух|ум|адцат\w+|енадцат\w+|ести)|"
    r"тр(?:и|[её]х|[её]м|инадцат\w+|идцат\w+|иста)|четыр\w+|пят\w+|шест\w+|сем(?:ь\w*|и\w*|надцат\w+)|"
    r"вос[её]?м\w*|девят\w+|девяност\w+|десят\w+|сорок\w*|ст[оа]|сот\w*|\w+сот|тысяч\w*|полтор\w+|"
    r"половин\w+|пол|пар[аыу]|несколько|сколько))\s*$",
    re.IGNORECASE,
)
# Эти звуки бывают и словами: «размера эм», «вариант Э». Внутри фразы «эм», «ам»
# и «мм» снимаются, только если отделены запятой или многоточием, а заглавная
# «Э» — название буквы.
_AMBIGUOUS = frozenset({"э", "эм", "ам", "мм"})
_PAUSE_AFTER = re.compile(r"\s*(?:[,;…]|\.{2,})")
# Звуки латиницей и «мхм» — не слова: в русской речи снимаются где угодно.
_FOREIGN_SOUND = re.compile(
    r"(?<![\w-])(?:m+-?h+-?m+|uh-?h?uh|u+h-?hu+h|mm-?hm+|a+h{2,}|м+-?[хг]-?м+|мх[ыу]м)(?![\w-])",
    re.IGNORECASE,
)
# Английские слова-паразиты: снимаются только отдельным предложением рядом с
# русским текстом («Отправь отчёт. Okay.») или последним словом после запятой.
# «Yes», «no» и «thanks» сюда не входят: это ответы. «OK» прописными — подпись
# кнопки, «окей» кириллицей — сказанное слово.
_FOREIGN_NEVER_RUSSIAN = frozenset({"yeah", "yep", "yup", "huh", "oh", "ah", "uh", "um"})
_FOREIGN_WORDS = _FOREIGN_NEVER_RUSSIAN | {"okay", "okey", "ok", "alright", "right", "so", "well"}
# Точка внутри «2.0», «ok.ru» и имени файла предложение не кончает: после знака
# нужен пробел или конец.
_SENTENCE = re.compile(r".*?(?:[.!?…]+[»\")]*(?=\s|$)|$)\s*", re.S)
_LAST_AFTER_COMMA = re.compile(r",\s*(okay|okey|yeah|yep|yup|huh)(?=[.…]*$)", re.IGNORECASE)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_TAIL = re.compile(r"[,;:]?\s*")

# GigaAM E2E приклеивает тире и кавычки к слову: «пункт— про», «этап—2»,
# «раздела«Отчёты»». Между двумя цифрами тире остаётся: «30—50%» — диапазон.
_DASH = re.compile("—")
_GLUED_QUOTES = (
    (re.compile(r"(?<=\w)«"), " «"),
    (re.compile(r"»(?=\w)"), "» "),
)


def _space_dash(match: re.Match[str]) -> str:
    text, at = match.string, match.start()
    left = text[at - 1] if at > 0 else ""
    right = text[at + 1] if at + 1 < len(text) else ""
    if left.isdigit() and right.isdigit():
        return "—"
    return f"{' ' if left.isalnum() else ''}—{' ' if right.isalnum() else ''}"


def fix_punctuation_spacing(text: str, language: str | None = None) -> str:
    """Отделяет пробелами тире и кавычки-ёлочки, приклеенные к слову.

    Только в русском и английском: у немецких кавычек »…« стороны обратные, а в
    китайском тире пробелами не отделяют.
    """
    if language not in _RULED:
        return text
    out = _DASH.sub(_space_dash, text)
    for pattern, replacement in _GLUED_QUOTES:
        out = pattern.sub(replacement, out)
    return out


def is_filler_token(word: str) -> bool:
    """Слово целиком — звук-паразит («хмм», «э-э», «um», «mm-hmm»).

    Те же признаки, что у `strip_fillers`, только без контекста: им очередь
    проверки решает, что спор о слове — спор о паразите.
    """
    return any(pattern.fullmatch(word) for pattern in (_TOKEN, _FOREIGN_SOUND))


def _ends_sentence(text: str) -> bool:
    core = text.rstrip(_CLOSING_QUOTES)
    return bool(core) and core[-1] in _SENTENCE_END


def _is_word(text: str, start: int, end: int) -> bool:
    """Совпадение — не филлер, а слово: единица после числа, буква или размер."""
    token = text[start:end]
    if token.casefold() not in _AMBIGUOUS:
        return False
    if token.casefold() == "мм" and _NUMBER_BEFORE.search(text, 0, start):
        return True
    before = text[:start].rstrip()
    if not before or _ends_sentence(before):
        return False
    if len(token) == 1:
        return token.isupper()
    return before[-1] not in ",;…" and not _PAUSE_AFTER.match(text, end)


def _is_foreign(sentence: str, words: frozenset[str] = _FOREIGN_WORDS) -> bool:
    """Предложение целиком из английских паразитов; вопрос («Okay?») и «OK» — не они."""
    if "?" in sentence:
        return False
    found = re.findall(r"[^\W_]+", sentence)
    return bool(found) and all(word.casefold() in words and word != "OK" for word in found)


def foreign_only(parts: list[str], words: frozenset[str] = _FOREIGN_WORDS) -> list[bool]:
    """Какие куски речи подряд — одни английские паразиты среди русского текста.

    Соседи (ближайшие куски, которые сами не паразиты) должны быть русскими:
    внутри английской цитаты «Okay.» остаётся, как и запись, где кроме него
    ничего нет.
    """
    # «Mhm. Okay.» — тоже паразиты: звуки снимаются до сравнения.
    parts = [_strip_tokens(part, _FOREIGN_SOUND)[0] for part in parts]
    # Кусок из одних паразитов о языке речи ничего не говорит, смотрим дальше него.
    solid = [bool(part) and not _is_foreign(part) for part in parts]
    result = []
    for index, part in enumerate(parts):
        sides = (range(index - 1, -1, -1), range(index + 1, len(parts)))
        near = [
            parts[found]
            for found in (next((i for i in side if solid[i]), None) for side in sides)
            if found is not None
        ]
        result.append(
            _is_foreign(part, words) and bool(near) and all(_CYRILLIC.search(item) for item in near)
        )
    return result


def strip_foreign_interjections(text: str) -> tuple[str, int]:
    """Русский текст без английских паразитов, услышанных моделью в паузе или шуме."""
    out, removed = _strip_tokens(text, _FOREIGN_SOUND)
    sentences = [match.group() for match in _SENTENCE.finditer(out) if match.group()]
    junk = foreign_only(sentences)
    if any(junk):
        out = "".join(part for part, drop in zip(sentences, junk) if not drop).rstrip()
        removed += sum(junk)
    # «Отправь отчёт, okay.» — русским должно быть само последнее предложение.
    last = _LAST_AFTER_COMMA.search(out)
    if last and _CYRILLIC.search(re.split(r"[.!?…]", out[: last.start()])[-1]):
        out, removed = out[: last.start()] + out[last.end() :], removed + 1
    return out, removed


def strip_fillers(text: str, language: str | None = None) -> tuple[str, int]:
    """Возвращает текст без филлеров и число убранных; для `ru` — и без английских паразитов."""
    out, removed = _strip_tokens(text, _TOKEN if language in _RULED else _TOKEN_OTHER)
    if language != "ru":
        return out, removed
    out, foreign = strip_foreign_interjections(out)
    return out, removed + foreign


def _strip_tokens(text: str, pattern: re.Pattern[str]) -> tuple[str, int]:
    out = text
    removed = 0
    position = 0
    while True:
        match = pattern.search(out, position)
        if match is None:
            break
        start, end = match.span()
        if _is_word(out, start, end):
            position = end
            continue
        removed += 1
        before = out[:start].rstrip()
        sentence_end = _OWN_SENTENCE.match(out, end)
        at_sentence_start = not before or _ends_sentence(before)
        if sentence_end and not at_sentence_start:
            # «Мы пошли, э. Потом» — точка кончает предложение до филлера, и
            # уходит только сам филлер с висячей запятой перед ним.
            before = before.rstrip(",;:—– ") + sentence_end.group().strip()
            after = out[sentence_end.end():]
        else:
            after = out[(sentence_end or _TAIL.match(out, end)).end():]
            if at_sentence_start and after and after[0].islower():
                after = after[0].upper() + after[1:]
        out = f"{before} {after}" if before and after else before + after
        position = len(before)
    return out.strip(), removed


def strip_filler_segments(
    segments: list[Segment], language: str | None = None
) -> tuple[list[Segment], int]:
    """Убирает филлеры из сегментов; окно, состоявшее из одних филлеров, выпадает.

    На русском выпадает и окно из одних «Yeah.» среди русских. «Okay.» отдельным
    окном остаётся: на встрече это может быть ответ собеседника.

    Пробелы у тире и кавычек чинятся здесь же: это единственная точка, через
    которую идут и ранний текст для буфера, и readable.md.
    """
    result: list[Segment] = []
    total = 0
    alone = (
        foreign_only([segment.text for segment in segments], _FOREIGN_NEVER_RUSSIAN)
        if language == "ru"
        else [False] * len(segments)
    )
    for segment, junk in zip(segments, alone):
        if junk:
            total += 1
            continue
        text, removed = strip_fillers(segment.text, language)
        total += removed
        text = fix_punctuation_spacing(text, language)
        if not text:
            continue
        result.append(
            Segment(segment.start, segment.end, text, segment.confidence, segment.speakers)
            if text != segment.text
            else segment
        )
    return result, total
