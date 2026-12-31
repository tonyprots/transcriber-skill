"""Имена говорящих по самому разговору: кто представился, к кому обратились.

Скрипт находит реплики, где звучит имя, и решает, что это: самопредставление
(«меня зовут Вера»), обращение («Ксюш, а ты?») или упоминание («Егор говорил»).
Кто за какой меткой — решает агент: он читает разговор. Скрипт проверяет его
ответ и подписывает метку, только если опора есть в тексте:

- цитата дословно стоит в одной реплике, и имя в ней звучит;
- это самопредставление самой метки либо обращение, рядом с которым метка говорит;
- метка сама к этому имени не обращается, и другая не откликается на него чаще;
- одно имя — одной метке, поставленное раньше имя не меняется.

Остальное — вопрос человеку, а не подпись. Звук и векторы голосов не нужны.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .models import Segment

# Полные имена → домашние. Одна строка — одна группа: «Саша» узнаётся и как
# Александр, и как Александра. Формы по падежам строит `word_forms`.
_GROUPS = """
Александр Александра: Саша Шура Саня
Алексей: Лёша Лёха
Алёна Елена: Лена Алёнка
Алина:
Алла:
Анастасия: Настя Настюша
Анатолий: Толя
Андрей: Андрюша
Анна: Аня Анюта
Антон: Антоша Тоша
Аркадий:
Артём: Тёма
Борис: Боря
Вадим:
Валентин Валентина: Валя
Валерий Валерия: Валера Лера
Варвара: Варя
Василий: Вася
Вера:
Виктор: Витя
Виктория: Вика
Виталий: Виталик
Владимир: Вова Володя
Владислав: Влад
Вячеслав Ярослав: Слава
Галина: Галя
Георгий: Гоша Жора
Глеб:
Григорий: Гриша
Дарья: Даша
Денис:
Диана:
Дмитрий: Дима Митя
Евгений Евгения: Женя
Егор:
Екатерина: Катя Катюша
Елизавета: Лиза
Иван: Ваня
Игорь:
Илья: Илюша
Инна:
Ирина: Ира
Кирилл:
Константин: Костя
Кристина:
Ксения: Ксюша Ксеня
Лариса: Лара
Лев: Лёва
Лидия: Лида
Любовь: Люба
Людмила: Люда Мила
Маргарита: Рита
Марина:
Мария: Маша
Марк:
Матвей:
Михаил: Миша
Надежда: Надя
Наталья Наталия: Наташа
Никита:
Николай: Коля
Оксана:
Олег:
Ольга: Оля
Павел: Паша
Пётр: Петя
Полина: Поля
Роман: Рома
Светлана: Света
Семён: Сёма
Сергей: Серёжа Серёга
София Софья: Соня
Станислав: Стас
Степан: Стёпа
Тамара:
Татьяна: Таня
Тимофей: Тима
Тимур:
Ульяна: Уля
Фёдор: Федя
Эдуард: Эдик
Юлия: Юля
Юрий: Юра
Яна:
"""

# Обращение без запятой слева: «Спасибо Ксюш, ...».
_BEFORE_ADDRESS = frozenset("привет спасибо здравствуй здравствуйте слушай слушайте да так а и ну окей ок hi hey thanks hello".split())
# «Егор, который вчера…» — рассказ о человеке, а не обращение к нему.
_AFTER_THIRD_PERSON = frozenset("который которая которого которую которому он она его её ее ему who he she".split())
_GREETING = r"(?:привет|здравствуйте|добрый\s+(?:день|вечер)|доброе\s+утро)"
# Шаблоны ищутся порознь: в «Добрый день, меня зовут Вера, я веду встречу»
# подходят два, и общий поиск взял бы первый по тексту, а не тот, где имя.
_SELF_INTRO = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:\bменя\s+зовут|\bзовут\s+меня|\bмо[её]\s+имя)\s*[-—–:,]?\s*([^\W\d_]+)",
        r"\bэто\s+([^\W\d_]+)(?:\s+[^\W\d_]+)?\s*,?\s+(?:из|на\s+связи|у\s+аппарата)\b",
        rf"\b{_GREETING}[^.!?…]{{0,20}}?[,.!]\s*я\s*[-—–,]?\s*([^\W\d_]+)",
        r"(?:\bmy\s+name\s+is|\bmy\s+name's|\bi\s+am|\bi'm)\s+([^\W\d_]+)",
        r"\bthis\s+is\s+([^\W\d_]+)(?:\s+[^\W\d_]+)?\s+(?:from|here|speaking)\b",
    )
)
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
# Сколько реплик после обращения ждать отклика: между ними часто встревает «угу».
REPLY_WITHIN = 2
MIN_QUOTE_WORDS = 2


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def normalize_quote(text: str) -> str:
    """Для сверки цитаты: регистр, ё/е, пунктуация и пробелы не важны, слова — важны."""
    return " ".join(re.sub(r"[^\w]+", " ", _fold(text)).split())


def word_forms(name: str) -> frozenset[str]:
    """Имя во всех падежах и в звательной форме: «Ксюша» → «ксюше», «ксюш»…"""
    word = _fold(name)
    if re.search(r"[a-z]", word) or len(word) < 3:
        return frozenset({word, f"{word}'s"} if word else ())
    if word.endswith("ия"):
        stem, endings = word[:-1], ("я", "и", "ю", "ей")
    elif word[-1] in "ая":
        stem = word[:-1]
        soft = "ь" if word[-1] == "я" else ""
        endings = ("а", "я", "ы", "и", "е", "у", "ю", "ой", "ей", soft)
    elif word.endswith("ь"):
        stem, endings = word[:-1], ("ь", "я", "ю", "ем", "е", "и", "ью")
    elif word.endswith("й"):
        stem, endings = word[:-1], ("й", "я", "ю", "ем", "е", "и")
    else:
        stem, endings = word, ("", "а", "у", "ом", "ем", "е")
    forms = {stem + ending for ending in endings}
    # Беглые гласные: «Павла», «Льва», «Петра».
    irregular = {"павел": "павл", "лев": "льв", "петр": "петр"}.get(word)
    if irregular:
        forms |= {irregular + ending for ending in ("а", "у", "ом", "е")}
    # «Марья», «Наталья», «Илья»: звательной формы на мягкий знак у них нет.
    return frozenset(form for form in forms if len(form) >= 2 and not form.endswith("ьь"))


def _build_groups() -> tuple[frozenset[str], ...]:
    groups = []
    for line in _GROUPS.strip().splitlines():
        full, _, short = line.partition(":")
        groups.append(frozenset().union(*(word_forms(name) for name in (*full.split(), *short.split()))))
    return tuple(groups)


NAME_GROUPS = _build_groups()


def first_name(name: str) -> str:
    return next(iter(_WORD.findall(name)), "")


def name_forms(name: str) -> frozenset[str]:
    """Все слова, которыми могут назвать человека с таким именем.

    «Иванова Анна» — имя вторым словом: берём то, которое знаем как имя.
    """
    words = _WORD.findall(name)
    for word in words:
        folded = _fold(word)
        known = [group for group in NAME_GROUPS if folded in group]
        if known:
            return frozenset().union(*known)
    return word_forms(words[0]) if words else frozenset()


@dataclass(frozen=True)
class Turn:
    """Подряд идущие сегменты одной метки — одна реплика разговора."""

    start: float
    speakers: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Mention:
    turn: int
    kind: str  # "self", "address", "mention"
    word: str


def conversation(segments: Iterable[Segment]) -> list[Turn]:
    turns: list[Turn] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if turns and turns[-1].speakers == segment.speakers:
            turns[-1] = Turn(turns[-1].start, segment.speakers, f"{turns[-1].text} {text}")
        else:
            turns.append(Turn(segment.start, segment.speakers, text))
    return turns


def _kind(text: str, match: re.Match[str], forms: frozenset[str]) -> str:
    before, after = text[: match.start()].rstrip(), text[match.end() :]
    # Фамилия или отчество после имени — часть того же обращения.
    tail = re.match(r"\s+[А-ЯЁA-Z][^\W\d_]+", after)
    if tail:
        after = after[tail.end() :]
    after = after.lstrip()
    if not after or after[0] not in ",.!?…":
        return "mention"
    following = _WORD.search(after)
    next_word = _fold(following.group()) if following else ""
    if after[0] == "," and next_word in _AFTER_THIRD_PERSON:
        return "mention"
    previous = _WORD.findall(before)
    last = _fold(previous[-1]) if previous else ""
    opened = not before or before[-1] in ",.!?…—–:;" or last in _BEFORE_ADDRESS
    if not opened:
        return "mention"
    # Перечисление «Егор, Тимур, Вера» — список людей, а не обращение к каждому.
    listed = [word for word in (last if before[-1:] == "," else "", next_word if after[0] == "," else "") if word]
    if any(word not in forms and any(word in group for group in NAME_GROUPS) for word in listed):
        return "mention"
    return "address"


def _self_names(text: str) -> list[str]:
    return [match.group(1) for pattern in _SELF_INTRO for match in pattern.finditer(text)]


def find_mentions(turns: list[Turn], forms: frozenset[str] | None = None) -> list[Mention]:
    """Где звучит имя. `forms` — какие слова искать, по умолчанию все известные имена."""
    known = forms if forms is not None else frozenset().union(*NAME_GROUPS)
    found = []
    for index, turn in enumerate(turns):
        own = {_fold(name) for name in _self_names(turn.text) if name[:1].isupper()}
        for match in _WORD.finditer(turn.text):
            word = match.group()
            folded = _fold(word)
            # Имя в распознанном тексте всегда с заглавной: «слава богу» и «свет» отпадают.
            if not word[0].isupper() or folded not in (known | own if forms is None else known):
                continue
            kind = "self" if folded in own else _kind(turn.text, match, known if forms else _group_of(folded))
            found.append(Mention(index, kind, word))
    return found


def _group_of(word: str) -> frozenset[str]:
    return frozenset().union(*(group for group in NAME_GROUPS if word in group)) or frozenset({word})


def _short(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def clues(segments: Iterable[Segment], people: Iterable[str] = (), limit: int = 40) -> list[dict[str, Any]]:
    """Реплики с именами и соседние реплики — то, по чему агент решает, кто есть кто.

    Сначала самопредставления, затем обращения; простые упоминания подсказкой
    не считаются и в список не идут. `people` — участники, которых назвал
    пользователь: их имена ищутся, даже если таблица их не знает.
    """
    turns = conversation(segments)
    extra = [name_forms(name) for name in people]
    forms = frozenset().union(*NAME_GROUPS, *extra) if extra else None
    seen: set[tuple[int, str]] = set()
    result = []
    for mention in find_mentions(turns, forms):
        key = (mention.turn, _fold(mention.word))
        if mention.kind == "mention" or key in seen:
            continue
        seen.add(key)
        turn = turns[mention.turn]
        around = turns[max(0, mention.turn - 1) : mention.turn + REPLY_WITHIN + 1]
        result.append(
            {
                "kind": mention.kind,
                "name": mention.word,
                "speakers": list(turn.speakers),
                "start": round(turn.start, 2),
                "context": [{"speakers": list(item.speakers), "text": _short(item.text)} for item in around],
            }
        )
    result.sort(key=lambda item: item["kind"] != "self")
    return result[:limit]


def _responders(turns: list[Turn], index: int) -> list[str]:
    """Метки, которые могли быть адресатом: ответили следом или говорили прямо перед."""
    asking = turns[index].speakers
    near = turns[index + 1 : index + 1 + REPLY_WITHIN] + turns[max(0, index - 1) : index]
    return [turn.speakers[0] for turn in near if len(turn.speakers) == 1 and turn.speakers != asking]


def _next_speaker(turns: list[Turn], index: int) -> str | None:
    following = next((turn for turn in turns[index + 1 : index + 2]), None)
    return following.speakers[0] if following and len(following.speakers) == 1 else None


def check(
    segments: Iterable[Segment],
    proposals: list[dict[str, str]],
    named: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """→ (подписать, отказано с причиной). `proposals`: speaker, name, quote."""
    turns = conversation(segments)
    named = dict(named or {})
    present = {speaker for turn in turns for speaker in turn.speakers} - {"unknown"}
    texts = [normalize_quote(turn.text) for turn in turns]
    # Одно имя двум меткам: какая из них настоящая, по порядку в списке не решить.
    wanted = Counter(normalize_quote(item["name"]) for item in proposals)
    accepted, refused = [], []
    for item in proposals:
        reason, turn = _refusal(item, turns, texts, present, named, wanted)
        if reason:
            refused.append({**item, "reason": reason})
        else:
            assert turn is not None
            accepted.append({**item, "start": round(turns[turn].start, 2)})
    return accepted, refused


def _refusal(
    item: dict[str, str],
    turns: list[Turn],
    texts: list[str],
    present: set[str],
    named: dict[str, str],
    wanted: Counter[str],
) -> tuple[str | None, int | None]:
    speaker, name, quote = item["speaker"], item["name"], normalize_quote(item["quote"])
    if speaker not in present:
        return "такой метки в записи нет", None
    if named.get(speaker):
        return f"метка уже подписана: {named[speaker]}", None
    if any(normalize_quote(other) == normalize_quote(name) for other in named.values()):
        return "этим именем уже подписана другая метка", None
    if wanted[normalize_quote(name)] > 1:
        return "одно имя предложено двум меткам", None
    forms = name_forms(name)
    if not forms:
        return "имя пустое", None
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return f"цитата короче {MIN_QUOTE_WORDS} слов", None
    holders = [index for index, text in enumerate(texts) if f" {quote} " in f" {text} "]
    if not holders:
        return "такой цитаты в расшифровке нет", None
    if not set(quote.split()) & forms:
        return "имя в цитате не звучит", None
    mentions = find_mentions(turns, forms)
    support = None
    for mention in mentions:
        if mention.turn not in holders or _fold(mention.word) not in quote.split():
            continue
        speakers = turns[mention.turn].speakers
        if mention.kind == "self" and speakers == (speaker,):
            support = mention.turn
            break
        if mention.kind == "address" and speaker not in speakers and speaker in _responders(turns, mention.turn):
            support = mention.turn
            break
    if support is None:
        return "цитата не доказывает: это не самопредставление метки и не обращение, на которое она откликается", None
    addressed = [m.turn for m in mentions if m.kind == "address"]
    if any(speaker in turns[index].speakers for index in addressed):
        return "метка сама обращается к этому имени", None
    introduced = [turns[m.turn].speakers for m in mentions if m.kind == "self"]
    if any(speakers != (speaker,) for speakers in introduced):
        return "этим именем представилась другая метка", None
    replies = Counter(filter(None, (_next_speaker(turns, index) for index in addressed)))
    if not introduced and any(count > replies[speaker] for other, count in replies.items() if other != speaker):
        return "на это имя чаще откликается другая метка", None
    return None, support
