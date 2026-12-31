from pathlib import Path

from audio_transcription.glossary import (
    GlossaryEntry,
    apply_glossary,
    common_word_aliases,
    load_glossary,
    suggest_glossary_matches,
)
from audio_transcription.models import Segment


def test_only_auto_apply_exact_aliases_are_replaced() -> None:
    entries = [
        GlossaryEntry("Windows 11", ("виндовс одиннадцать",), auto_apply=True),
        GlossaryEntry("PostgreSQL", ("постгрес",), auto_apply=False),
    ]
    segments, corrections = apply_glossary(
        [Segment(0, 5, "Про виндовс одиннадцать и постгрес")], entries
    )
    assert segments[0].text == "Про Windows 11 и постгрес"
    assert len(corrections) == 1
    assert corrections[0].before == "виндовс одиннадцать"


def test_replacements_do_not_match_inside_words_or_cascade() -> None:
    entries = [
        GlossaryEntry("Бета", ("альфа",), auto_apply=True),
        GlossaryEntry("Гамма", ("бета",), auto_apply=True),
    ]
    segments, corrections = apply_glossary(
        [Segment(0, 1, "алфавит альфа")], entries
    )
    assert segments[0].text == "алфавит Бета"
    assert len(corrections) == 1


def test_term_already_canonical_is_not_logged_as_correction() -> None:
    entries = [GlossaryEntry("MCP", ("эмсипи", "mcp"), auto_apply=True)]
    segments, corrections = apply_glossary(
        [Segment(0, 1, "MCP, mcp и эмсипи")], entries
    )
    assert segments[0].text == "MCP, MCP и MCP"
    assert [c.before for c in corrections] == ["эмсипи", "mcp"]


def test_canonical_term_is_not_suggested_again() -> None:
    entry = GlossaryEntry("GenAI Platform", ("Gen AI Platform",), auto_apply=True)
    assert not suggest_glossary_matches(
        [Segment(0, 1, "GenAI Platform и Apps")], [entry]
    )


def test_example_glossary_does_not_rewrite_ordinary_words() -> None:
    """Пример словаря копируют как есть, а «процессия» стояла там в автозамене."""
    example = Path(__file__).parents[1] / "skills/transcriber/assets/glossary.example.yaml"
    entries = load_glossary(example)
    phrase = [Segment(0, 1, "по улице шли процессии, впереди процессия")]
    assert apply_glossary(phrase, entries)[0][0].text == phrase[0].text
    # Сама запись работает: настоящая ослышка по-прежнему заменяется.
    assert apply_glossary([Segment(0, 1, "на страцессии")], entries)[0][0].text == "на стратсессии"


def _replace(text: str, *entries: GlossaryEntry) -> tuple[str, list[tuple[str, str]]]:
    segments, audit = apply_glossary([Segment(0, 1, text)], list(entries))
    return segments[0].text, [(item.before, item.after) for item in audit]


def test_tail_of_the_term_already_in_text_is_not_doubled() -> None:
    """«Ромашка 24» → «Ромашка24», а не «Ромашка24 24»."""
    entry = GlossaryEntry("Ромашка24", ("romashka", "ромашка", "ромашки"), auto_apply=True)
    assert _replace("у Romashka 24 и Ромашка-24, а у ромашки свой", entry)[0] == (
        "у Ромашка24 и Ромашка24, а у Ромашка24 свой"
    )
    assert _replace("ромашка 240 рублей", entry)[0] == "Ромашка24 240 рублей"
    sphere = GlossaryEntry("Сфера 360", ("сфера",), auto_apply=True)
    assert _replace("в сфера 360 всё есть", sphere) == ("в Сфера 360 всё есть", [("сфера 360", "Сфера 360")])


def test_tail_belonging_to_the_next_replacement_is_left_to_it() -> None:
    first = GlossaryEntry("Альфа Бета", ("альфа",), auto_apply=True)
    second = GlossaryEntry("Бета-2", ("бета",), auto_apply=True)
    assert _replace("альфа бета тут", first, second)[0] == "Альфа Бета Бета-2 тут"


def test_common_word_aliases_are_reported() -> None:
    entries = [
        GlossaryEntry("Claude", ("клод", "код"), auto_apply=True),
        GlossaryEntry("End", ("and",), auto_apply=False),
        GlossaryEntry("Код", ("код",), auto_apply=True),
        GlossaryEntry("Claude Code", ("клод код",), auto_apply=True),
    ]
    assert common_word_aliases(entries) == [("код", "Claude")]
