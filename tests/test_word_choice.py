"""Выбор слова по смыслу: какие места предлагаются и что меняет ответ. Фразы выдуманы."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import choose_words
from audio_transcription.models import Hypothesis, MediaInfo, Segment
from audio_transcription.reconcile import find_review_items
from audio_transcription.render import rename_speakers, write_bundle
from audio_transcription.word_choice import apply_choices, find_choices, in_context


def _pairs(primary: list[str], verifier: list[str], language: str = "ru"):
    ours, theirs = (
        [Segment(index * 10.0, index * 10.0 + 9, text, speakers=("speaker_1",)) for index, text in enumerate(texts)]
        for texts in (primary, verifier)
    )
    items = find_review_items(
        Hypothesis("основная", language, 0, ours), Hypothesis("проверяющая", language, 0, theirs), comparison_label="п"
    )
    return ours, items


def _found(primary: str, verifier: str, language: str = "ru") -> list[tuple[str, str]]:
    segments, items = _pairs([primary], [verifier], language)
    return [(choice.heard, choice.variant) for choice in find_choices(segments, items, language)]


def test_similar_sounding_word_is_offered() -> None:
    assert _found(
        "Мастер вернулся с отчилкой и начал работу.", "Мастер вернулся с точилкой и начал работу."
    ) == [("отчилкой", "точилкой")]


@pytest.mark.parametrize(
    ("primary", "verifier"),
    [
        ("Насос вчера не работал весь день.", "Насос вчера работал весь день."),
        ("Это было правильно с самого начала.", "Это было неправильно с самого начала."),
        ("Он не видел ни одного чертежа.", "Он не видел не одного чертежа."),
        ("Потом пришла Марина с чертежами.", "Потом пришла Мадина с чертежами."),
        ("Савич принёс чертежи после обеда.", "Савин принёс чертежи после обеда."),
        ("Мы купили насос в Туране весной.", "Мы купили насос в Туранге весной."),
        ("Открыли Figma и посмотрели макет.", "Открыли фигму и посмотрели макет."),
        ("Открыли фигму и посмотрели макет.", "Открыли figma и посмотрели макет."),
        ("Стол поставили у окна в мастерской.", "Стол поставили у холодильника в мастерской."),
    ],
    ids=["не", "неправильно", "ни", "имя", "имя в начале", "топоним", "латиница", "в латиницу", "другое слово"],
)
def test_what_meaning_cannot_decide_is_not_offered(primary: str, verifier: str) -> None:
    assert _found(primary, verifier) == []


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ("пятнадцать", "шестнадцать"), ("пятнадцать", "пятьдесят"), ("двести", "триста"), ("семисот", "шестисот"),
        ("двенадцати", "двадцати"), ("девятого", "десятого"), ("две", "три"),
        ("двухлетний", "трёхлетний"), ("тысячу", "тысячи"), ("29,3", "29,75"), ("полтора", "полторы"),
        ("июня", "июля"),
    ],
)
def test_numbers_and_dates_are_never_offered(ours: str, theirs: str) -> None:
    phrases = [f"Привезли к вечеру {word} вариант со склада." for word in (ours, theirs)]
    assert _found(*phrases) == []


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [("аднако", "однако"), ("дзвор", "двор"), ("симья", "семья"), ("семенар", "семинар"), ("местом", "местам")],
)
def test_ordinary_words_are_not_numbers(ours: str, theirs: str) -> None:
    assert _found(*[f"Там был {word} виден всем издалека." for word in (ours, theirs)]) == [(ours, theirs)]


def test_only_measured_languages() -> None:
    phrases = ("The master came back with a sharpner today.", "The master came back with a sharpener today.")
    assert _found(*phrases, language="en") == []


def test_context_reaches_into_neighbours() -> None:
    segments, items = _pairs(
        ["Мастер долго искал ящик и вернулся с", "отчилкой.", "Потом он начал работу."],
        ["Мастер долго искал ящик и вернулся с", "точилкой.", "Потом он начал работу."],
    )
    (choice,) = find_choices(segments, items, "ru")
    assert in_context(segments, choice) == (
        "Мастер долго искал ящик и вернулся с [[отчилкой]]. Потом он начал работу."
    )


def test_changed_text_is_refused() -> None:
    segments, items = _pairs(["Он вернулся с отчилкой домой."], ["Он вернулся с точилкой домой."])
    choices = find_choices(segments, items, "ru")
    with pytest.raises(ValueError, match="Текст изменился"):
        apply_choices([Segment(0, 9, "Он вернулся домой.")], choices)


PRIMARY = ["Мастер вернулся с отчилкой и начал работу.", "Потом он покрасил старую лотку у причала."]
VERIFIER = ["Мастер вернулся с точилкой и начал работу.", "Потом он покрасил старую лодку у причала."]


def _bundle(tmp_path: Path, *, mode: str = "max") -> Path:
    source = tmp_path / "source.wav"
    source.write_bytes(b"fixture")
    segments, items = _pairs(PRIMARY, VERIFIER)
    return write_bundle(
        tmp_path / "result",
        media=MediaInfo(source, 20.0, "pcm_s16le", 16000, 1),
        hypotheses=[Hypothesis("основная", "ru", 0.2, segments)],
        lexical_segments=segments,
        readable_segments=segments,
        review_items=items,
        corrections=[],
        suggestions=[],
        mode=mode,
        offline=True,
        route={"language": "ru"},
    )


def _files(output: Path) -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in output.iterdir()}


def _apply(output: Path, answer: object, monkeypatch, capsys) -> dict:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(answer)))
    assert choose_words.main([str(output), "--apply", "-"]) == 0
    return json.loads(capsys.readouterr().out)


def test_script_lists_applies_and_takes_back(tmp_path: Path, monkeypatch, capsys) -> None:
    output = _bundle(tmp_path)
    original = _files(output)
    assert json.loads(original["manifest.json"])["word_choices"] == 2
    assert choose_words.main([str(output)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "1. [00:00:03.857] Мастер вернулся с [[отчилкой]] и начал работу. Потом он покрасил старую лотку у причала. → точилкой",
        "2. [00:00:15.143] Мастер вернулся с отчилкой и начал работу. Потом он покрасил старую [[лотку]] у причала. → лодку",
    ]

    result = _apply(output, [{"id": 1, "take": "точилкой"}, {"id": 2, "take": "лодка"}, {"id": 9, "take": "x"}],
                    monkeypatch, capsys)
    assert [item["after"] for item in result["applied"]] == ["точилкой"]
    assert ["«лодку»" in item["reason"] or "нет" in item["reason"] for item in result["refused"]] == [True, True]
    changed = _files(output)
    for name in ("readable.md", "subtitles.srt", "subtitles.vtt"):
        assert "с точилкой" in changed[name] and "лотку" in changed[name]
    assert changed["raw.json"] == original["raw.json"] and changed["verbatim.md"] == original["verbatim.md"]
    assert "## Выбрано по смыслу — 1" in changed["review-needed.md"]
    assert "«отчилкой» → «точилкой»" in changed["review-needed.md"]
    stored = json.loads(changed["segments.json"])
    assert "точилкой" in stored["readable"][0]["text"] and "отчилкой" in stored["readable_heard"][0]["text"]

    # Второй ответ заменяет первый, номера считаются по исходному тексту.
    _apply(output, [{"id": 2, "take": "лодку"}], monkeypatch, capsys)
    changed = _files(output)
    assert "отчилкой" in changed["readable.md"] and "лодку" in changed["readable.md"]
    assert changed["review-needed.md"].count("## Выбрано по смыслу") == 1

    _apply(output, [], monkeypatch, capsys)
    restored = _files(output)
    assert {name for name in original if restored[name] != original[name]} == {"manifest.json"}
    assert json.loads(restored["manifest.json"])["chosen_words"] == []


def test_wrong_numbers_do_not_undo_the_previous_choice(tmp_path: Path, monkeypatch, capsys) -> None:
    output = _bundle(tmp_path)
    _apply(output, [{"id": 1, "take": "точилкой"}], monkeypatch, capsys)
    before = _files(output)
    result = _apply(output, [{"id": 2, "take": "точилкой"}], monkeypatch, capsys)
    assert result["applied"] == [] and len(result["refused"]) == 1
    assert _files(output) == before


def test_choice_and_names_live_together(tmp_path: Path, monkeypatch, capsys) -> None:
    output = _bundle(tmp_path)
    rename_speakers(output, {"speaker_1": "Вера"})
    _apply(output, [{"id": 1, "take": "точилкой"}], monkeypatch, capsys)
    assert "Вера: Мастер вернулся с точилкой" in (output / "readable.md").read_text()
    rename_speakers(output, {"speaker_1": "Оксана"})
    assert "Оксана: Мастер вернулся с точилкой" in (output / "readable.md").read_text()


def test_fast_mode_offers_nothing(tmp_path: Path, capsys) -> None:
    output = _bundle(tmp_path, mode="fast")
    assert json.loads((output / "manifest.json").read_text())["word_choices"] == 0
    assert choose_words.main([str(output)]) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "Выбирать нечего" in captured.err


def test_script_explains_bad_input(tmp_path: Path, capsys) -> None:
    output = _bundle(tmp_path)
    answer = tmp_path / "answer.json"
    answer.write_text('[{"id": 1}]', encoding="utf-8")
    assert choose_words.main([str(output), "--apply", str(answer)]) == 2
    assert "{id, take}" in capsys.readouterr().err
    assert choose_words.main([str(tmp_path / "нет")]) == 2
