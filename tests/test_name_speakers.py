"""Имена по разговору: подпись только с дословной опорой в тексте. Диалоги выдуманы."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import name_speakers
from audio_transcription.models import Diarization, Hypothesis, MediaInfo, Segment, SpeakerTurn
from audio_transcription.render import rename_speakers, write_bundle
from audio_transcription.speaker_names import check, clues, conversation, find_mentions, name_forms


def talk(*lines: tuple[int, str]) -> list[Segment]:
    return [
        Segment(index * 5.0, index * 5.0 + 4, text, speakers=(f"speaker_{speaker}",))
        for index, (speaker, text) in enumerate(lines)
    ]


def propose(speaker: int, name: str, quote: str) -> dict[str, str]:
    return {"speaker": f"speaker_{speaker}", "name": name, "quote": quote}


def verdict(segments: list[Segment], *proposals: dict[str, str], named=None) -> tuple[list[str], list[str]]:
    accepted, refused = check(segments, list(proposals), named)
    return [item["name"] for item in accepted], [item["reason"] for item in refused]


MEETING = talk(
    (1, "Добрый день, меня зовут Вера, я веду встречу."),
    (2, "Привет."),
    (1, "Ксюш, а ты успела посмотреть макеты?"),
    (2, "Да, посмотрела, две правки."),
    (1, "Егор говорил, что срок сдвинулся. Тимур, это так?"),
    (3, "Да, на неделю."),
)


def test_self_introduction_and_address_are_enough() -> None:
    accepted, refused = verdict(
        MEETING,
        propose(1, "Вера", "меня зовут Вера"),
        propose(2, "Ксения", "Ксюш, а ты успела посмотреть"),
        propose(3, "Тимур", "Тимур, это так"),
    )
    assert accepted == ["Вера", "Ксения", "Тимур"]
    assert refused == []


def test_third_person_is_not_a_name() -> None:
    accepted, refused = verdict(MEETING, propose(3, "Егор", "Егор говорил, что срок сдвинулся"))
    assert accepted == []
    assert "не доказывает" in refused[0]


@pytest.mark.parametrize(
    ("proposal", "reason"),
    [
        (propose(2, "Ксения", "Ксюша, ты успела посмотреть"), "цитаты в расшифровке нет"),
        (propose(2, "Ксения", "Да, посмотрела, две правки"), "не звучит"),
        (propose(2, "Ксения", "Ксюш"), "короче"),
        (propose(7, "Ксения", "Ксюш, а ты успела посмотреть"), "метки в записи нет"),
        (propose(3, "Вера", "меня зовут Вера"), "не доказывает"),
        (propose(1, "Ксения", "Ксюш, а ты успела посмотреть"), "не доказывает"),
    ],
)
def test_refusals_name_the_reason(proposal: dict[str, str], reason: str) -> None:
    accepted, refused = verdict(MEETING, proposal)
    assert accepted == []
    assert reason in refused[0]


def test_address_without_an_answer_proves_nothing() -> None:
    segments = talk((1, "Лен, ты с нами?"), (2, "Она отошла."), (1, "Ладно, начнём."), (3, "Начнём."))
    # Метка 3 заговорила слишком далеко от обращения.
    assert verdict(segments, propose(3, "Елена", "Лен, ты с нами"))[0] == []


def test_one_name_for_two_labels_is_a_question() -> None:
    segments = talk((1, "Саш, начинай."), (2, "Начинаю."), (1, "Саш, теперь ты."), (3, "Хорошо."))
    accepted, refused = verdict(
        segments, propose(2, "Александр", "Саш, начинай"), propose(3, "Александр", "Саш, теперь ты")
    )
    assert accepted == []
    assert all("двум меткам" in reason for reason in refused)


def test_label_that_answers_to_the_name_more_often_wins() -> None:
    segments = talk(
        (1, "Кать, привет."), (2, "Привет."),
        (1, "Кать, а сроки?"), (3, "Можно я?"), (1, "Давай."), (3, "Срок в мае."),
        (1, "Кать, согласна?"), (2, "Согласна."),
    )
    assert verdict(segments, propose(2, "Екатерина", "Кать, согласна"))[0] == ["Екатерина"]
    accepted, refused = verdict(segments, propose(3, "Екатерина", "Кать, а сроки"))
    assert accepted == [] and "другая метка" in refused[0]


def test_nobody_addresses_oneself() -> None:
    segments = talk((1, "Миш, ты где?"), (2, "Тут. Миш, а ты сам где?"), (1, "В пути."))
    assert "сама обращается" in verdict(segments, propose(2, "Михаил", "Миш, ты где"))[1][0]


def test_human_name_is_never_replaced() -> None:
    named = {"speaker_2": "Оксана"}
    accepted, refused = verdict(MEETING, propose(2, "Ксения", "Ксюш, а ты успела посмотреть"), named=named)
    assert accepted == [] and "уже подписана" in refused[0]
    assert "другая метка" in verdict(MEETING, propose(3, "Оксана", "Тимур, это так"), named=named)[1][0]


def test_words_that_look_like_names_are_not_names() -> None:
    """В Мостике имя искали по началу слова: «Надо» проходило за «Надю», «Вас» — за «Васю»."""
    assert "надо" not in name_forms("Надежда") and "вас" not in name_forms("Борис")
    segments = talk(
        (1, "Надо, конечно, успеть. Слава богу, свет дали."),
        (2, "Были Егор, Тимур, Вера. Марина, которая вела, ушла."),
    )
    assert clues(segments) == []


def test_name_known_only_from_the_user_is_found() -> None:
    segments = talk((1, "Гюльнара, вы согласны?"), (2, "Согласна."))
    assert clues(segments) == []
    assert [item["name"] for item in clues(segments, ["Гюльнара Саидова"])] == ["Гюльнара"]
    assert verdict(segments, propose(2, "Гюльнара Саидова", "Гюльнара, вы согласны"))[0] == ["Гюльнара Саидова"]


def test_english_self_introduction() -> None:
    segments = talk((1, "Hi everyone, my name is Oliver."), (2, "This is Grace from the design team."))
    assert [item["name"] for item in clues(segments)] == ["Oliver", "Grace"]
    assert verdict(
        segments, propose(1, "Oliver", "my name is Oliver"), propose(2, "Grace", "This is Grace from")
    )[0] == ["Oliver", "Grace"]


def test_clues_show_self_introductions_first_with_replies() -> None:
    found = clues(MEETING)
    assert [(item["kind"], item["name"]) for item in found] == [
        ("self", "Вера"), ("address", "Ксюш"), ("address", "Тимур"),
    ]
    assert {"speakers": ["speaker_2"], "text": "Да, посмотрела, две правки."} in found[1]["context"]


def test_overlap_is_not_evidence() -> None:
    segments = talk((1, "Кто на связи?"), (2, "Я."))
    segments.append(Segment(20, 24, "Меня зовут Вера.", speakers=("speaker_1", "speaker_2")))
    assert verdict(segments, propose(2, "Вера", "Меня зовут Вера"))[0] == []


def test_consecutive_segments_are_one_turn() -> None:
    turns = conversation(talk((1, "Ксюш,"), (1, "ты тут?"), (2, "Тут.")))
    assert [turn.text for turn in turns] == ["Ксюш, ты тут?", "Тут."]
    assert find_mentions(turns)[0].kind == "address"


def _bundle(tmp_path: Path, segments: list[Segment], **kwargs) -> Path:
    source = tmp_path / "source.wav"
    source.write_bytes(b"fixture")
    return write_bundle(
        tmp_path / "result",
        media=MediaInfo(source, 40.0, "pcm_s16le", 16000, 1),
        hypotheses=[Hypothesis("model", "ru", 0.2, segments)],
        lexical_segments=segments,
        readable_segments=segments,
        review_items=[],
        corrections=[],
        suggestions=[],
        mode="fast",
        offline=True,
        diarization=Diarization("fluidaudio", 0.7, [SpeakerTurn(0, 40, ("speaker_1",))]),
        **kwargs,
    )


def test_script_lists_checks_and_signs(tmp_path: Path, monkeypatch, capsys) -> None:
    output = _bundle(tmp_path, MEETING)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["name_clues"] == 3
    assert name_speakers.main([str(output)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["unnamed"] == ["speaker_1", "speaker_2", "speaker_3"] and len(listed["clues"]) == 3

    answer = [
        {"speaker": 1, "name": "Вера", "quote": "меня зовут Вера"},
        {"speaker": "Спикер 3", "name": "Егор", "quote": "Егор говорил, что срок"},
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(answer)))
    assert name_speakers.main([str(output), "--apply", "-"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [item["name"] for item in result["applied"]] == ["Вера"]
    assert [item["name"] for item in result["refused"]] == ["Егор"]
    readable = (output / "readable.md").read_text()
    assert "Вера: Добрый день" in readable and "Спикер 3: Да, на неделю" in readable
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["speaker_names"] == {"speaker_1": "Вера"}
    assert manifest["speaker_name_evidence"]["speaker_1"]["quote"] == "меня зовут Вера"

    # Человек назвал метку сам: цитата больше ничего не доказывает.
    rename_speakers(output, {"speaker_1": "Вероника"})
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["speaker_names"] == {"speaker_1": "Вероника"}
    assert "speaker_name_evidence" not in manifest


def test_script_explains_bad_input(tmp_path: Path, capsys) -> None:
    output = _bundle(tmp_path, MEETING)
    answer = tmp_path / "answer.json"
    answer.write_text('[{"speaker": 1, "name": "Вера"}]', encoding="utf-8")
    assert name_speakers.main([str(output), "--apply", str(answer)]) == 2
    assert "quote" in capsys.readouterr().err
    assert name_speakers.main([str(tmp_path / "нет")]) == 2


def test_no_clues_are_promised_when_everyone_is_named(tmp_path: Path) -> None:
    names = {"speaker_1": "Вера", "speaker_2": "Ксения", "speaker_3": "Тимур"}
    output = _bundle(tmp_path, MEETING, speaker_names=names)
    assert json.loads((output / "manifest.json").read_text())["name_clues"] == 0
