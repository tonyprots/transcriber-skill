"""Проверка голосов: векторы не выходят из воркера, метки не меняются, сомнения видны."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from audio_transcription import cli
from audio_transcription.diarization import voice_doubts
from audio_transcription.diarization_worker import voice_windows
from audio_transcription.models import Diarization, Hypothesis, MediaInfo, Segment, SpeakerTurn
from audio_transcription.render import rename_speakers, write_bundle


def _exported(tmp_path: Path, *items: tuple[float, float, int, list[float]]) -> Path:
    path = tmp_path / "voices.json"
    path.write_text(
        json.dumps([{"startTime": s, "endTime": e, "cluster": c, "embedding256": v} for s, e, c, v in items]),
        encoding="utf-8",
    )
    return path


def test_vectors_are_erased_and_only_similarities_leave(tmp_path: Path) -> None:
    path = _exported(tmp_path, (0, 10, 0, [3.0, 0.0]), (10, 20, 1, [0.0, 5.0]))
    windows = voice_windows(path)
    assert not path.exists()
    assert windows == [
        {"start": 0.0, "end": 10.0, "scores": {"S1": 1.0, "S2": 0.0}},
        {"start": 10.0, "end": 20.0, "scores": {"S1": 0.0, "S2": 1.0}},
    ]


@pytest.mark.parametrize("text", ["не json", "{}", "[]", '[{"cluster": 0}]'])
def test_broken_export_never_breaks_diarization(tmp_path: Path, text: str) -> None:
    path = tmp_path / "voices.json"
    path.write_text(text, encoding="utf-8")
    assert voice_windows(path) == []
    assert not path.exists()
    assert voice_windows(tmp_path / "нет.json") == []


def test_one_voice_has_nobody_to_be_confused_with(tmp_path: Path) -> None:
    assert voice_windows(_exported(tmp_path, (0, 10, 0, [1.0, 0.0]), (10, 20, 0, [1.0, 0.1]))) == []


def _turn(start: float, end: float, *speakers: str) -> SpeakerTurn:
    return SpeakerTurn(start, end, speakers)


def _said(start: float, end: float, *speakers: str) -> Segment:
    return Segment(start, end, "реплика", speakers=speakers)


RAW = [_turn(0, 10, "S2"), _turn(10, 20, "S1"), _turn(20, 30, "S2")]
# Скилл нумерует голоса по первому появлению, FluidAudio — по-своему.
TURNS = [_turn(0, 10, "speaker_1"), _turn(10, 20, "speaker_2"), _turn(20, 30, "speaker_1")]
WINDOWS = [
    {"start": 0.0, "end": 10.0, "scores": {"S1": 0.2, "S2": 0.9}},
    {"start": 10.0, "end": 20.0, "scores": {"S1": 0.9, "S2": 0.2}},
    {"start": 20.0, "end": 30.0, "scores": {"S1": 0.8, "S2": 0.3}},
]


def test_reply_closer_to_another_label_is_doubted() -> None:
    segments = [_said(0, 10, "speaker_1"), _said(10, 20, "speaker_2"), _said(20, 30, "speaker_1")]
    doubts = voice_doubts(segments, TURNS, RAW, WINDOWS)
    assert doubts == [
        {"start": 20, "end": 30, "speakers": ["speaker_1"], "closer_to": "speaker_2", "text": "реплика"}
    ]


def test_equal_voices_are_not_a_doubt() -> None:
    windows = [{"start": 0.0, "end": 10.0, "scores": {"S1": 0.5, "S2": 0.5}}]
    assert voice_doubts([_said(0, 10, "speaker_1")], TURNS, RAW, windows) == []


@pytest.mark.parametrize("speakers", [("unknown",), ("speaker_1", "speaker_2"), ()])
def test_nothing_to_compare_with(speakers: tuple[str, ...]) -> None:
    assert voice_doubts([_said(20, 30, *speakers)], TURNS, RAW, WINDOWS) == []


def test_no_windows_or_one_label_means_no_doubts() -> None:
    assert voice_doubts([_said(20, 30, "speaker_1")], TURNS, RAW, []) == []
    one = [_turn(0, 30, "speaker_1")]
    assert voice_doubts([_said(20, 30, "speaker_1")], one, RAW, WINDOWS) == []


def test_ghost_given_to_a_neighbour_is_not_the_voice_of_the_label() -> None:
    raw = [_turn(0, 10, "S1"), _turn(10, 12, "S3"), _turn(12, 30, "S2")]
    turns = [_turn(0, 12, "speaker_1"), _turn(12, 30, "speaker_2")]
    windows = [{"start": 0.0, "end": 10.0, "scores": {"S1": 0.9, "S2": 0.4, "S3": 0.1}}]
    assert voice_doubts([_said(0, 10, "speaker_1")], turns, raw, windows) == []


def test_doubts_reach_the_report_without_touching_labels(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"fixture")
    segments = [_said(0, 10, "speaker_1"), _said(20, 30, "speaker_1")]
    doubts = voice_doubts(segments, TURNS, RAW, WINDOWS)
    output = write_bundle(
        tmp_path / "result",
        media=MediaInfo(source, 30.0, "pcm_s16le", 16000, 1),
        hypotheses=[Hypothesis("model", "ru", 0.2, segments)],
        lexical_segments=segments,
        readable_segments=segments,
        review_items=[],
        corrections=[],
        suggestions=[],
        mode="fast",
        offline=True,
        diarization=Diarization("fluidaudio", 0.7, TURNS),
        speaker_doubts=doubts,
    )
    report = (output / "review-needed.md").read_text()
    assert "## Кто говорит: проверить — 1" in report
    assert "[00:00:20.000] подписано «Спикер 1», голос ближе к «Спикер 2»: реплика" in report
    assert "не найдено" not in report
    assert json.loads((output / "manifest.json").read_text())["speaker_doubts"] == 1
    assert json.loads((output / "segments.json").read_text())["speaker_doubts"] == doubts
    assert "Спикер 2" not in (output / "readable.md").read_text()

    # Имя подписано позже — отчёт называет человека так же, как текст.
    rename_speakers(output, {"speaker_1": "Анна"})
    rename_speakers(output, {"speaker_2": "Пётр"})
    named = (output / "review-needed.md").read_text()
    assert "подписано «Анна», голос ближе к «Пётр»: реплика" in named
    assert named == report.replace("Спикер 1", "Анна").replace("Спикер 2", "Пётр")


def test_old_cached_diarization_is_not_reused() -> None:
    """В ней нет похожестей голосов: проверка молча оказалась бы пустой."""
    args = cli.build_parser().parse_args(["a.wav", "--diarize"])
    payload = cli.diarization_cache_payload(args, "fluidaudio", 0.7, "sha", None)
    assert payload["pipeline"] == "0.7"
