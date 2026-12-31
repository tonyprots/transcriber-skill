"""Parakeet изредка пишет `<unk>` и приклеивает «x» к последней точке: в текст они не попадают."""
from __future__ import annotations

import pytest

from audio_transcription.backends import clean_onnx_text


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Der Bericht ist fertig.x", "Der Bericht ist fertig."),
        ("Ist der Bericht fertig?x ", "Ist der Bericht fertig?"),
        ("Er kam am 16<unk> Platz an.", "Er kam am 16 Platz an."),
        ("<unk>", ""),
        ("Wir nutzen Version 2.x", "Wir nutzen Version 2.x"),
        ("Das ist Mac OS X", "Das ist Mac OS X"),
        ("Der Wert ist x.", "Der Wert ist x."),
        ("Встреча завтра.", "Встреча завтра."),
    ],
)
def test_clean_onnx_text(raw: str, clean: str) -> None:
    assert clean_onnx_text(raw) == clean
