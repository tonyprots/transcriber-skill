"""Прогон релиза на настоящих весах: путь целиком, а не качество.

Запускается `pytest -m slow` перед тегом и в `.github/workflows/release-smoke.yml`
на Linux и macOS. Проверяет то, что не ловят тесты с подменёнными бэкендами:
закреплённые веса скачиваются и грузятся, пачка из двух записей доходит до
манифеста, и в манифесте — те ревизии, что в каталоге. WER здесь не считается:
фразы выбраны так, что обе модели распознают их без ошибок, и искомое слово —
проверка того, что текст вообще пришёл.
"""
from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path

import pytest

from audio_transcription import cli
from audio_transcription.catalog import (
    CATALOG,
    FASTER_WHISPER_FALLBACK,
    GIGAAM_RUSSIAN,
    WHISPER_TURBO,
    parakeet_entry,
    route_entries,
    unpinned,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "smoke"
EXPECTED = {
    "common_voice_ru_18988622": "принципами",
    "common_voice_ru_26606848": "инструменты",
}

ENGLISH = "fleurs_en_5910253289107526048"
WHISPER = (
    WHISPER_TURBO.model
    if (platform.system(), platform.machine()) == ("Darwin", "arm64")
    else "faster-whisper-medium"
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нужен ffmpeg"),
]


def test_release_path_on_pinned_weights(tmp_path: Path) -> None:
    assert not unpinned(), "смоук релиза гоняется только на закреплённых весах"
    output = tmp_path / "out"
    sources = [str(FIXTURES / f"{name}.mp3") for name in EXPECTED]
    results = cli.run_batch(
        cli.build_parser().parse_args(
            [*sources, "--output", str(output), "--mode", "max", "--language", "ru", "--no-cache", "--quiet"]
        )
    )
    failed = [item for item in results if item.get("error")]
    assert not failed, failed
    pinned = {entry.model: entry.revision for entry in CATALOG if entry.revision}
    for name, word in EXPECTED.items():
        result = output / name
        manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == 9
        revisions = manifest["model_revisions"]
        assert revisions, "манифест не назвал ни одной модели"
        for model, revision in revisions.items():
            if model in pinned:
                assert revision == pinned[model], f"{model}: {revision} вместо закреплённой"
        raw = json.loads((result / "raw.json").read_text(encoding="utf-8"))
        # Какие модели реально отработали: на Linux русский маршрут идёт
        # целиком, меняется только проверяющая — faster-whisper вместо MLX.
        models = [hypothesis["model"] for hypothesis in raw["hypotheses"]]
        assert models[0] == GIGAAM_RUSSIAN.model, models
        assert models[1:] == [WHISPER], models
        for hypothesis in raw["hypotheses"]:
            weights = hypothesis["metadata"].get("weights")
            if weights is not None:
                assert weights["pinned"], f"{hypothesis['model']} загрузила незакреплённые веса"
        assert word in (result / "readable.md").read_text(encoding="utf-8").lower()


@pytest.mark.parametrize(
    ("language", "mode"),
    [("en", "max"), ("de", "fast")],
    ids=["английский с проверкой", "Parakeet основной"],
)
def test_parakeet_routes_on_pinned_weights(tmp_path: Path, language: str, mode: str) -> None:
    """До 0.27 смоук слушал только русский, и пропавшую ревизию Parakeet не заметил никто."""
    assert not unpinned(), "смоук релиза гоняется только на закреплённых весах"
    parakeet = parakeet_entry()
    output = tmp_path / "out"
    cli.run(
        cli.build_parser().parse_args(
            [str(FIXTURES / f"{ENGLISH}.mp3"), "--output", str(output), "--mode", mode,
             "--language", language, "--no-cache", "--quiet"]
        )
    )
    raw = json.loads((output / "raw.json").read_text(encoding="utf-8"))
    models = [hypothesis["model"] for hypothesis in raw["hypotheses"]]
    assert models == ([WHISPER, parakeet.model] if language == "en" else [parakeet.model])
    weights = next(
        item["metadata"]["weights"] for item in raw["hypotheses"] if item["model"] == parakeet.model
    )
    assert weights == {"revision": parakeet.revision, "pinned": True}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_revisions"][parakeet.model] == parakeet.revision
    assert "protein" in (output / "readable.md").read_text(encoding="utf-8").lower()


def test_pinned_revisions_are_still_on_the_hub() -> None:
    """Автор репозитория может переписать историю, и закреплённый коммит исчезает.

    Кэш моделей в CI это скрывает: веса уже скачаны, а новый пользователь
    получает незакреплённый `main`. Так 2026-12 пропала ревизия Parakeet.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RevisionNotFoundError

    entries = {
        entry.key: entry
        for apple in (True, False)
        for entry in route_entries("all", apple=apple, diarize=True)
    }
    assert FASTER_WHISPER_FALLBACK.key in entries and WHISPER_TURBO.key in entries
    gone, unknown = [], []
    for entry in entries.values():
        try:
            HfApi().model_info(entry.repo, revision=entry.revision, timeout=20)
        except RevisionNotFoundError:
            gone.append(f"{entry.label}: {entry.repo}@{entry.revision}")
        except Exception as error:  # noqa: BLE001 — сеть и лимит запросов не повод ронять релиз
            unknown.append(f"{entry.repo}: {type(error).__name__}")
    assert not gone, "\n".join(gone)
    if unknown:
        pytest.skip("Hub не ответил: " + ", ".join(unknown))
