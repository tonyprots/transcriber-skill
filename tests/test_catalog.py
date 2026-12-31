"""Каталог моделей: сравнение версий, устаревание замера, размеры, ревизии.

Логика здесь тихая: она ничего не переключает, только предупреждает. Поэтому
ошибка в ней не роняет прогон, а молча лишает пользователя сигнала — и увидеть
её можно только тестом.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from audio_transcription import catalog
from audio_transcription.catalog import (
    CATALOG,
    GIGAAM_RUSSIAN,
    SILERO_VAD,
    VOSK_RUSSIAN,
    WHISPER_TURBO,
    entry_for_model,
    format_gb,
    local_revision,
    revisions_for_models,
    route_download_gb,
    route_entries,
    search_term,
    staleness_warnings,
)


def test_newer_variants_finds_next_major() -> None:
    assert GIGAAM_RUSSIAN.newer_variants(["gigaam-v5-e2e-rnnt"]) == ["gigaam-v5-e2e-rnnt"]


def test_newer_variants_ignores_other_families_and_older() -> None:
    """Сосед по семейству — не более новая версия той же модели."""
    candidates = [
        "gigaam-v4-e2e-ctc",  # другая архитектура
        "gigaam-v3-e2e-rnnt",  # версия ниже
        "gigaam-v4-e2e-rnnt",  # она сама
        "whisper-v9",  # другое семейство
    ]
    assert GIGAAM_RUSSIAN.newer_variants(candidates) == []


def test_newer_variants_sorts_by_number_not_text() -> None:
    """«v10» больше «v5», хотя лексикографически меньше — иначе совет устареет."""
    found = GIGAAM_RUSSIAN.newer_variants(
        ["gigaam-v5-e2e-rnnt", "gigaam-v10-e2e-rnnt", "gigaam-v7-e2e-rnnt"]
    )
    assert found == ["gigaam-v10-e2e-rnnt", "gigaam-v7-e2e-rnnt", "gigaam-v5-e2e-rnnt"]


def test_newer_variants_without_version_in_name() -> None:
    """У Vosk в имени версии нет: сравнивать нечего, и выдумывать не надо."""
    assert VOSK_RUSSIAN.newer_variants(["alphacep/vosk-model-ru-v2"]) == []


def test_newer_variants_survives_garbage() -> None:
    assert GIGAAM_RUSSIAN.newer_variants(None) == []
    assert GIGAAM_RUSSIAN.newer_variants([None, 42, object()]) == []


def test_newer_repos_compares_full_repository_name() -> None:
    assert GIGAAM_RUSSIAN.newer_repos(["istupakov/gigaam-v5-onnx"]) == ["istupakov/gigaam-v5-onnx"]
    assert GIGAAM_RUSSIAN.newer_repos(["someone-else/gigaam-v5-onnx"]) == []


def test_search_term_covers_neighbouring_versions() -> None:
    assert search_term("istupakov/gigaam-v3-onnx") == "gigaam"
    assert search_term("alphacep/vosk-model-ru") == "vosk-model-ru"


def test_age_and_staleness_use_shelf_life() -> None:
    fresh = date(2026, 12, 4)
    assert GIGAAM_RUSSIAN.age_days(fresh) == 0
    assert not GIGAAM_RUSSIAN.is_stale(date(2027, 6, 1))  # 179 дней
    assert GIGAAM_RUSSIAN.is_stale(date(2027, 6, 3))  # 181 день
    # У VAD замера нет, и «устаревшим» он не становится никогда.
    assert SILERO_VAD.age_days(date(2030, 1, 1)) is None
    assert not SILERO_VAD.is_stale(date(2030, 1, 1))


def test_staleness_warnings_silent_while_calibration_is_fresh(monkeypatch) -> None:
    monkeypatch.setattr(catalog, "known_asr_names", lambda: ())
    assert staleness_warnings([GIGAAM_RUSSIAN.model], today=date(2026, 12, 16)) == []


def test_staleness_warnings_report_oldest_measurement(monkeypatch) -> None:
    monkeypatch.setattr(catalog, "known_asr_names", lambda: ())
    warnings = staleness_warnings(
        [GIGAAM_RUSSIAN.model, VOSK_RUSSIAN.model], today=date(2027, 8, 1)
    )
    assert len(warnings) == 1
    # Оба устарели, названо самое старое число дней — у Vosk (GigaAM — 240).
    assert "323 дн." in warnings[0]
    assert GIGAAM_RUSSIAN.label in warnings[0] and VOSK_RUSSIAN.label in warnings[0]


def test_staleness_warnings_notice_newer_model_in_library(monkeypatch) -> None:
    monkeypatch.setattr(catalog, "known_asr_names", lambda: ("gigaam-v5-e2e-rnnt",))
    warnings = staleness_warnings([GIGAAM_RUSSIAN.model], today=date(2026, 12, 16))
    assert len(warnings) == 1
    assert "gigaam-v5-e2e-rnnt" in warnings[0]
    assert "замера WER" in warnings[0]


def test_staleness_warnings_ignore_unknown_models(monkeypatch) -> None:
    monkeypatch.setattr(catalog, "known_asr_names", lambda: ())
    assert staleness_warnings(["модель-которой-нет"], today=date(2030, 1, 1)) == []


def test_entry_for_model_respects_quantization() -> None:
    assert entry_for_model("gigaam-multilingual-ctc", "int8") is not None
    assert entry_for_model("gigaam-multilingual-ctc") is None


def test_both_parakeet_builds_resolve_to_their_own_revision() -> None:
    """В одном репозитории две сборки: по квантизации различаются и веса, и коммит."""
    name = catalog.PARAKEET.model
    assert entry_for_model(name, "int8") is catalog.PARAKEET
    assert entry_for_model(name) is catalog.PARAKEET_FULL
    assert catalog.PARAKEET_FULL not in CATALOG, "новым пользователям её не предлагаем"
    # Манифест знает только имя и называет закреплённую сборку, а не прежнюю.
    assert revisions_for_models([name]) == {name: catalog.PARAKEET.revision}


def test_cache_dir_matches_hugging_face_layout() -> None:
    assert GIGAAM_RUSSIAN.cache_dir == "models--istupakov--gigaam-v4-onnx"
    # FluidAudio лежит не в кэше HF, а в Application Support.
    assert catalog.FLUIDAUDIO.cache_dir is None


def test_route_entries_match_what_prefetch_downloads() -> None:
    russian = route_entries("ru")
    assert GIGAAM_RUSSIAN in russian and VOSK_RUSSIAN in russian and WHISPER_TURBO in russian
    assert catalog.GIGAAM_MULTILINGUAL_FAST not in russian
    # Вне Apple Silicon Whisper MLX заменяется CPU-сборкой.
    assert catalog.FASTER_WHISPER_FALLBACK in route_entries("ru", apple=False)
    assert catalog.FLUIDAUDIO in route_entries("ru", diarize=True)
    assert catalog.SORTFORMER not in route_entries("ru", diarize=True)
    # Диаризации вне Apple Silicon нет, и качать её незачем.
    assert catalog.FLUIDAUDIO not in route_entries("ru", apple=False, diarize=True)


def test_route_download_size_is_sum_of_catalog() -> None:
    assert route_download_gb("ru") == pytest.approx(
        sum(entry.download_gb for entry in route_entries("ru"))
    )
    assert route_download_gb("en") == pytest.approx(
        sum(entry.download_gb for entry in route_entries("en"))
    )
    # Какой из маршрутов тяжелее — следствие выбора моделей, а не контракт:
    # с приходом Canary английский обогнал русский. Держим только то, что
    # обязано быть верным всегда.
    assert route_download_gb("all") > max(route_download_gb("ru"), route_download_gb("en"))


def test_unknown_route_is_an_error() -> None:
    with pytest.raises(ValueError):
        route_entries("de")


def test_format_gb_switches_to_megabytes_for_small_models() -> None:
    assert format_gb(2.66) == "2,7 ГБ"
    assert format_gb(0.034) == "35 МБ"
    assert format_gb(0.2) == "0,2 ГБ"


def test_local_revision_reads_refs_main(tmp_path: Path) -> None:
    ref = tmp_path / GIGAAM_RUSSIAN.cache_dir / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("322c3b294926abc\n", encoding="utf-8")
    assert local_revision(GIGAAM_RUSSIAN, tmp_path) == "322c3b294926abc"


def test_local_revision_absent_without_cache(tmp_path: Path) -> None:
    assert local_revision(GIGAAM_RUSSIAN, tmp_path) is None
    # У модели вне кэша HF ревизии нет по устройству, а не по отсутствию файла.
    assert local_revision(catalog.FLUIDAUDIO, tmp_path) is None


def test_revisions_for_models_skips_unknown(tmp_path: Path) -> None:
    ref = tmp_path / GIGAAM_RUSSIAN.cache_dir / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("deadbeef", encoding="utf-8")
    found = revisions_for_models([GIGAAM_RUSSIAN.model, "модель-которой-нет"], tmp_path)
    # Закреплённая ревизия, а не та, что последней оказалась в кэше.
    assert found == {GIGAAM_RUSSIAN.model: GIGAAM_RUSSIAN.revision}


def test_unpin_reports_what_lies_in_cache(monkeypatch, tmp_path: Path) -> None:
    ref = tmp_path / GIGAAM_RUSSIAN.cache_dir / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("deadbeef", encoding="utf-8")
    monkeypatch.setenv("TRANSCRIBER_UNPIN", "1")
    assert revisions_for_models([GIGAAM_RUSSIAN.model], tmp_path) == {GIGAAM_RUSSIAN.model: "deadbeef"}


def test_every_downloadable_entry_is_pinned_to_a_commit() -> None:
    """Имя модели весов не определяет: без коммита замеры описывают неизвестно что."""
    for entry in CATALOG:
        if entry.repo:
            assert entry.revision and re.fullmatch(r"[0-9a-f]{40}", entry.revision), entry.key


def test_every_entry_documents_its_origin() -> None:
    """Каталог — ещё и ответ на «откуда эти веса»: пустых полей в нём быть не должно."""
    for entry in CATALOG:
        assert entry.upstream, entry.key
        assert entry.role, entry.key
        assert entry.calibrated or entry.calibration_note, entry.key


def test_fluidaudio_binary_found_outside_skill_folder(tmp_path, monkeypatch) -> None:
    """Бинарник ищется в env и PATH, а не только в папке скилла.

    Раньше поиск был написан дважды, и doctor смотрел лишь в папку скилла:
    у собравшего бинарник самостоятельно он печатал «✗» там, где диаризация
    работала.
    """
    skill_dir = tmp_path / "skill"           # «скилл» без bin/
    skill_dir.mkdir()
    monkeypatch.delenv("TRANSCRIBER_FLUIDAUDIO_BIN", raising=False)
    monkeypatch.setenv("PATH", "")
    assert catalog.fluidaudio_binary_path(skill_dir=skill_dir) is None

    elsewhere = tmp_path / "bin"
    elsewhere.mkdir()
    binary = elsewhere / "fluidaudiocli"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)

    monkeypatch.setenv("PATH", str(elsewhere))
    assert catalog.fluidaudio_binary_path(skill_dir=skill_dir) == binary.resolve()


def _executable(path: Path, body: str = "#!/bin/sh\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path.resolve()


def _bundled_skill(tmp_path: Path, *, present: bool = True) -> tuple[Path, str]:
    """Скилл с поставочным бинарником (или только с его адресом и суммой)."""
    import hashlib

    skill = tmp_path / "skill"
    folder = skill / "bin" / "macos-arm64"
    folder.mkdir(parents=True)
    body = "#!/bin/sh\n# поставочный\n"
    digest = hashlib.sha256(body.encode()).hexdigest()
    (folder / "fluidaudiocli.sha256").write_text(f"{digest}  fluidaudiocli\n", encoding="utf-8")
    (folder / "fluidaudiocli.url").write_text("https://example.invalid/fluidaudiocli\n", encoding="utf-8")
    if present:
        _executable(folder / "fluidaudiocli", body)
    return skill, digest


def test_fluidaudio_binary_priority(tmp_path, monkeypatch) -> None:
    """Явный путь бьёт переменную, переменная — поставочный, поставочный — PATH.

    PATH раньше обгонял закреплённую сборку, а смена сборки уже давала DER 0,8%
    против 3,7%: случайный fluidaudiocli в PATH не должен подменять замеренный.
    """
    skill, digest = _bundled_skill(tmp_path)
    explicit, from_env = _executable(tmp_path / "explicit"), _executable(tmp_path / "from-env")
    on_path = _executable(tmp_path / "path" / "fluidaudiocli")
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setenv("TRANSCRIBER_FLUIDAUDIO_BIN", str(from_env))

    assert catalog.fluidaudio_binary_path(explicit, skill) == explicit
    assert catalog.choose_fluidaudio_binary(explicit, skill).source == "explicit"
    assert catalog.fluidaudio_binary_path(skill_dir=skill) == from_env
    monkeypatch.delenv("TRANSCRIBER_FLUIDAUDIO_BIN")
    chosen = catalog.choose_fluidaudio_binary(skill_dir=skill)
    assert (chosen.source, chosen.path, chosen.fingerprint) == (
        "bundled",
        (skill / "bin" / "macos-arm64" / "fluidaudiocli").resolve(),
        digest[:12],
    )
    # Поставочного ещё нет, но он докачается: PATH всё равно не обгоняет.
    skill_without, digest_without = _bundled_skill(tmp_path / "fresh", present=False)
    chosen = catalog.choose_fluidaudio_binary(skill_dir=skill_without)
    assert (chosen.source, chosen.path, chosen.fingerprint, chosen.problem) == ("bundled", None, digest_without[:12], None)
    # Офлайн докачать нельзя — тогда PATH, с отпечатком своего файла.
    chosen = catalog.choose_fluidaudio_binary(skill_dir=skill_without, offline=True)
    assert (chosen.source, chosen.path) == ("path", on_path)


@pytest.mark.parametrize("kind", ["missing", "not-executable", "directory"])
@pytest.mark.parametrize("via", ["explicit", "env"])
def test_wrong_explicit_fluidaudio_binary_is_an_error(tmp_path, monkeypatch, kind, via) -> None:
    """Неверный --fluidaudio-bin или TRANSCRIBER_FLUIDAUDIO_BIN не подменяется молча."""
    skill, _digest = _bundled_skill(tmp_path)
    monkeypatch.setenv("PATH", "")
    wrong = tmp_path / "my-build"
    if kind == "not-executable":
        wrong.write_text("#!/bin/sh\n", encoding="utf-8")
        wrong.chmod(0o644)
    elif kind == "directory":
        wrong.mkdir()
    explicit = None
    if via == "explicit":
        explicit = wrong
    else:
        monkeypatch.setenv("TRANSCRIBER_FLUIDAUDIO_BIN", str(wrong))
    chosen = catalog.choose_fluidaudio_binary(explicit, skill)
    assert chosen.source == via
    assert chosen.problem and str(wrong.resolve()) in chosen.problem
    assert catalog.fluidaudio_binary_path(explicit, skill) is None


def test_fluidaudio_fingerprint_follows_file(tmp_path, monkeypatch) -> None:
    import hashlib

    monkeypatch.setenv("PATH", "")
    first = _executable(tmp_path / "first", "#!/bin/sh\n# 1\n")
    second = _executable(tmp_path / "second", "#!/bin/sh\n# 2\n")
    skill = tmp_path / "skill"
    one = catalog.choose_fluidaudio_binary(first, skill)
    assert one.fingerprint == hashlib.sha256(first.read_bytes()).hexdigest()[:12]
    assert catalog.choose_fluidaudio_binary(second, skill).fingerprint != one.fingerprint
    assert catalog.choose_fluidaudio_binary(first, skill).fingerprint == one.fingerprint


def test_tampered_bundled_fluidaudio_is_a_problem(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "")
    skill, _digest = _bundled_skill(tmp_path)
    (skill / "bin" / "macos-arm64" / "fluidaudiocli").write_text("#!/bin/sh\n# подменён\n", encoding="utf-8")
    chosen = catalog.choose_fluidaudio_binary(skill_dir=skill)
    assert chosen.source == "bundled" and "не совпал" in chosen.problem


def test_no_fluidaudio_offline_is_a_problem(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "")
    skill, _digest = _bundled_skill(tmp_path, present=False)
    chosen = catalog.choose_fluidaudio_binary(skill_dir=skill, offline=True)
    assert chosen.path is None and "prefetch_models.py --diarize" in chosen.problem


def test_fluidaudio_binary_ignores_non_executable(tmp_path, monkeypatch) -> None:
    """Файл без флага исполнения — не бинарник: молча запускать его нельзя."""
    monkeypatch.setenv("PATH", "")
    plain = tmp_path / "fluidaudiocli"
    plain.write_text("текст, а не программа", encoding="utf-8")
    plain.chmod(0o644)
    monkeypatch.setenv("TRANSCRIBER_FLUIDAUDIO_BIN", str(plain))
    assert catalog.fluidaudio_binary_path(skill_dir=tmp_path / "skill") is None


def test_bundled_fluidaudio_is_checked_against_published_sum(tmp_path: Path) -> None:
    binary = tmp_path / "bin" / "macos-arm64" / "fluidaudiocli"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"binary")
    import hashlib

    good = hashlib.sha256(b"binary").hexdigest()
    (binary.parent / "fluidaudiocli.sha256").write_text(f"{good}  fluidaudiocli\n", encoding="utf-8")
    assert catalog.bundled_binary_problem(binary, tmp_path) is None

    binary.write_bytes(b"tampered")
    assert "не совпал" in catalog.bundled_binary_problem(binary, tmp_path)
    # Свой бинарник пользователя не сверяется: его он собрал сам.
    own = tmp_path / "own-fluidaudiocli"
    own.write_bytes(b"whatever")
    assert catalog.bundled_binary_problem(own, tmp_path) is None


def test_shipped_fluidaudio_matches_its_sum() -> None:
    skill_dir = Path(catalog.__file__).resolve().parents[2]
    binary = skill_dir / "bin" / "macos-arm64" / "fluidaudiocli"
    if not binary.is_file():
        pytest.skip("бинарника нет в этой поставке")
    assert catalog.bundled_binary_problem(binary, skill_dir) is None
