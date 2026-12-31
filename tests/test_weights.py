"""Закреплённые веса: что качаем, что возвращаем, как падаем, если коммит пропал."""
from __future__ import annotations

from pathlib import Path

import pytest
from huggingface_hub.errors import RemoteEntryNotFoundError, RevisionNotFoundError

from audio_transcription import catalog, weights


def _snapshot(tmp_path: Path, revision: str) -> str:
    path = tmp_path / "models--x" / "snapshots" / revision
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def test_fetch_asks_for_pinned_revision(tmp_path: Path) -> None:
    calls = []

    def download(repo, **kwargs):
        calls.append((repo, kwargs))
        return _snapshot(tmp_path, kwargs["revision"])

    found = weights.fetch(catalog.GIGAAM_RUSSIAN, download=download)
    assert calls[0][0] == catalog.GIGAAM_RUSSIAN.repo
    assert calls[0][1]["revision"] == catalog.GIGAAM_RUSSIAN.revision
    # Только файлы E2E RNNT: репозиторий держит все варианты GigaAM сразу.
    # У v4 энкодер общий для обеих голов, а E2E-голова — свои декодер и joint.
    patterns = calls[0][1]["allow_patterns"]
    assert any("rnnt_encoder" in pattern for pattern in patterns)
    assert any("rnnt_e2e_decoder" in pattern for pattern in patterns)
    assert not any("rnnt_decoder" in pattern and "e2e" not in pattern for pattern in patterns)
    assert not any(pattern.startswith("v?_ctc") for pattern in calls[0][1]["allow_patterns"])
    assert found.revision == catalog.GIGAAM_RUSSIAN.revision
    assert found.pinned


def test_unpin_takes_main(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRANSCRIBER_UNPIN", "1")

    def download(repo, **kwargs):
        assert kwargs["revision"] is None
        return _snapshot(tmp_path, "f" * 40)

    found = weights.fetch(catalog.SILERO_VAD, download=download)
    assert found.revision == "f" * 40
    assert not found.pinned


class _Gone(RevisionNotFoundError):
    def __init__(self) -> None:  # без HTTP-ответа: нужен только тип
        Exception.__init__(self, "коммита больше нет")


class _NoFile(RemoteEntryNotFoundError):
    """Так Hub отвечает на файл из пропавшей ревизии."""

    def __init__(self) -> None:
        Exception.__init__(self, "нет такого файла")


@pytest.mark.parametrize("error", [_Gone, _NoFile])
def test_vanished_commit_is_served_from_cache_first(tmp_path: Path, error) -> None:
    def download(repo, **kwargs):
        if not kwargs.get("local_files_only"):
            raise error()
        return _snapshot(tmp_path, kwargs["revision"])

    warnings: list[str] = []
    found = weights.fetch(catalog.SILERO_VAD, download=download, warn=warnings.append)
    assert found.pinned
    assert warnings == []


@pytest.mark.parametrize("error", [_Gone, _NoFile])
def test_vanished_commit_falls_back_to_main_loudly(tmp_path: Path, error) -> None:
    def download(repo, **kwargs):
        if kwargs.get("revision"):
            if kwargs.get("local_files_only"):
                raise FileNotFoundError("в кэше нет")
            raise error()
        return _snapshot(tmp_path, "e" * 40)

    warnings: list[str] = []
    found = weights.fetch(catalog.SILERO_VAD, download=download, warn=warnings.append)
    assert found.revision == "e" * 40
    assert not found.pinned
    assert "больше нет" in warnings[0]


def test_models_outside_catalog_load_by_name() -> None:
    assert weights.weights_for("large-v3") is None
    # FluidAudio ставится своим скриптом в свой каталог, не через кэш HF.
    assert weights.weights_for(catalog.FLUIDAUDIO.model) is None


@pytest.mark.parametrize(
    "entry",
    [e for e in catalog.CATALOG if e.family in {"vad", "gigaam", "onnx"} and not e.base_model],
)
def test_onnx_patterns_follow_onnx_asr(entry) -> None:
    pytest.importorskip("onnx_asr")
    patterns = weights.allow_patterns(entry)
    assert "config.json" in patterns
    assert len(patterns) > 2, entry.key


def _args(**overrides):
    from types import SimpleNamespace

    return SimpleNamespace(**({"whisper_model": None} | overrides))


def test_cache_signature_follows_revision(monkeypatch, tmp_path: Path) -> None:
    """Перезалитые веса обязаны менять ключ кэша, иначе вернётся старая гипотеза."""
    from audio_transcription import cli

    spec = catalog.GIGAAM_RUSSIAN.spec
    pinned = cli.weights_signature(_args(), spec)
    assert pinned[catalog.GIGAAM_RUSSIAN.model] == catalog.GIGAAM_RUSSIAN.revision
    assert pinned[catalog.SILERO_VAD.model] == catalog.SILERO_VAD.revision

    monkeypatch.setenv("TRANSCRIBER_UNPIN", "1")
    monkeypatch.setattr(catalog, "hf_cache_dir", lambda: tmp_path)
    ref = tmp_path / catalog.GIGAAM_RUSSIAN.cache_dir / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("b" * 40, encoding="utf-8")
    unpinned = cli.weights_signature(_args(), spec)
    assert unpinned[catalog.GIGAAM_RUSSIAN.model] == "b" * 40
    assert cli.cache_key("primary", {"weights": pinned}) != cli.cache_key("primary", {"weights": unpinned})


def test_whisper_signature_covers_both_backends() -> None:
    from audio_transcription import cli

    signature = cli.weights_signature(_args(), catalog.WHISPER_TURBO.spec)
    assert signature[catalog.WHISPER_TURBO.model] == catalog.WHISPER_TURBO.revision
    assert signature[catalog.FASTER_WHISPER_FALLBACK.model] == catalog.FASTER_WHISPER_FALLBACK.revision


def test_foreign_weights_are_not_cached_under_pinned_key() -> None:
    from audio_transcription import cli

    signature = {"gigaam-v3-e2e-rnnt": "a" * 40}
    assert cli.weights_as_keyed({"weights": {"revision": "a" * 40, "pinned": True}}, signature)
    assert not cli.weights_as_keyed({"weights": {"revision": "e" * 40, "pinned": False}}, signature)
    # Старые гипотезы без поля и модели вне каталога кэшируются как раньше.
    assert cli.weights_as_keyed({}, signature)


def test_manifest_names_loaded_weights_and_warns_when_unpinned() -> None:
    from types import SimpleNamespace

    from audio_transcription import cli

    loaded = SimpleNamespace(model="gigaam-v3-e2e-rnnt", metadata={"weights": {"revision": "e" * 40, "pinned": False}})
    warnings: list[str] = []
    found = cli.loaded_revisions({"gigaam-v3-e2e-rnnt": "a" * 40}, [loaded], warnings)
    assert found == {"gigaam-v3-e2e-rnnt": "e" * 40}
    assert "не закреплённые" in warnings[0]


def test_silent_download_bars_still_report_bytes() -> None:
    """Полосы загрузки молчат, но байты доходят до слушателя.

    Без этого первая закачка весов в изолированном воркере не оставляла
    следов ни в progress.json, ни в логе, и сторож зависаний убивал воркер.
    """
    heard: list[tuple[float, int]] = []
    silent = weights._silent_tqdm()
    with weights.download_listener(lambda n, bar: heard.append((n, bar))):
        transfer = silent(total=3_000_000, unit="B", unit_scale=True)
        transfer.update(1_000_000)
        transfer.update(-1)  # откат на докачке: не рост
        files = silent(total=5, unit="it")
        files.update(1)  # «Fetching 5 files» — не байты
        transfer.close()
        files.close()
    assert heard == [(1_000_000, id(transfer))]
    after = silent(total=1, unit="B")
    after.update(1)  # слушатель снят — молчим
    assert len(heard) == 1


def test_download_heartbeat_writes_only_on_growth(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(weights.time, "monotonic", lambda: clock[0])
    written: list[str] = []
    heartbeat = weights.DownloadHeartbeat(written.append, "загрузка весов")
    heartbeat(2_000_000, 1)
    heartbeat(2_000_000, 1)  # та же секунда — не пишем
    clock[0] = 1.5
    heartbeat(1_000_000, 1)
    heartbeat(4_000_000, 2)  # вторая полоса того же потока
    clock[0] = 3.0
    heartbeat(1_000_000, 2)
    assert written == ["загрузка весов: 2 МБ", "загрузка весов: 5 МБ"]


@pytest.fixture
def dev_hub(monkeypatch, tmp_path: Path):
    """Два репозитория: полная v4 и заменённые части GigaAM-Dev."""
    monkeypatch.setattr(weights, "assembled_dir", lambda: tmp_path / "models")
    base, dev = catalog.GIGAAM_RUSSIAN, catalog.GIGAAM_DEV
    calls = []

    def download(repo, *, revision=None, allow_patterns=None, **_kwargs):
        calls.append((repo, revision, allow_patterns))
        folder = tmp_path / repo.replace("/", "--") / "snapshots" / (revision or "f" * 40)
        folder.mkdir(parents=True, exist_ok=True)
        names = (
            catalog.GIGAAM_DEV_PARTS
            if repo == dev.repo
            else ("config.json", "v4_rnnt_encoder.onnx", "vocab.txt", *catalog.GIGAAM_DEV_PARTS.values())
        )
        for name in names:
            (folder / name).write_text(f"{repo}:{name}", encoding="utf-8")
        return str(folder)

    download.calls = calls
    download.base, download.dev = base, dev
    return download


def test_dev_model_is_v4_with_two_parts_replaced(dev_hub) -> None:
    found = weights.fetch(catalog.GIGAAM_DEV, download=dev_hub)
    text = {item.name: item.read_text(encoding="utf-8") for item in found.path.iterdir()}
    for part, name in catalog.GIGAAM_DEV_PARTS.items():
        assert text[name] == f"{dev_hub.dev.repo}:{part}"
    assert text["v4_rnnt_encoder.onnx"] == f"{dev_hub.base.repo}:v4_rnnt_encoder.onnx"
    assert found.pinned and found.revision == dev_hub.dev.revision
    # Из репозитория Dev берутся только части: словарь и описание — от v4.
    assert dev_hub.calls[1] == (dev_hub.dev.repo, dev_hub.dev.revision, list(catalog.GIGAAM_DEV_PARTS))
    # Основа при этом не тронута, а повторная сборка ничего не ломает.
    again = weights.fetch(catalog.GIGAAM_DEV, download=dev_hub)
    assert again.path == found.path
    assert not [item for item in found.path.iterdir() if item.name.startswith(".")]


NAMED = [entry for entry in catalog.CATALOG if entry.files] + [catalog.PARAKEET_FULL]


def _needs_its_library(entry) -> None:
    # Имена файлов MLX-моделей знает mlx-audio. На Linux его нет, и этих
    # моделей скилл там не качает.
    if entry.family in {"whisper", "diarization"}:
        pytest.importorskip("mlx_audio")


@pytest.mark.parametrize("entry", [e for e in NAMED if not e.base_model], ids=lambda entry: entry.key)
def test_pinned_weights_do_not_need_the_repository_listing(entry, monkeypatch, tmp_path: Path) -> None:
    """Список файлов Hugging Face закрывает лимитом раньше самих файлов."""
    _needs_its_library(entry)
    import huggingface_hub

    asked = []

    def one_file(repo, name, *, revision=None, **_kwargs):
        asked.append((repo, name, revision))
        return str(tmp_path / "snapshots" / revision / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", one_file)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_a, **_k: pytest.fail("запрошен список"))
    found = weights.fetch(entry)
    assert asked == [(entry.repo, name, entry.revision) for name in entry.files]
    assert found.path == tmp_path / "snapshots" / entry.revision
    assert found.pinned


@pytest.mark.parametrize("entry", NAMED, ids=lambda entry: entry.key)
def test_named_files_cover_what_the_library_asks_for(entry) -> None:
    """Сменили ревизию или модель, а имена забыли — прогон упал бы у пользователя."""
    _needs_its_library(entry)
    from fnmatch import fnmatch

    patterns = weights.allow_patterns(entry) or []
    assert all(any(fnmatch(name, pattern) for pattern in patterns) for name in entry.files)
    if entry.family in {"vad", "gigaam", "onnx"} and not entry.base_model:
        optional = {"config.json", "config.yaml"}
        needed = [p for p in patterns if p not in optional and not p.endswith("?data")]
        assert all(any(fnmatch(name, pattern) for name in entry.files) for pattern in needed)


def test_rate_limit_is_not_a_vanished_commit(monkeypatch) -> None:
    """Лимит или обрыв не повод молча взять непроверенные веса с `main`."""
    import huggingface_hub

    def limited(*_args, **_kwargs):
        raise OSError("429 Too Many Requests")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", limited)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_a, **_k: pytest.fail("ушли на main"))
    with pytest.raises(OSError, match="429"):
        weights.fetch(catalog.SILERO_VAD)


def test_only_abandoned_models_still_need_the_listing() -> None:
    # Ревизия canary-en пропала с Hub, в маршрутах её нет; FluidAudio знает
    # имена сам (`fluid_models.PUBLISHED`).
    assert {e.key for e in catalog.CATALOG if e.repo and not e.files} == {"canary-en", "fluidaudio"}


def test_unpinned_weights_still_use_the_listing(monkeypatch, tmp_path: Path) -> None:
    import huggingface_hub

    monkeypatch.setenv("TRANSCRIBER_UNPIN", "1")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *_a, **_k: pytest.fail("имена другой ревизии"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_a, **_k: _snapshot(tmp_path, "f" * 40))
    assert not weights.fetch(catalog.SILERO_VAD).pinned


def test_dev_model_on_unpinned_base_is_not_called_pinned(dev_hub, monkeypatch) -> None:
    monkeypatch.setenv("TRANSCRIBER_UNPIN", "1")
    found = weights.fetch(catalog.GIGAAM_DEV, download=dev_hub)
    assert not found.pinned
    assert found.revision != catalog.GIGAAM_DEV.revision


def test_dev_cache_signature_follows_both_repositories() -> None:
    from audio_transcription import cli

    signature = cli.weights_signature(_args(), catalog.GIGAAM_DEV.spec)
    assert signature[catalog.GIGAAM_DEV.model] == catalog.GIGAAM_DEV.revision
    assert signature[catalog.GIGAAM_RUSSIAN.model] == catalog.GIGAAM_RUSSIAN.revision
