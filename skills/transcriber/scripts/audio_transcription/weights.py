"""Веса моделей по закреплённой ревизии — единственный путь их скачать и найти.

Раньше каждая библиотека качала свою модель сама и брала `main` репозитория:
имя модели одно, а веса через месяц могли быть другими, и замеры из
references/quality.md переставали описывать прогон молча. Теперь веса берутся
по коммиту из каталога (`ModelEntry.revision`), библиотеке отдаётся локальный
путь, а фактическая ревизия возвращается в метаданные гипотезы.

Коммит неизменяем, поэтому `huggingface_hub` не спрашивает Hub, что сейчас в
`main`: при скачанных весах сеть нужна разве что один раз — за списком файлов
коммита, который он кэширует на диске.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import GIGAAM_DEV_PARTS, ModelEntry, entry_for_model, unpinned

# Тот же набор, что берёт `faster_whisper.download_model`: функция не отдаёт
# его наружу, а качать репозиторий целиком незачем.
FASTER_WHISPER_PATTERNS = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)


@dataclass(frozen=True)
class Weights:
    path: Path
    revision: str | None
    pinned: bool

    def to_dict(self) -> dict[str, Any]:
        return {"revision": self.revision, "pinned": self.pinned}


def _onnx_patterns(entry: ModelEntry) -> list[str]:
    """Файлы, которые onnx-asr качает для этой модели, — его же правилом.

    Репозиторий GigaAM держит все варианты сразу (CTC, RNNT, E2E, int8), и
    снапшот целиком весил бы в разы больше нужного.
    """
    from onnx_asr.loader import create_asr_resolver, create_vad_resolver

    resolver = (
        create_vad_resolver(entry.model)
        if entry.family == "vad"
        else create_asr_resolver(entry.model)
    )
    files = list(resolver.model_type._get_model_files(entry.quantization).values())
    files += [name.removeprefix("**/") for name in files if name.startswith("**/")]
    return [
        "config.json",
        "config.yaml",
        *files,
        *(str(Path(name).with_suffix(".onnx?data")) for name in files if name.endswith(".onnx")),
    ]


def allow_patterns(entry: ModelEntry) -> list[str] | None:
    if entry.base_model:
        return list(GIGAAM_DEV_PARTS)
    if entry.family in {"vad", "gigaam", "onnx"}:
        return _onnx_patterns(entry)
    if entry.family == "whisper-cpu":
        return list(FASTER_WHISPER_PATTERNS)
    if entry.family in {"whisper", "diarization"}:
        from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS

        return list(DEFAULT_ALLOW_PATTERNS)
    return None


def _warn(text: str) -> None:
    print(f"Внимание: {text}", file=sys.stderr, flush=True)


# Слушатель байтов загрузки: (сколько пришло, id полосы). Ставит воркер на
# время своей работы (`download_listener`), чтобы молчащие полосы оставляли
# след для сторожа зависаний.
_listener: Callable[[float, int], None] | None = None


@contextmanager
def download_listener(listener: Callable[[float, int], None]) -> Iterator[None]:
    global _listener
    previous, _listener = _listener, listener
    try:
        yield
    finally:
        _listener = previous


class DownloadHeartbeat:
    """Признак жизни во время загрузки: сколько мегабайт уже пришло.

    Полосы загрузки молчат (`_silent_tqdm`), а сторож зависаний родителя видит
    только progress.json и логи воркера: первая закачка весов медленнее
    ~8 МБ/с убивалась как зависшая. Пишем не чаще раза в секунду и только при
    росте — вставшая закачка по-прежнему ловится. Hub ведёт байты двумя
    полосами сразу (сеть и диск), поэтому считаем по самой длинной.
    """

    def __init__(self, write: Callable[[str], None], label: str, every_seconds: float = 1.0) -> None:
        self._write = write
        self._label = label
        self._every = every_seconds
        self._totals: dict[int, float] = {}
        self._written = 0.0
        self._at = float("-inf")
        self._lock = threading.Lock()

    def __call__(self, received: float, bar: int = 0) -> None:
        with self._lock:
            self._totals[bar] = self._totals.get(bar, 0.0) + received
            now = time.monotonic()
            done = max(self._totals.values())
            if now - self._at < self._every or done <= self._written:
                return
            self._at, self._written = now, done
            self._write(f"{self._label}: {done / 1e6:.0f} МБ")


def _silent_tqdm() -> type:
    from tqdm.auto import tqdm

    class Silent(tqdm):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._counts_bytes = kwargs.get("unit") == "B"
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def update(self, n: float | None = 1) -> bool | None:
            listener = _listener
            if listener is not None and self._counts_bytes and n and n > 0:
                listener(n, id(self))
            return super().update(n)

    return Silent


def assembled_dir() -> Path:
    """Папки моделей, собранных из двух репозиториев: внутри только ссылки на кэш Hub."""
    return Path.home() / ".cache" / "transcriber" / "models"


def _assemble(entry: ModelEntry, base: Weights, parts: Weights) -> Weights:
    """Папка со ссылками: файлы основы, а заменённые части — из своего репозитория.

    Имя папки — ревизии обеих половин, поэтому новая ревизия собирается рядом,
    а идущий прогон старую не теряет. Ссылки ставятся через `os.replace`: два
    прогона могут собирать папку одновременно.
    """
    folder = assembled_dir() / f"{entry.key}-{str(parts.revision)[:12]}-{str(base.revision)[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    sources = {item.name: item for item in base.path.iterdir() if item.is_file()}
    sources.update({name: parts.path / part for part, name in GIGAAM_DEV_PARTS.items()})
    for name, source in sources.items():
        link = folder / f".{name}.{os.getpid()}.{threading.get_ident()}"
        link.unlink(missing_ok=True)
        link.symlink_to(source.resolve(strict=True))
        os.replace(link, folder / name)
    pinned = base.pinned and parts.pinned
    # Основа не с закреплённого коммита — это уже другие веса: своей ревизией
    # заменённых частей их назвать нельзя, иначе гипотеза осядет в кэше как чужая.
    revision = parts.revision if base.pinned else f"{parts.revision}+{base.revision}"
    return Weights(folder, revision, pinned)


def fetch(
    entry: ModelEntry,
    *,
    download: Callable[..., str] | None = None,
    warn: Callable[[str], None] = _warn,
    quiet: bool = True,
) -> Weights:
    """Локальный путь к весам `entry` по закреплённой ревизии, со скачиванием."""
    if not entry.base_model:
        return _fetch_repo(entry, download=download, warn=warn, quiet=quiet)
    base_entry = entry_for_model(entry.base_model)
    if base_entry is None:
        raise ValueError(f"Основы {entry.base_model} для {entry.label} нет в каталоге")
    base = _fetch_repo(base_entry, download=download, warn=warn, quiet=quiet)
    # Основа найдена, но впереди ещё части: сетевая работа не закончена.
    threading.current_thread().weights_resolved = False  # type: ignore[attr-defined]
    parts = _fetch_repo(entry, download=download, warn=warn, quiet=quiet)
    return _assemble(entry, base, parts)


def _fetch_repo(
    entry: ModelEntry,
    *,
    download: Callable[..., str] | None,
    warn: Callable[[str], None],
    quiet: bool,
) -> Weights:
    """Снапшот одного репозитория по закреплённой ревизии.

    Офлайн (`HF_HUB_OFFLINE`, его ставит `load_with_hub_fallback`) — только из
    кэша. Пропавший с Hub коммит (force-push у автора) не роняет установку:
    сначала ищем его в кэше, потом берём `main` и громко говорим, что веса уже
    не те, на которых мерили.
    """
    if not entry.repo:
        raise ValueError(f"У модели {entry.label} нет репозитория на Hub")
    if download is None:
        from huggingface_hub import hf_hub_download, snapshot_download

        # Полоса «Fetching 5 files» на каждом прогоне — шум в stderr, где идёт
        # ход работы. При первой установке (prefetch) полоса нужна: там гигабайты.
        extra = {"tqdm_class": _silent_tqdm()} if quiet else {}

        def download(repo: str, *, allow_patterns: list[str] | None, **kwargs: Any) -> str:
            if entry.files and kwargs.get("revision") == entry.revision:
                paths = [hf_hub_download(repo, name, **kwargs, **extra) for name in entry.files]
                # Имя бывает с папкой («lang/tokens.txt»): корень снапшота выше.
                return str(Path(paths[0]).parents[entry.files[0].count("/")])
            return snapshot_download(repo, allow_patterns=allow_patterns, **kwargs, **extra)
    # На запрос файла из пропавшей ревизии Hub отвечает «нет файла», а не «нет
    # ревизии». Обрыв сети и лимит — другие ошибки, на `main` они не ведут.
    from huggingface_hub.errors import RemoteEntryNotFoundError, RevisionNotFoundError

    patterns = allow_patterns(entry)
    wanted = None if unpinned() else entry.revision
    try:
        path = Path(download(entry.repo, revision=wanted, allow_patterns=patterns))
    except (RevisionNotFoundError, RemoteEntryNotFoundError):
        try:
            path = Path(
                download(entry.repo, revision=wanted, allow_patterns=patterns, local_files_only=True)
            )
        except Exception:  # noqa: BLE001 — любой промах кэша ведёт к main
            warn(
                f"{entry.label}: закреплённой ревизии {str(wanted)[:12]} на Hugging Face "
                "больше нет, беру текущую. Замеры качества к ней не относятся."
            )
            path = Path(download(entry.repo, allow_patterns=patterns))
    revision = path.name if path.parent.name == "snapshots" else None
    # Сетевая часть загрузки позади: `load_with_hub_fallback` дождётся сборки
    # модели в этом потоке, а не начнёт вторую офлайн.
    threading.current_thread().weights_resolved = True  # type: ignore[attr-defined]
    return Weights(path, revision, bool(entry.revision) and revision == entry.revision)


def resolved_in(thread: threading.Thread) -> bool:
    """Нашёл ли поток закреплённые веса (`fetch` вернулся без ошибки)."""
    return bool(getattr(thread, "weights_resolved", False))


def weights_for(model: str, quantization: str | None = None) -> Weights | None:
    """Веса модели из каталога или None — тогда библиотека грузит её сама по имени."""
    entry = entry_for_model(model, quantization)
    if entry is None or not entry.repo or not entry.in_hf_cache:
        return None
    return fetch(entry)
