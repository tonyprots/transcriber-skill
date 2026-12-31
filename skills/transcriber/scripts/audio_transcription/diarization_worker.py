from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Callable

from .backends import BackendMissing, _PinnedLoad, load_with_hub_fallback
from .catalog import bundled_binary_problem
from .diarization import partition_turns
from . import fluid_models
from .fluid_models import (
    ModelsUnavailable,
    ensure as ensure_fluid_models,
    ensure_binary as ensure_fluid_binary,
    no_network_command,
    offline_environment,
)
from .isolated import _tail, hold_while_paused
from .models import Diarization, SpeakerTurn
from .weights import DownloadHeartbeat, download_listener
from .exiting import run_entry_point


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _fluid_binary(config: dict[str, Any], progress: Callable[[float], None] | None = None) -> Path:
    """Бинарник выбрал родитель (`catalog.choose_fluidaudio_binary`): не
    поставочный приходит путём и берётся как есть, поставочный — None, его
    здесь докачиваем и сверяем с опубликованной суммой."""
    if config.get("binary"):
        path = Path(str(config["binary"]))
        if not (path.is_file() and os.access(path, os.X_OK)):
            raise FileNotFoundError(f"fluidaudiocli не найден или не исполняемый: {path}")
        return path
    try:
        path = ensure_fluid_binary(offline=bool(config.get("offline", False)), progress=progress)
    except ModelsUnavailable as error:
        raise BackendMissing(str(error)) from error
    problem = bundled_binary_problem(path)
    if problem:
        raise RuntimeError(problem)
    return path


def _run_sortformer(
    audio_path: Path,
    config: dict[str, Any],
    progress_path: Path,
) -> Diarization:
    try:
        from mlx_audio.vad import load
    except ImportError as error:
        raise BackendMissing(
            "Диаризация Sortformer требует mlx-audio на Apple Silicon"
        ) from error

    started = time.monotonic()
    _write_json(progress_path, {"stage": "loading", "completed": 0})
    pinned = _PinnedLoad(str(config["model_name"]))
    model = load_with_hub_fallback(
        # Path, а не str: MLX узнаёт семейство по имени репозитория в пути.
        lambda: load(pinned.path() or str(config["model_name"])),
        offline=bool(config.get("offline", False)),
        label="Sortformer",
    )
    _write_json(progress_path, {"stage": "loaded", "completed": 0})
    with wave.open(str(audio_path), "rb") as source:
        duration = source.getnframes() / source.getframerate()
    chunk_seconds = float(config.get("chunk_seconds", 30.0))
    total = max(1, int((duration + chunk_seconds - 1e-9) // chunk_seconds))
    raw_turns: list[SpeakerTurn] = []
    for index, output in enumerate(
        model.generate_stream(
            str(audio_path),
            chunk_duration=chunk_seconds,
            threshold=float(config.get("threshold", 0.4)),
            min_duration=float(config.get("min_duration", 0.25)),
            merge_gap=float(config.get("merge_gap", 0.2)),
        ),
        start=1,
    ):
        raw_turns.extend(
            SpeakerTurn(float(item.start), float(item.end), (str(item.speaker),))
            for item in output.segments
        )
        _write_json(
            progress_path,
            {"stage": "inference", "completed": index, "total": total},
        )
        hold_while_paused(progress_path)
    turns = partition_turns(raw_turns)
    return Diarization(
        model=str(config["model_name"]),
        elapsed_seconds=time.monotonic() - started,
        turns=turns,
        metadata={
            "backend": "sortformer",
            "process_isolated": True,
            "threshold": float(config.get("threshold", 0.4)),
            "chunk_seconds": chunk_seconds,
            "max_speakers": 4,
            "weights": pinned.metadata(),
            "raw_turns": [turn.to_dict() for turn in raw_turns],
        },
    )


# Сердцебиение ниже раз в секунду обновляет progress.json, и сторож зависаний
# родителя (`--backend-stall-timeout`) на FluidAudio не срабатывает. Свой срок
# с запасом: на 42-минутной встрече бинарник укладывается в минуты.
FLUIDAUDIO_DEADLINE_SECONDS = 300.0
FLUIDAUDIO_DEADLINE_PER_AUDIO_SECOND = 1.0


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _run_binary(
    command: list[str],
    environment: dict[str, str],
    progress_path: Path,
    log_dir: Path,
    deadline_seconds: float,
) -> tuple[int, str]:
    """Код выхода и хвост вывода. Вывод — в файлы, а не в пайп, который никто не
    читает: на длинной записи бинарник встал бы на полном пайпе."""
    stdout_path = log_dir / "fluidaudio.stdout.log"
    stderr_path = log_dir / "fluidaudio.stderr.log"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=environment)
        started = time.monotonic()
        heartbeat = 0
        try:
            while process.poll() is None:
                if time.monotonic() - started > deadline_seconds:
                    _stop(process)
                    raise RuntimeError(
                        f"FluidAudio не уложился в срок ({deadline_seconds:.0f} с) и остановлен: "
                        f"{_tail(stderr_path, 1000) or 'бинарник молчал'}"
                    )
                heartbeat += 1
                _write_json(
                    progress_path,
                    {"stage": "inference", "completed": heartbeat, "total": None},
                )
                time.sleep(1.0)
        except BaseException:
            _stop(process)
            raise
    return process.returncode, _tail(stderr_path) or _tail(stdout_path)


def voice_windows(exported: Path) -> list[dict[str, Any]]:
    """Похожесть каждого окна на каждый голос записи — вместо самих векторов.

    FluidAudio и так считает вектор голоса для каждого десятисекундного окна.
    Вектор — биометрия: файл стирается сразу после чтения, а наружу уходят
    только косинусы с голосами этой же записи. Узнать по ним человека нельзя, а
    увидеть, что реплика звучит ближе к чужой метке, — можно
    (`diarization.voice_doubts`). Сбой выгрузки разметку не роняет.
    """
    import numpy as np

    try:
        raw = json.loads(exported.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    finally:
        exported.unlink(missing_ok=True)
    items = [
        item
        for item in (raw if isinstance(raw, list) else [])
        if isinstance(item, dict) and item.get("embedding256") and item.get("cluster") is not None
    ]
    clusters = sorted({int(item["cluster"]) for item in items})
    if len(clusters) < 2:
        return []
    vectors = np.asarray([item["embedding256"] for item in items], dtype=np.float64)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    owner = np.asarray([int(item["cluster"]) for item in items])
    centres = np.stack([vectors[owner == cluster].mean(axis=0) for cluster in clusters])
    centres /= np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-9)
    return [
        {
            "start": float(item.get("startTime", 0.0)),
            "end": float(item.get("endTime", 0.0)),
            # Кластер k у FluidAudio — голос «S{k+1}» в отрезках.
            "scores": {f"S{cluster + 1}": round(float(score), 4) for cluster, score in zip(clusters, row)},
        }
        for item, row in zip(items, vectors @ centres.T)
    ]


def _run_fluidaudio(
    audio_path: Path,
    config: dict[str, Any],
    progress_path: Path,
    result_path: Path,
) -> Diarization:
    # Признак жизни — до поиска бинарника: первая докачка fluidaudiocli
    # (около 20 МБ) иначе шла молча, и сторож родителя убивал воркер.
    _write_json(progress_path, {"stage": "loading", "completed": 0})
    binary = _fluid_binary(
        config,
        DownloadHeartbeat(
            lambda stage: _write_json(progress_path, {"stage": stage, "completed": 0, "total": None}),
            "загрузка fluidaudiocli",
        ),
    )
    output_path = result_path.with_name("fluidaudio-output.json")
    threshold = float(config.get("threshold", 0.7))
    started = time.monotonic()
    # Модели ставим сами и с закреплённой ревизии в каталог, который читает
    # бинарник: иначе он скачал бы последний коммит репозитория, а мерили мы
    # конкретный.
    try:
        ensure_fluid_models(offline=bool(config.get("offline", False)), quiet=True)
    except ModelsUnavailable as error:
        raise BackendMissing(str(error)) from error
    command = [
        str(binary),
        "process",
        str(audio_path),
        "--mode",
        "offline",
        "--threshold",
        str(threshold),
        "--output",
        str(output_path),
    ]
    # Известное число голосов — подсказка модели, а не только выбор backend:
    # на записях вдвоём число угадано в 95% против 82% без неё
    # (experiments/diarization-natural, 2026-10-07).
    if config.get("num_speakers"):
        command += ["--num-speakers", str(int(config["num_speakers"]))]
    exported = result_path.with_name("fluidaudio-voices.json")
    command += ["--export-embeddings", str(exported)]
    # Сеть бинарнику не нужна: модели уже на месте. Закрываем её дважды —
    # адрес реестра и песочница, — иначе при любом расхождении набора он
    # молча скачал бы `main`, и `--offline` сеть не запрещал бы.
    environment = offline_environment()
    sandboxed = no_network_command(command)
    network_sandbox = sandboxed != command
    with wave.open(str(audio_path), "rb") as source:
        duration = source.getnframes() / source.getframerate()
    deadline = FLUIDAUDIO_DEADLINE_SECONDS + FLUIDAUDIO_DEADLINE_PER_AUDIO_SECOND * duration
    log_dir = result_path.parent
    returncode, detail = _run_binary(sandboxed, environment, progress_path, log_dir, deadline)
    if returncode != 0 and network_sandbox:
        # Песочница могла помешать сама (политика машины, новая macOS):
        # один повтор без неё, реестр по-прежнему закрыт.
        network_sandbox = False
        returncode, detail = _run_binary(command, environment, progress_path, log_dir, deadline)
    if returncode != 0:
        raise RuntimeError(f"FluidAudio завершился с ошибкой: {detail or f'код {returncode}'}")
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    raw_turns = [
        SpeakerTurn(
            float(item["startTimeSeconds"]),
            float(item["endTimeSeconds"]),
            (str(item["speakerId"]),),
        )
        for item in payload.get("segments", [])
        if float(item["endTimeSeconds"]) > float(item["startTimeSeconds"])
    ]
    turns = partition_turns(raw_turns)
    quality_scores = [
        float(item["qualityScore"])
        for item in payload.get("segments", [])
        if item.get("qualityScore") is not None
    ]
    return Diarization(
        model="FluidAudio Community-1 offline",
        elapsed_seconds=time.monotonic() - started,
        turns=turns,
        metadata={
            "backend": "fluidaudio",
            "process_isolated": True,
            "threshold": threshold,
            "num_speakers": config.get("num_speakers"),
            "max_speakers": None,
            "reported_speaker_count": int(payload.get("speakerCount", len({speaker for turn in raw_turns for speaker in turn.speakers}))),
            "processing_seconds": payload.get("processingTimeSeconds"),
            "average_quality_score": (
                sum(quality_scores) / len(quality_scores) if quality_scores else None
            ),
            "weights": fluid_models.weights_metadata(),
            "binary": {
                "source": config.get("binary_source", "bundled"),
                "sha256": config.get("binary_fingerprint"),
            },
            "network_sandbox": network_sandbox,
            "raw_turns": [turn.to_dict() for turn in raw_turns],
            "voice_windows": voice_windows(exported),
        },
    )


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 3:
        print("Ожидались request.json, result.json и progress.json", file=sys.stderr)
        return 2
    request_path, result_path, progress_path = map(Path, arguments)
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        config = dict(payload["config"])
        audio_path = Path(payload["audio_path"])
        backend = str(payload.get("backend", "sortformer"))
        if bool(config.get("offline", False)):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        # Веса Sortformer и модели FluidAudio качаются молча: пусть сторож
        # родителя видит, что байты идут.
        heartbeat = DownloadHeartbeat(
            lambda stage: _write_json(progress_path, {"stage": stage, "completed": 0, "total": None}),
            "загрузка моделей",
        )
        with download_listener(heartbeat):
            if backend == "sortformer":
                diarization = _run_sortformer(audio_path, config, progress_path)
            elif backend == "fluidaudio":
                diarization = _run_fluidaudio(
                    audio_path,
                    config,
                    progress_path,
                    result_path,
                )
            else:
                raise ValueError(f"Неизвестный backend диаризации: {backend}")
        _write_json(result_path, diarization.to_dict())
    except BackendMissing as error:
        print(str(error), file=sys.stderr)
        return 3
    except Exception as error:
        print(f"Диаризация завершилась с ошибкой: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    run_entry_point(main, watch_parent_process=True)
