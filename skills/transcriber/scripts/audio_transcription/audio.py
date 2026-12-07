from __future__ import annotations

import json
import os
import hashlib
import re
import shutil
import subprocess
import wave
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from .models import AudioChunk, MediaInfo, Section


SAMPLE_RATE = 16_000


class MediaToolError(RuntimeError):
    """Ошибка подготовки медиафайла."""


def require_media_tools() -> tuple[str, str]:
    ffmpeg = find_command("ffmpeg")
    ffprobe = find_command("ffprobe")
    if not ffmpeg or not ffprobe:
        raise MediaToolError(
            "Нужны ffmpeg и ffprobe. Установите ffmpeg и повторите запуск."
        )
    return ffmpeg, ffprobe


def find_command(name: str) -> str | None:
    discovered = shutil.which(name)
    if discovered:
        return discovered
    for directory in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
        candidate = directory / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def probe_media(source: Path) -> MediaInfo:
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Медиафайл не найден: {source}")
    _, ffprobe = require_media_tools()
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels:format=duration:format_tags=creation_time",
        "-of",
        "json",
        str(source),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise MediaToolError(completed.stderr.strip() or f"ffprobe не прочитал {source}")
    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise MediaToolError(f"В файле нет аудиодорожки: {source}")
    stream = streams[0]
    duration_raw = payload.get("format", {}).get("duration")
    digest = hashlib.sha256()
    with source.open("rb") as stream_handle:
        for block in iter(lambda: stream_handle.read(1024 * 1024), b""):
            digest.update(block)
    recorded_at, recorded_at_source = _recorded_at(payload, source)
    return MediaInfo(
        source=source,
        duration_seconds=float(duration_raw) if duration_raw is not None else None,
        codec=stream.get("codec_name"),
        sample_rate=int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        channels=int(stream["channels"]) if stream.get("channels") else None,
        size_bytes=source.stat().st_size,
        sha256=digest.hexdigest(),
        recorded_at=recorded_at,
        recorded_at_source=recorded_at_source,
    )


_CONTAINER_DATE = re.compile(r"^(\d{4})-\d{2}-\d{2}")


def _recorded_at(payload: dict, source: Path) -> tuple[str, str]:
    """Когда записан файл: метка контейнера, иначе время изменения файла.

    Метку берём только с датой: нулевая эпоха (1970, 1904 у QuickTime) — это
    «не задано», а BWF-WAV кладёт в `creation_time` одно время суток. Время
    изменения — предположение: копия файла его сбрасывает.
    """
    created = str(((payload.get("format") or {}).get("tags") or {}).get("creation_time") or "")
    match = _CONTAINER_DATE.match(created)
    if match and int(match.group(1)) >= 1980:
        return created, "container"
    modified = datetime.fromtimestamp(source.stat().st_mtime).astimezone()
    return modified.isoformat(timespec="seconds"), "file_mtime"


def prepare_audio(
    source: Path, work_dir: Path, section: Section | None = None
) -> tuple[Path, MediaInfo]:
    """Создаёт нормализованный WAV PCM16/16 kHz/mono, не меняя исходник.

    С `section` в WAV попадает только кусок, а исходник по-прежнему
    опознаётся по SHA-256 целиком. Резать здесь, а не при скачивании: один
    файл обслуживает сколько угодно фрагментов, а `yt-dlp --download-sections`
    качал бы каждый заново и 2026-09-22 падал на ffmpeg с кодом 8.
    """
    info = probe_media(source)
    trim: list[str] = []
    if section is not None:
        total = info.duration_seconds
        if total is not None and section.start >= total:
            raise ValueError(
                f"Фрагмент {section.label} начинается после конца записи "
                f"({total:.0f} с)"
            )
        if total is not None and section.end > total:
            section = Section(section.start, total)
        trim = ["-ss", f"{section.start:.3f}", "-to", f"{section.end:.3f}"]
        info = replace(info, duration_seconds=section.end - section.start, section=section)
    work_dir.mkdir(parents=True, exist_ok=True)
    prepared = work_dir / "prepared.wav"
    ffmpeg, _ = require_media_tools()
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *trim,
        "-i",
        str(info.source),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(prepared),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not prepared.is_file():
        raise MediaToolError(completed.stderr.strip() or "ffmpeg не подготовил WAV")
    return prepared, info


def pack_speech_spans(
    spans: list[tuple[int, int]],
    waveform_samples: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_seconds: float = 20.0,
    pad_seconds: float = 0.2,
) -> list[tuple[int, int]]:
    """Пакует соседние VAD-интервалы в общие для всех ASR контекстные окна.

    Запас по краям не заходит к соседу: конец окна — не дальше середины паузы
    до следующего, начало — не раньше конца предыдущего. Запас, добавленный к
    каждому окну отдельно, перекрывал соседей на всех стыках короче 0,4 с, и
    там, где Silero резал речь по лимиту 20 с с паузой короче 0,3 с, слово
    через стык попадало в оба окна и повторялось в тексте. Замер 2026-10-17
    (`drafts/2026-10-17-quality/seams/`): YouTube ru 1468 → 1444 ошибок на
    12112 слов (22 фрагмента), повторов через стык 27 → 8 (21 фрагмент, без
    выброса ru-8mYvGXHdn3Q); английский 158 → 156 на 3944; корпус README без
    изменений.

    Спаны идут по порядку и не перекрываются: так их отдаёт Silero при
    `speech_pad_ms=0` (`split_speech_windows`). С запасом у самого VAD спаны
    перекроются, и конец группы обрежется серединой «паузы».
    """
    if not spans:
        return []
    limit = round(max_seconds * sample_rate)
    pad = round(pad_seconds * sample_rate)
    groups: list[tuple[int, int]] = []
    group_start, group_end = spans[0]
    for start, end in spans[1:]:
        if end - group_start <= limit:
            group_end = end
            continue
        groups.append((group_start, group_end))
        group_start, group_end = start, end
    groups.append((group_start, group_end))
    packed: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(groups):
        last = index == len(groups) - 1
        right = waveform_samples if last else (end + groups[index + 1][0]) // 2
        left = packed[-1][1] if packed else 0
        packed.append((max(left, start - pad), min(right, end + pad)))
    return packed


# Тихое начало фразы с дальнего микрофона Silero при пороге 0,5 ловит поздно
# или не ловит вовсе. Снизить порог для всей записи нельзя: окна громкой речи
# тоже сдвигаются, склейка в 20-секундные окна перестраивается каскадом, и на
# диктовках WER вырос с 5,7 % до 6,7 %. Поэтому окна строятся по основному
# проходу, как раньше, а чувствительный только удлиняет их назад и добавляет
# пропущенную речь (`experiments/vad-onset/`, 2026-10-05).
SENSITIVE_THRESHOLD = 0.2
# Выход из речи как у основного прохода: с выходом 0,05 чувствительные
# интервалы перекрывали паузы между фразами и тянули окна к соседям.
SENSITIVE_EXIT_THRESHOLD = 0.35
MIN_ONSET_GAIN_SECONDS = 0.5
MAX_ONSET_SHIFT_SECONDS = 4.0
# Речь вне окон приклеивается к соседнему окну, а не становится отдельным.
# Отдельное окно в полсекунды — обычно выдох или щелчок после фразы, и
# GigaAM v4 на нём придумывает слово («Okay», «Да», «Слышал»): 14 фраз из
# 1575 на CV и FLEURS (`experiments/public-benchmark`, 2026-12-06). Обрывки
# стоят в 0,5–1,4 с от фразы, поэтому с упаковкой правило то же, что у неё:
# любой зазор, лишь бы окно уложилось в лимит. Без упаковки (диаризация) —
# только вплотную, до 0,5 с.
ORPHAN_MERGE_GAP_SECONDS = 0.5


def add_quiet_onsets(
    windows: list[tuple[int, int]],
    sensitive: list[tuple[int, int]],
    waveform_samples: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    pad_seconds: float = 0.2,
    min_gain_seconds: float = MIN_ONSET_GAIN_SECONDS,
    max_shift_seconds: float = MAX_ONSET_SHIFT_SECONDS,
    merge_gap_seconds: float = ORPHAN_MERGE_GAP_SECONDS,
    max_seconds: float = 20.0,
) -> list[tuple[int, int]]:
    """Достраивает готовые окна интервалами чувствительного прохода VAD.

    Начало окна сдвигается назад, если чувствительный проход слышит речь
    раньше хотя бы на `min_gain_seconds`: меньший сдвиг — вдох перед фразой,
    и на громкой речи он только менял бы текст на стыках. Сдвиг не заходит в
    предыдущее окно и не превышает `max_shift_seconds`. Речь, которой нет ни в
    одном окне, приклеивается к соседнему окну, если зазор не больше
    `merge_gap_seconds` и окно не выходит за `max_seconds`; иначе добавляется
    отдельным окном с обычным запасом.
    """
    pad = round(pad_seconds * sample_rate)
    shift = round(max_shift_seconds * sample_rate)
    gain = round(min_gain_seconds * sample_rate)
    result: list[tuple[int, int]] = []
    previous_end = 0
    for start, end in windows:
        # Только интервал, начавшийся после предыдущего окна: тот, что тянется
        # из него, — мост через паузу внутри сплошной речи, а не тихое начало.
        onset = min(
            (s - pad for s, e in sensitive if s - pad < start < e and s >= previous_end),
            default=start,
        )
        if start - onset >= gain:
            start = max(onset, start - shift, previous_end)
        result.append((start, end))
        previous_end = end
    merge_gap = round(merge_gap_seconds * sample_rate)
    limit = round(max_seconds * sample_rate)
    for start, end in sorted(sensitive):
        if any(s < end and start < e for s, e in result):
            continue
        orphan = (max(0, start - pad), min(waveform_samples, end + pad))
        result.sort()
        before = max((i for i, (_, e) in enumerate(result) if e <= start), default=None)
        after = min((i for i, (s, _) in enumerate(result) if s >= end), default=None)
        # К ближайшему соседу, в которого обрывок помещается; продлённое окно
        # не заходит в соседнее с другой стороны.
        options = []
        if before is not None:
            gap = orphan[0] - result[before][1]
            if gap <= merge_gap and orphan[1] - result[before][0] <= limit:
                options.append((gap, before))
        if after is not None:
            gap = result[after][0] - orphan[1]
            if gap <= merge_gap and result[after][1] - orphan[0] <= limit:
                options.append((gap, after))
        if not options:
            result.append(orphan)
            continue
        _, index = min(options)
        if index == before:
            ceiling = result[after][0] if after is not None else waveform_samples
            result[before] = (result[before][0], min(orphan[1], ceiling))
        else:
            floor = result[before][1] if before is not None else 0
            result[after] = (max(orphan[0], floor), result[after][1])
    return sorted(result)


# Тихому окну модели нужен запас перед речью, даже когда VAD начало нашёл:
# первое слово с дальнего микрофона часто ниже любого порога. На Golos
# farfield запас 1 с вернул первое слово в 5 фразах из 500 сверх второго
# прохода. Громкие окна (диктовки, YouTube: −20…−30 dBFS) не трогаются.
QUIET_WINDOW_DBFS = -45.0
QUIET_WINDOW_LEAD_SECONDS = 1.0


def lead_quiet_windows(
    windows: list[tuple[int, int]],
    waveform,
    *,
    sample_rate: int = SAMPLE_RATE,
    quiet_dbfs: float = QUIET_WINDOW_DBFS,
    lead_seconds: float = QUIET_WINDOW_LEAD_SECONDS,
) -> list[tuple[int, int]]:
    """Отодвигает начало тихих окон на `lead_seconds`, не заходя в соседнее."""
    import numpy as np

    lead = round(lead_seconds * sample_rate)
    result: list[tuple[int, int]] = []
    previous_end = 0
    for start, end in windows:
        part = waveform[start:end]
        rms = float(np.sqrt(np.mean(np.square(part, dtype=np.float64)))) if len(part) else 0.0
        if 20 * np.log10(max(rms, 1e-12)) < quiet_dbfs:
            start = max(previous_end, start - lead)
        result.append((start, end))
        previous_end = end
    return result


@lru_cache(maxsize=2)
def _pcm16(path: Path) -> object:
    """Весь подготовленный WAV в памяти, один раз на процесс.

    Окна раньше нарезались на диск отдельными WAV, по одному на окно, склейку
    и ретрай. Антивирус проверяет каждое создание и удаление файла, и VAD
    часовой записи растягивался с 5 секунд до пяти минут
    (`.memory/defender-slow-temp-cleanup.md`). Теперь окно — это отрезок
    `prepared.wav`, а звук режется срезом массива. Час записи — 115 МБ int16.
    """
    import numpy as np

    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (
            1,
            2,
            SAMPLE_RATE,
        ):
            raise MediaToolError(f"Ожидался PCM16 mono {SAMPLE_RATE} Hz: {path}")
        frames = source.readframes(source.getnframes())
    return np.frombuffer(frames, dtype="<i2")


def _frame_bounds(chunk: AudioChunk, total: int) -> tuple[int, int]:
    first = max(0, min(total, round(chunk.start * SAMPLE_RATE)))
    return first, max(first, min(total, round(chunk.end * SAMPLE_RATE)))


def chunk_waveform(chunk: AudioChunk) -> object:
    """Звук окна как float32 16 kHz — то, что принимают все три рантайма ASR."""
    import numpy as np

    samples = _pcm16(chunk.path.resolve())
    first, last = _frame_bounds(chunk, len(samples))
    return samples[first:last].astype(np.float32) / 32768.0


def split_audio_chunk(chunk: AudioChunk) -> tuple[AudioChunk, AudioChunk]:
    """Делит окно пополам по сэмплу, сохраняя абсолютные таймкоды родителя."""
    first = round(chunk.start * SAMPLE_RATE)
    last = round(chunk.end * SAMPLE_RATE)
    if last - first < 2:
        raise MediaToolError(f"Окно слишком короткое для retry-split: {chunk.start:.3f} с")
    boundary = (first + last) // 2 / SAMPLE_RATE
    return (
        AudioChunk(chunk.sequence, chunk.path, chunk.start, boundary, chunk.speakers),
        AudioChunk(chunk.sequence, chunk.path, boundary, chunk.end, chunk.speakers),
    )


VAD_TARGET_RMS = 0.1  # −20 dBFS: обычный уровень речи в записи
VAD_MAX_GAIN = 1000.0  # +60 dB: дальний микрофон даёт −60…−76 dBFS
VAD_ENVELOPE_SECONDS = 2.0


def gain_for_vad(waveform):
    """Поднимает тихие участки до уровня речи — только для Silero VAD.

    Silero принимает речь на −60…−76 dBFS за тишину, и фраза не доходит до
    моделей, хотя GigaAM её узнаёт: на Golos farfield 2026-10-04 пустыми
    вышли 82 фразы из 500. Усиление скользящее, по огибающей ±2 с: общий
    множитель на файл не поднимает тихого собеседника рядом с громким
    (480 фраз из 500 против 492). Огибающая — максимум, а не среднее, чтобы
    фраза поднималась целиком, а не по слогам. Цифровой ноль остаётся нулём,
    громкое не ослабляется. Модели получают звук без изменений.
    """
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    hop = SAMPLE_RATE * 30 // 1000
    frames = len(waveform) // hop
    if frames == 0:
        return waveform
    rms = np.sqrt((waveform[: frames * hop].reshape(frames, hop) ** 2).mean(axis=1))
    reach = max(1, round(VAD_ENVELOPE_SECONDS * SAMPLE_RATE / hop))
    envelope = sliding_window_view(np.pad(rms, reach, mode="edge"), 2 * reach + 1).max(axis=1)
    gain = np.clip(VAD_TARGET_RMS / np.maximum(envelope, 1e-6), 1.0, VAD_MAX_GAIN)
    gain = np.repeat(gain, hop)
    gain = np.pad(gain, (0, len(waveform) - len(gain)), mode="edge")
    return np.clip(waveform * gain, -1.0, 1.0).astype(waveform.dtype)


def split_speech_windows(
    prepared: Path,
    *,
    max_seconds: float = 20.0,
    pad_seconds: float = 0.2,
    pack: bool = True,
    offline: bool = False,
) -> list[AudioChunk]:
    """Один раз применяет Silero VAD и создаёт одинаковые окна для всех моделей.

    VAD — первый поход в сеть за весь прогон, и раньше единственный, который
    шёл мимо `load_with_hub_fallback`: 2026-09-17 прогон встал здесь на
    неотвечающем Hub при полном кэше, а `--offline` до этого места не доходил
    вовсе. Теперь загрузка живёт по общим правилам.
    """
    from .backends import load_with_hub_fallback  # backends зависит от audio через retry

    try:
        import onnx_asr
        from onnx_asr.utils import read_wav_files
    except ImportError as error:
        raise MediaToolError("Не установлен onnx-asr с Silero VAD") from error

    waveforms, lengths, sample_rate = read_wav_files(str(prepared), SAMPLE_RATE, "mean")
    if sample_rate != SAMPLE_RATE:
        raise MediaToolError(f"Ожидалось {SAMPLE_RATE} Hz, получено {sample_rate} Hz")
    from .catalog import SILERO_VAD
    from .weights import fetch

    vad = load_with_hub_fallback(
        lambda: onnx_asr.load_vad(
            "silero", fetch(SILERO_VAD).path, providers=["CPUExecutionProvider"]
        ),
        offline=offline,
        label="Silero VAD",
    )
    gained = gain_for_vad(waveforms[0])[None, :]

    def speech(threshold: float, exit_threshold: float | None = None) -> list[tuple[int, int]]:
        return list(
            next(
                vad.segment_batch(
                    gained,
                    lengths,
                    SAMPLE_RATE,
                    threshold=threshold,
                    neg_threshold=exit_threshold,
                    min_speech_duration_ms=250,
                    max_speech_duration_s=max_seconds,
                    min_silence_duration_ms=300,
                    speech_pad_ms=0,
                )
            )
        )

    raw_spans = speech(0.5)
    spans = (
        pack_speech_spans(
            raw_spans,
            int(lengths[0]),
            max_seconds=max_seconds,
            pad_seconds=pad_seconds,
        )
        if pack
        else raw_spans
    )
    spans = add_quiet_onsets(
        spans,
        speech(SENSITIVE_THRESHOLD, SENSITIVE_EXIT_THRESHOLD),
        int(lengths[0]),
        pad_seconds=pad_seconds if pack else 0.0,
        merge_gap_seconds=max_seconds if pack else ORPHAN_MERGE_GAP_SECONDS,
        max_seconds=max_seconds,
    )
    spans = lead_quiet_windows(spans, waveforms[0])
    return [
        AudioChunk(
            sequence=sequence,
            path=prepared,
            start=start / SAMPLE_RATE,
            end=end / SAMPLE_RATE,
        )
        for sequence, (start, end) in enumerate(spans)
    ]
