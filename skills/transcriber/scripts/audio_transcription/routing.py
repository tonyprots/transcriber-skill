from __future__ import annotations

from dataclasses import dataclass

from .catalog import BackendSpec, PARAKEET_LANGUAGES, parakeet_entry, parakeet_ready
from .catalog import GIGAAM_DEV as _GIGAAM_DEV
from .catalog import GIGAAM_RUSSIAN as _GIGAAM_RUSSIAN
from .catalog import VOSK_RUSSIAN as _VOSK_RUSSIAN
from .catalog import WHISPER_TURBO as _WHISPER_TURBO

__all__ = [
    "AUTO_LANGUAGE",
    "BackendSpec",
    "LanguageRoute",
    "diarization_backend",
    "language_route",
    "normalize_language",
]

# Значение `--language` по умолчанию: язык берётся из описания ссылки или
# определяется по речи (`cli.resolve_language`). Маршрута с таким именем нет.
AUTO_LANGUAGE = "auto"


@dataclass(frozen=True)
class LanguageRoute:
    identifier: str
    language: str
    primary: BackendSpec
    verifier: BackendSpec | None
    locally_calibrated: bool
    warning: str | None = None
    # Проверяющая для режима `fast`: дешёвая модель, которой хватает, чтобы
    # собрать очередь, но не хватает, чтобы править текст. Есть не у всех
    # маршрутов — только там, где её измерили.
    light_verifier: BackendSpec | None = None

    def verifier_for(self, mode: str) -> BackendSpec | None:
        return self.verifier if mode == "max" else self.light_verifier

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.identifier,
            "language": self.language,
            "primary": self.primary.to_dict(),
            "verifier": self.verifier.to_dict() if self.verifier else None,
            "light_verifier": self.light_verifier.to_dict() if self.light_verifier else None,
            "locally_calibrated": self.locally_calibrated,
            "warning": self.warning,
        }


# Идентификаторы моделей живут в catalog.py вместе с датой калибровки —
# здесь только сборка маршрутов из них.
WHISPER_TURBO = _WHISPER_TURBO.spec
GIGAAM_RUSSIAN = _GIGAAM_RUSSIAN.spec
GIGAAM_DEV = _GIGAAM_DEV.spec
VOSK_RUSSIAN = _VOSK_RUSSIAN.spec


def normalize_language(language: str) -> str:
    normalized = language.strip().lower().replace("_", "-")
    if not normalized:
        raise ValueError("--language не может быть пустым")
    return normalized.split("-", 1)[0]


def language_route(
    language: str,
    *,
    offline: bool = False,
    whisper_model: str | None = None,
    it_terms: bool = False,
) -> LanguageRoute:
    """Какие модели слушают запись на этом языке.

    `offline` и `whisper_model` влияют только на языки Parakeet: названную
    человеком модель Whisper маршрут не подменяет, а офлайн без скачанного
    Parakeet запись разбирает Whisper, как до 0.27. `it_terms` меняет только
    русскую основную модель на GigaAM-Dev, проверяющие остаются прежними.
    """
    normalized = normalize_language(language)
    if normalized == AUTO_LANGUAGE:
        raise ValueError("Язык auto нужно сначала определить: маршрут строится по коду языка")
    if normalized == "ru":
        return LanguageRoute(
            "ru-gigaam-dev-whisper-turbo" if it_terms else "ru-gigaam-v4e2e-whisper-turbo",
            "ru",
            GIGAAM_DEV if it_terms else GIGAAM_RUSSIAN,
            WHISPER_TURBO,
            True,
            light_verifier=VOSK_RUSSIAN,
        )
    if normalized == "en":
        return LanguageRoute(
            "en-whisper-turbo-parakeet-tdt-v3",
            "en",
            WHISPER_TURBO,
            parakeet_entry().spec,
            True,
        )
    if normalized in PARAKEET_LANGUAGES and not whisper_model:
        parakeet = parakeet_entry()
        if not offline or parakeet_ready(parakeet):
            return LanguageRoute(
                f"{normalized}-parakeet-tdt-v3-unverified",
                normalized,
                parakeet.spec,
                None,
                False,
                f"Для языка '{normalized}' нет независимой акустической проверки: "
                "текст только от Parakeet, очередь спорных мест не собирается",
            )
    warning = (
        f"Маршрут для языка '{normalized}' локально не откалиброван; "
        "используется только Whisper Turbo без независимой акустической проверки"
    )
    return LanguageRoute(
        f"{normalized}-whisper-turbo-unverified",
        normalized,
        WHISPER_TURBO,
        None,
        False,
        warning,
    )


def diarization_backend(requested: str, expected_speakers: int | None) -> str:
    if requested not in {"auto", "sortformer", "fluidaudio"}:
        raise ValueError(f"Неизвестный backend диаризации: {requested}")
    if expected_speakers is not None and expected_speakers < 1:
        raise ValueError("--expected-speakers должен быть положительным")
    if requested == "auto":
        # На живых записях Sortformer путает голоса: DER 21% против 5% у
        # FluidAudio на записях вдвоём, 44% против 9% на русских интервью
        # (experiments/diarization-natural, 2026-10-07). Остаётся по явному флагу.
        return "fluidaudio"
    if requested == "sortformer" and expected_speakers and expected_speakers > 4:
        raise ValueError(
            "Sortformer поддерживает не более четырёх голосов; "
            "используйте --diarization-backend fluidaudio"
        )
    return requested
