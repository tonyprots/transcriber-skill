import pytest

from audio_transcription.fillers import fix_punctuation_spacing, strip_filler_segments, strip_fillers
from audio_transcription.models import Segment


def test_filler_at_sentence_start_is_removed_and_next_word_capitalized() -> None:
    assert strip_fillers("Э-э-э, мы вообще куда идём?") == ("Мы вообще куда идём?", 1)
    assert strip_fillers("А-а, у них все окна открыты.") == ("У них все окна открыты.", 1)
    assert strip_fillers("Хмм, эта дорога довольно длинная.") == ("Эта дорога довольно длинная.", 1)


def test_filler_as_own_sentence_and_at_end() -> None:
    assert strip_fillers("Все окна открыты. Хмм. Да.") == ("Все окна открыты. Да.", 1)
    assert strip_fillers("Нужно завести аккаунт. Э-э-э") == ("Нужно завести аккаунт.", 1)
    assert strip_fillers("собрались и-и-и ну и пошли в парк") == ("собрались ну и пошли в парк", 1)


def test_real_words_and_single_conjunctions_survive() -> None:
    text = "а погода там такая, что вы удивитесь, и солнце, и море, uh-huh, um"
    assert strip_fillers(text) == ("а погода там такая, что вы удивитесь, и солнце, и море, uh-huh,", 1)
    assert strip_fillers("Ну, так обычно и бывает с поездами.") == ("Ну, так обычно и бывает с поездами.", 0)


def test_segment_of_only_fillers_is_dropped_and_others_kept() -> None:
    segments = [
        Segment(0, 1, "Э-э-э."),
        Segment(1, 2, "Ам, привет", speakers=("speaker_1",)),
        Segment(2, 3, "Чистое окно"),
    ]
    result, removed = strip_filler_segments(segments)
    assert removed == 2
    assert [segment.text for segment in result] == ["Привет", "Чистое окно"]
    assert result[0].speakers == ("speaker_1",)
    assert result[1] is segments[2]


def test_glued_dash_and_quotes_get_spaces() -> None:
    assert fix_punctuation_spacing("Текущий план—3 шага, где первый— это") == (
        "Текущий план — 3 шага, где первый — это"
    )
    assert fix_punctuation_spacing("в конце раздела«Отчёты»слово") == (
        "в конце раздела «Отчёты» слово"
    )
    assert fix_punctuation_spacing("а—б—в") == "а — б — в"


def test_numeric_range_and_spaced_dash_are_untouched() -> None:
    for text in ("скидки 30—50%", "— Привет", "уже — есть", "«Цитата», — сказал"):
        assert fix_punctuation_spacing(text) == text


def test_segment_with_only_spacing_fix_is_rewritten() -> None:
    segments, removed = strip_filler_segments([Segment(0, 1, "пункт— про")])
    assert removed == 0
    assert segments[0].text == "пункт — про"


def test_filler_inside_sentence_keeps_the_sentence_end() -> None:
    """Точка после филлера посреди фразы — конец предыдущего предложения.

    Раньше она уходила вместе с филлером, и два предложения сливались:
    «до вокзала, хмм. Потом» → «до вокзала, Потом».
    """
    assert strip_fillers("Мы пошли, э. Потом вернулись.") == ("Мы пошли. Потом вернулись.", 1)
    assert strip_fillers("Ну и всё, э.") == ("Ну и всё.", 1)
    assert strip_fillers("Так, э-э-э. С чего начать?") == ("Так. С чего начать?", 1)
    assert strip_fillers("Ты пошёл, э?") == ("Ты пошёл?", 1)
    # Многоточие уходит или остаётся целиком, а не по одной точке.
    assert strip_fillers("важно Хмм... Блин, вот") == ("важно... Блин, вот", 1)
    assert strip_fillers("Хмм... Блин, вот") == ("Блин, вот", 1)


def test_closing_quote_does_not_start_a_sentence() -> None:
    assert strip_fillers("Он сказал «да» э, потом ушёл") == ("Он сказал «да» потом ушёл", 1)
    assert strip_fillers("Он сказал «Да!» э, потом ушёл") == ("Он сказал «Да!» Потом ушёл", 1)


def test_millimetres_after_a_number_are_not_a_filler() -> None:
    assert strip_fillers("Толщина 5 мм. Дальше идём.") == ("Толщина 5 мм. Дальше идём.", 0)
    assert strip_fillers("Диаметр 10 мм, длина 3 м.") == ("Диаметр 10 мм, длина 3 м.", 0)
    assert strip_fillers("Зазор 2мм, ммм, хватит") == ("Зазор 2мм, хватит", 1)
    assert strip_fillers("Ммм, давай") == ("Давай", 1)
    assert strip_fillers("Ну мм, давай") == ("Ну давай", 1)


def test_units_after_a_spelled_number_and_letter_names_survive() -> None:
    for text in ("Болт пять мм, длина десять мм.", "Нужно полтора мм зазора.", "Вариант Э лучше.",
                 "Возьми размера эм две штуки."):
        assert strip_fillers(text) == (text, 0)
    assert strip_fillers("Так, эм, давай") == ("Так, давай", 1)
    assert strip_fillers("Ну, э, пойдём") == ("Ну, пойдём", 1)


@pytest.mark.parametrize("raw, expected", [
    ("Отправь отчёт завтра. Okay.", "Отправь отчёт завтра."),
    ("Отправь отчёт завтра. Mhm.", "Отправь отчёт завтра."),
    ("Отправь отчёт завтра. Mm-hmm. Yeah.", "Отправь отчёт завтра."),
    ("Отправь отчёт завтра, okay.", "Отправь отчёт завтра."),
    ("Отправь отчёт завтра mhm", "Отправь отчёт завтра"),
    ("Готово? Yeah.", "Готово?"),
    ("Okay. Отправь отчёт.", "Отправь отчёт."),
    ("Первое. Okay. Второе.", "Первое. Второе."),
    ("Mhm, отправь отчёт.", "Отправь отчёт."),
    ("Так, мхм, ладно.", "Так, ладно."),
    ("Mhm.", ""),
])
def test_english_junk_is_removed_from_russian(raw: str, expected: str) -> None:
    assert strip_fillers(raw, "ru")[0] == expected


@pytest.mark.parametrize("raw", [
    "Okay.", "Окей, отправляй.", "Отправляй. Окей.", "Угу. Ага.", "Нажми OK.", "Нажми кнопку. OK.",
    "Напиши слово okay в заголовке.", "Отправим завтра. Okay?", "Отправим завтра, okay?",
    "Он ответил. Yes.", "Он ответил. Thanks.", "Открой so.py и right.css.",
    "Версия 2.0. Файл well.txt.", "Зайди на сайт. ok.ru. Потом закрой.",
    "Он сказал так. We are done. Okay. Let's go. И ушёл.",
])
def test_real_words_stay_in_russian(raw: str) -> None:
    assert strip_fillers(raw, "ru") == (raw, 0)


@pytest.mark.parametrize("language", ["en", None])
def test_english_speech_keeps_its_interjections(language: str | None) -> None:
    raw = "We are done. Okay. Mhm. Yeah."
    assert strip_fillers(raw, language) == (raw, 0)


def test_foreign_windows_among_russian_ones() -> None:
    def windows(*texts: str) -> list[Segment]:
        return [Segment(float(i), i + 1.0, text) for i, text in enumerate(texts)]

    kept, removed = strip_filler_segments(
        windows("Отправим завтра. Okay.", "Mhm.", "Yeah.", "Okay.", "Да, согласен."), "ru"
    )
    # «Okay.» отдельной репликой может быть ответом собеседника.
    assert [segment.text for segment in kept] == ["Отправим завтра.", "Okay.", "Да, согласен."]
    assert removed == 3
    english = windows("We are done.", "Yeah.")
    assert strip_filler_segments(english, "en") == (english, 0)


@pytest.mark.parametrize("text, language", [
    ("Wir treffen uns um 8 Uhr am Bahnhof.", "de"),
    ("Um dia vou lá.", "pt"),
    ("Er sagte »ja«und ging—schnell.", "de"),
])
def test_other_languages_keep_words_that_look_like_fillers(text: str, language: str) -> None:
    assert strip_filler_segments([Segment(0, 1, text)], language)[0][0].text == text


def test_plain_sounds_are_removed_in_any_language() -> None:
    assert strip_fillers("Hmm, wir gehen.", "de")[0] == "Wir gehen."
    assert strip_fillers("Um, we go.", "en")[0] == "We go."
