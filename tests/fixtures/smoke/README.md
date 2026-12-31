# Записи для проверки релиза

Две фразы из Common Voice 17 (ru, test), Mozilla, лицензия CC0:

- `common_voice_ru_18988622.mp3` — «При оказании поддержки мы руководствуемся
  тремя принципами.»
- `common_voice_ru_26606848.mp3` — «У них отсутствуют почти все необходимые
  инструменты для решения этой проблемы.»

Обе модели на них не ошибаются (`experiments/public-benchmark`), поэтому
тест проверяет путь целиком, а не качество.

Одна фраза из FLEURS (en_us, test, предложение 1940), Google, лицензия
CC BY 4.0, перекодирована из WAV в MP3:

- `fleurs_en_5910253289107526048.mp3` — «All things considered, we should not
  be surprised if our own ancestors solved their "protein problem" in somewhat
  the same way that chimps on the savanna do today.»

На ней проверяются английский маршрут и Parakeet в роли основной модели
(языки `PARAKEET_LANGUAGES`): язык речи Parakeet определяет сам, поэтому
отдельная немецкая запись для проверки пути не нужна.
