# LyricsNotes

Система для выделения вокала из песен и анализа нот с сопоставлением к тексту песни.

## Возможности

- 🎤 **Выделение вокала** с помощью HT Demucs fine-tuned v4
- 🎼 **Определение нот** с помощью Basic Pitch (GPU ускорение)
- 🔗 **Сопоставление нот с текстом** и временными метками
- ⚙️ **Гибкая архитектура** - легко заменить компоненты
- 📊 **Подробный анализ** с сохранением результатов

## Установка

Требуется Python 3.9+ и пакетный менеджер `uv` или `conda`.

### Вариант 1: С помощью conda (рекомендуется для Windows + GPU)

```bash
# Создание окружения из файла
conda env create -f environment.yml
conda activate lyrics-notes

# Установка пакета
pip install -e .
```

### Вариант 2: С помощью uv (без Basic Pitch)

```bash
# Установка зависимостей (будет использоваться librosa)
uv sync

# Для добавления Basic Pitch (требует conda на Windows):
uv add basic-pitch tensorflow
```

### Для GTX 1080 TI:

Убедитесь что установлены CUDA драйверы и библиотеки:
- CUDA Toolkit 11.8 или 12.x
- cuDNN совместимый с вашей версией TensorFlow

## Использование

### Базовый анализ

```bash
# Анализ аудио файла
lyrics-notes analyze song.mp3

# С файлом текста песни
lyrics-notes analyze song.mp3 --lyrics lyrics.txt

# Указать директорию для результатов
lyrics-notes analyze song.mp3 --output ./results
```

### Параметры

```bash
lyrics-notes analyze [АУДИО_ФАЙЛ] [ОПЦИИ]

Опции:
  --lyrics, -l PATH       Файл с текстом песни
  --output, -o PATH       Директория для результатов (по умолчанию: output)
  --vocal-sep TEXT        Алгоритм выделения вокала: demucs (по умолчанию)
  --pitch-det TEXT        Алгоритм определения нот: basic-pitch (по умолчанию), librosa
  --device TEXT           Устройство: auto, cpu, cuda (по умолчанию: auto)
  --save-vocals/--no-save-vocals  Сохранять выделенный вокал (по умолчанию: да)
```

### Информация о компонентах

```bash
lyrics-notes info
```

## Архитектура

Система построена на гибкой архитектуре с интерфейсами:

### Выделение вокала (`VocalSeparator`)
- **DemucsVocalSeparator** - HT Demucs fine-tuned v4

### Определение нот (`PitchDetector`)  
- **BasicPitchDetector** - Spotify Basic Pitch с GPU ускорением для GTX 1080 TI
- **LibrosaDetector** - Librosa PipTrack pitch detection (fallback)

### Добавление новых компонентов

1. Создайте класс, наследующий соответствующий интерфейс
2. Реализуйте необходимые методы
3. Зарегистрируйте в CLI или используйте напрямую

```python
from src.pipeline import LyricsNotePipeline
from src.vocal_separators import DemucsVocalSeparator
from src.pitch_detectors import BasicPitchDetector

# Создание кастомного пайплайна
pipeline = LyricsNotePipeline(
    vocal_separator=DemucsVocalSeparator(device="cuda"),
    pitch_detector=BasicPitchDetector(use_gpu=True, onset_threshold=0.6)
)

# Анализ
result = pipeline.analyze_audio("song.mp3", lyrics_text="...")
```

## Результаты

Система создает:

- **`song_vocals.wav`** - выделенный вокал (если включено)
- **`song_notes.txt`** - подробный анализ нот с текстом

Формат результата:
```
Time: 1.23s - 2.45s
Note: C4 (MIDI: 60.0)
Text: Hello world
Confidence: 0.89
```

## Формат файла текста

Простой текстовый файл, каждая строка - отдельный сегмент:

```
Первая строка песни
Вторая строка песни
Припев начинается здесь
```

В будущем планируется поддержка форматов LRC и SRT с точными временными метками.

## Требования

- Python 3.9+
- uv (пакетный менеджер)
- PyTorch (для Demucs и Basic Pitch)
- CUDA (опционально, для ускорения)

## Лицензия

MIT