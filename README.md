# LyricsNotes

Система для выделения вокала из песен и разложения его на ноты с гибкой архитектурой.

## Возможности

- **Выделение вокала** из аудио файлов с помощью различных алгоритмов
- **Определение высоты тона** и разложение на музыкальные ноты
- **Гибкая архитектура** - легкая замена алгоритмов
- **Поддержка различных форматов** аудио (WAV, MP3, FLAC и др.)

## Установка

1. Клонируйте репозиторий:
```bash
git clone <repository-url>
cd LyricsNotes
```

2. Создайте виртуальное окружение:
```bash
uv venv --python 3.10
. .venv/Scripts/Activate.ps1  # Windows
```

3. Установите зависимости:
```bash
pip install librosa soundfile numpy scipy
```

## Использование

### Базовое использование

```bash
python main.py path/to/your/audio.wav
```

### Программное использование

```python
from src.pipeline import LyricsNotesProcessor

# Создаем процессор
processor = LyricsNotesProcessor()

# Обрабатываем файл
vocals, notes, sample_rate = processor.process_file("song.wav")

# Выводим результаты
processor.print_notes_summary(notes)

# Сохраняем результаты
processor.save_vocals(vocals, sample_rate, "vocals.wav")
processor.export_notes(notes, "notes.txt")
```

### Настройка алгоритмов

```python
from src.vocal_separators.librosa_separator import LibrosaSeparator
from src.vocal_separators.spectral_separator import SpectralSeparator
from src.pitch_detectors.librosa_detector import LibrosaPitchDetector

# Различные алгоритмы выделения вокала
separator1 = LibrosaSeparator()                    # HPSS
separator2 = SpectralSeparator(center_isolation=True)  # Center channel

# Настройка детектора высоты тона
detector = LibrosaPitchDetector(fmin=80, fmax=400)

# Создание процессора с кастомными алгоритмами
processor = LyricsNotesProcessor(
    vocal_separator=separator1,
    pitch_detector=detector
)
```

## Архитектура

Система построена на модульной архитектуре с четкими интерфейсами:

### Интерфейсы
- `VocalSeparatorInterface` - для алгоритмов выделения вокала
- `PitchDetectorInterface` - для алгоритмов определения высоты тона

### Реализации выделения вокала
- `LibrosaSeparator` - HPSS (Harmonic-Percussive Source Separation)
- `SpectralSeparator` - Спектральные методы (center channel isolation)

### Реализации определения нот
- `LibrosaPitchDetector` - PYIN алгоритм из librosa

## Добавление новых алгоритмов

### Новый алгоритм выделения вокала

```python
from src.interfaces.vocal_separator import VocalSeparatorInterface

class MyVocalSeparator(VocalSeparatorInterface):
    def separate_vocals(self, audio, sample_rate):
        # Ваш алгоритм
        vocals = ...
        accompaniment = ...
        return vocals, accompaniment
    
    def get_name(self):
        return "My Algorithm"
    
    def is_available(self):
        return True
```

### Новый алгоритм определения нот

```python
from src.interfaces.pitch_detector import PitchDetectorInterface, Note

class MyPitchDetector(PitchDetectorInterface):
    def detect_notes(self, audio, sample_rate):
        # Ваш алгоритм
        notes = [Note(pitch=440, start_time=0, end_time=1, note_name="A4")]
        return notes
    
    def get_name(self):
        return "My Pitch Detector"
    
    def is_available(self):
        return True
```

## Форматы выхода

### Ноты (notes.txt)
```
Start Time	End Time	Duration	Frequency	Note
0.000	0.500	0.500	440.00	A4
0.500	1.000	0.500	493.88	B4
```

### Аудио
- Выделенный вокал сохраняется в формате WAV

## Требования

- Python 3.10+
- librosa
- soundfile 
- numpy
- scipy

## Планы развития

- [ ] Интеграция Spleeter для улучшенного выделения вокала
- [ ] Поддержка Basic Pitch для лучшего определения нот
- [ ] Экспорт в MIDI формат
- [ ] GUI интерфейс
- [ ] Пакетная обработка файлов
- [ ] Поддержка реального времени

## Лицензия

MIT License
