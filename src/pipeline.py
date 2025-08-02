"""
Основной pipeline для обработки аудио: выделение вокала + определение нот.
"""
import numpy as np
import soundfile as sf
import torch
from typing import List, Optional, Tuple, Union
from pathlib import Path

from .interfaces.pitch_detector import PitchDetectorInterface, Note
from .pitch_detectors.librosa_detector import LibrosaPitchDetector

from demucs import pretrained
from demucs.apply import apply_model


class DemucsSeparator:
    """
    Выделение вокала с помощью HT Demucs.
    """

    def __init__(self, model_name: str = 'htdemucs'):
        self.model_name = model_name
        print(f"Загружаем модель {model_name}...")
        self.model = pretrained.get_model(self.model_name)

    def separate_vocals(self, audio: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Выделяет вокал используя HT Demucs.
        
        Args:
            audio: Аудио сигнал
            sample_rate: Частота дискретизации
            
        Returns:
            Tuple[vocals, accompaniment]: Кортеж (вокал, аккомпанемент)
        """
        # Преобразуем в формат для Demucs
        if len(audio.shape) == 1:
            # Моно -> стерео
            audio = np.stack([audio, audio])
        elif len(audio.shape) == 2 and audio.shape[1] == 2:
            # Транспонируем если нужно (samples, channels) -> (channels, samples)
            audio = audio.T
        
        # Конвертируем в torch tensor
        audio_tensor = torch.from_numpy(audio.astype(np.float32))
        
        # Применяем модель Demucs
        with torch.no_grad():
            sources = apply_model(self.model, audio_tensor[None])[0]
        
        # Источники: [drums, bass, other, vocals]
        vocals = sources[3].numpy()  # вокал - последний источник
        
        # Остальные инструменты как аккомпанемент
        accompaniment = (sources[0] + sources[1] + sources[2]).numpy()
        
        # Конвертируем в моно для дальнейшей обработки
        vocals_mono = np.mean(vocals, axis=0) if vocals.shape[0] > 1 else vocals[0]
        accompaniment_mono = np.mean(accompaniment, axis=0) if accompaniment.shape[0] > 1 else accompaniment[0]
        
        return vocals_mono, accompaniment_mono

    def get_name(self) -> str:
        return "HT Demucs v4"

    def is_available(self) -> bool:
        try:
            import demucs
            return True
        except ImportError:
            return False


class LyricsNotesProcessor:
    """
    Основной класс для обработки аудио: выделение вокала и определение нот.
    """

    def __init__(self, 
                 vocal_separator: Optional[DemucsSeparator] = None,
                 pitch_detector: Optional[PitchDetectorInterface] = None):
        """
        Args:
            vocal_separator: Алгоритм выделения вокала (по умолчанию DemucsSeparator)
            pitch_detector: Алгоритм определения нот (по умолчанию LibrosaPitchDetector)
        """
        self.vocal_separator = vocal_separator or DemucsSeparator()
        self.pitch_detector = pitch_detector or LibrosaPitchDetector()
        
        # Проверяем доступность алгоритмов
        if not self.vocal_separator.is_available():
            raise RuntimeError(f"Vocal separator {self.vocal_separator.get_name()} недоступен")
        
        if not self.pitch_detector.is_available():
            raise RuntimeError(f"Pitch detector {self.pitch_detector.get_name()} недоступен")

    def load_audio(self, file_path: Union[str, Path]) -> Tuple[np.ndarray, int]:
        """
        Загружает аудио файл.
        
        Args:
            file_path: Путь к аудио файлу
            
        Returns:
            Tuple[audio, sample_rate]: Аудио данные и частота дискретизации
        """
        audio, sample_rate = sf.read(file_path)
        return audio, sample_rate

    def process_audio(self, audio: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, List[Note]]:
        """
        Полная обработка аудио: выделение вокала + определение нот.
        
        Args:
            audio: Аудио сигнал
            sample_rate: Частота дискретизации
            
        Returns:
            Tuple[vocals, notes]: Выделенный вокал и список нот
        """
        print(f"Выделение вокала с помощью {self.vocal_separator.get_name()}...")
        vocals, accompaniment = self.vocal_separator.separate_vocals(audio, sample_rate)
        
        print(f"Определение нот с помощью {self.pitch_detector.get_name()}...")
        notes = self.pitch_detector.detect_notes(vocals, sample_rate)
        
        return vocals, notes

    def process_file(self, file_path: Union[str, Path]) -> Tuple[np.ndarray, List[Note], int]:
        """
        Полная обработка аудио файла.
        
        Args:
            file_path: Путь к аудио файлу
            
        Returns:
            Tuple[vocals, notes, sample_rate]: Выделенный вокал, ноты и частота дискретизации
        """
        print(f"Загрузка аудио из {file_path}...")
        audio, sample_rate = self.load_audio(file_path)
        
        vocals, notes = self.process_audio(audio, sample_rate)
        
        return vocals, notes, sample_rate

    def save_vocals(self, vocals: np.ndarray, sample_rate: int, output_path: Union[str, Path]):
        """
        Сохраняет выделенный вокал в файл.
        
        Args:
            vocals: Аудио данные вокала
            sample_rate: Частота дискретизации
            output_path: Путь для сохранения
        """
        sf.write(output_path, vocals, sample_rate)
        print(f"Вокал сохранен в {output_path}")

    def export_notes(self, notes: List[Note], output_path: Union[str, Path]):
        """
        Экспортирует ноты в текстовый файл.
        
        Args:
            notes: Список нот
            output_path: Путь для сохранения
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("Start Time\tEnd Time\tDuration\tFrequency\tNote\n")
            for note in notes:
                duration = note.end_time - note.start_time
                f.write(f"{note.start_time:.3f}\t{note.end_time:.3f}\t{duration:.3f}\t"
                       f"{note.pitch:.2f}\t{note.note_name}\n")
        
        print(f"Ноты экспортированы в {output_path}")

    def print_notes_summary(self, notes: List[Note]):
        """
        Выводит краткую сводку по найденным нотам.
        
        Args:
            notes: Список нот
        """
        if not notes:
            print("Ноты не найдены.")
            return
        
        print(f"\nНайдено {len(notes)} нот:")
        print("Время\t\tНота\tЧастота")
        print("-" * 35)
        
        for note in notes[:10]:  # Показываем первые 10 нот
            duration = note.end_time - note.start_time
            print(f"{note.start_time:.2f}-{note.end_time:.2f}s\t{note.note_name}\t{note.pitch:.1f} Hz")
        
        if len(notes) > 10:
            print(f"... и ещё {len(notes) - 10} нот")

    def get_available_separators(self) -> List[str]:
        """Возвращает список доступных алгоритмов выделения вокала."""
        separators = [DemucsSeparator()]
        return [sep.get_name() for sep in separators if sep.is_available()]

    def get_available_detectors(self) -> List[str]:
        """Возвращает список доступных алгоритмов определения нот."""
        detectors = [LibrosaPitchDetector()]
        return [det.get_name() for det in detectors if det.is_available()]