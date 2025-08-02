"""
Интерфейс для модулей определения высоты тона и нот.
"""
from abc import ABC, abstractmethod
from typing import List, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class Note:
    """Представление музыкальной ноты."""
    pitch: float  # Частота в Гц
    start_time: float  # Время начала в секундах
    end_time: float  # Время окончания в секундах
    note_name: Optional[str] = None  # Название ноты (C4, D#5, etc.)
    confidence: float = 1.0  # Уверенность в определении (0-1)


class PitchDetectorInterface(ABC):
    """
    Абстрактный интерфейс для алгоритмов определения высоты тона.
    Позволяет легко заменять различные реализации (basic-pitch, librosa и др.)
    """

    @abstractmethod
    def detect_pitch(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Определяет высоту тона во времени.
        
        Args:
            audio: Аудио сигнал (желательно вокал)
            sample_rate: Частота дискретизации
            
        Returns:
            np.ndarray: Массив частот по времени (Hz), NaN для отсутствия тона
        """
        pass

    @abstractmethod
    def detect_notes(self, audio: np.ndarray, sample_rate: int) -> List[Note]:
        """
        Определяет ноты с временными границами.
        
        Args:
            audio: Аудио сигнал (желательно вокал)
            sample_rate: Частота дискретизации
            
        Returns:
            List[Note]: Список найденных нот
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Возвращает название алгоритма."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Проверяет, доступен ли алгоритм (установлены ли зависимости)."""
        pass