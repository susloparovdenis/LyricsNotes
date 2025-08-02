"""
Определение высоты тона с помощью librosa.
"""
import numpy as np
from typing import List
import librosa
from ..interfaces.pitch_detector import PitchDetectorInterface, Note


class LibrosaPitchDetector(PitchDetectorInterface):
    """
    Определение высоты тона с помощью librosa.pyin().
    Использует вероятностный алгоритм YIN.
    """

    def __init__(self, fmin: float = 80.0, fmax: float = 400.0, 
                 frame_length: int = 2048, hop_length: int = 512):
        """
        Args:
            fmin: Минимальная частота для поиска (Hz)
            fmax: Максимальная частота для поиска (Hz)  
            frame_length: Длина окна для анализа
            hop_length: Шаг между окнами
        """
        self.fmin = fmin
        self.fmax = fmax
        self.frame_length = frame_length
        self.hop_length = hop_length

    def detect_pitch(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Определяет высоту тона во времени.
        
        Args:
            audio: Аудио сигнал (желательно вокал)
            sample_rate: Частота дискретизации
            
        Returns:
            np.ndarray: Массив частот по времени (Hz), NaN для отсутствия тона
        """
        # Преобразуем в моно, если нужно
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
        
        # Используем pyin для определения высоты тона
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=self.fmin,
            fmax=self.fmax,
            sr=sample_rate,
            frame_length=self.frame_length,
            hop_length=self.hop_length
        )
        
        # Заменяем невокализованные участки на NaN
        f0[~voiced_flag] = np.nan
        
        return f0

    def detect_notes(self, audio: np.ndarray, sample_rate: int) -> List[Note]:
        """
        Определяет ноты с временными границами.
        
        Args:
            audio: Аудио сигнал (желательно вокал)
            sample_rate: Частота дискретизации
            
        Returns:
            List[Note]: Список найденных нот
        """
        f0 = self.detect_pitch(audio, sample_rate)
        
        # Вычисляем временные метки
        times = librosa.frames_to_time(
            np.arange(len(f0)), 
            sr=sample_rate, 
            hop_length=self.hop_length
        )
        
        notes = []
        current_note = None
        
        for i, (time, freq) in enumerate(zip(times, f0)):
            if np.isnan(freq):
                # Конец ноты
                if current_note is not None:
                    current_note.end_time = time
                    notes.append(current_note)
                    current_note = None
            else:
                if current_note is None:
                    # Начало новой ноты
                    current_note = Note(
                        pitch=freq,
                        start_time=time,
                        end_time=time,
                        note_name=self._freq_to_note_name(freq)
                    )
                else:
                    # Продолжение ноты - обновляем конец и проверяем изменение высоты
                    current_note.end_time = time
                    
                    # Если высота изменилась значительно, начинаем новую ноту
                    if abs(freq - current_note.pitch) > 20:  # Порог в Гц
                        notes.append(current_note)
                        current_note = Note(
                            pitch=freq,
                            start_time=time,
                            end_time=time,
                            note_name=self._freq_to_note_name(freq)
                        )
        
        # Добавляем последнюю ноту, если есть
        if current_note is not None:
            notes.append(current_note)
        
        return notes

    def _freq_to_note_name(self, freq: float) -> str:
        """
        Преобразует частоту в название ноты.
        
        Args:
            freq: Частота в Гц
            
        Returns:
            str: Название ноты (например, "C4", "F#5")
        """
        if np.isnan(freq) or freq <= 0:
            return "N/A"
        
        # A4 = 440 Hz
        A4 = 440.0
        C0 = A4 * np.power(2, -4.75)  # C0 is about 16.35 Hz
        
        # Вычисляем номер полутона от C0
        h = 12 * np.log2(freq / C0)
        octave = int(h) // 12
        n = int(h) % 12
        
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        return f"{note_names[n]}{octave}"

    def get_name(self) -> str:
        return "Librosa PYIN"

    def is_available(self) -> bool:
        try:
            import librosa
            return True
        except ImportError:
            return False