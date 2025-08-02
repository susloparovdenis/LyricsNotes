"""
Простой тест системы LyricsNotes.
"""
import numpy as np
from src.pipeline import LyricsNotesProcessor


def generate_test_audio(duration=2.0, sample_rate=22050):
    """
    Генерирует тестовый аудио сигнал с несколькими нотами.
    
    Args:
        duration: Длительность в секундах
        sample_rate: Частота дискретизации
        
    Returns:
        np.ndarray: Тестовый аудио сигнал
    """
    t = np.linspace(0, duration, int(duration * sample_rate))
    
    # Создаем простую мелодию: C4 -> D4 -> E4 -> F4
    frequencies = [261.63, 293.66, 329.63, 349.23]  # C4, D4, E4, F4
    note_duration = duration / len(frequencies)
    
    audio = np.zeros_like(t)
    
    for i, freq in enumerate(frequencies):
        start_idx = int(i * note_duration * sample_rate)
        end_idx = int((i + 1) * note_duration * sample_rate)
        
        # Генерируем синусоиду для каждой ноты
        note_time = t[start_idx:end_idx] - t[start_idx]
        note_audio = 0.5 * np.sin(2 * np.pi * freq * note_time)
        
        # Применяем плавное затухание/нарастание
        fade_samples = int(0.05 * sample_rate)  # 50ms fade
        if len(note_audio) > 2 * fade_samples:
            note_audio[:fade_samples] *= np.linspace(0, 1, fade_samples)
            note_audio[-fade_samples:] *= np.linspace(1, 0, fade_samples)
        
        audio[start_idx:end_idx] = note_audio
    
    return audio


def test_system():
    """Тестирует основную функциональность системы."""
    
    print("=== Тест системы LyricsNotes ===")
    
    # Создаем процессор
    processor = LyricsNotesProcessor()
    
    print(f"Используемый алгоритм выделения вокала: {processor.vocal_separator.get_name()}")
    print(f"Используемый алгоритм определения нот: {processor.pitch_detector.get_name()}")
    
    # Генерируем тестовый аудио
    print("\nГенерация тестового аудио...")
    sample_rate = 22050
    test_audio = generate_test_audio(duration=2.0, sample_rate=sample_rate)
    
    print(f"Тестовый аудио: {len(test_audio)} сэмплов, {len(test_audio)/sample_rate:.2f} секунд")
    
    # Обрабатываем аудио
    print("\nОбработка аудио...")
    vocals, notes = processor.process_audio(test_audio, sample_rate)
    
    print(f"Выделенный вокал: {len(vocals)} сэмплов")
    
    # Выводим результаты
    processor.print_notes_summary(notes)
    
    # Проверяем базовые результаты
    if len(vocals) > 0:
        print("✓ Выделение вокала работает")
    else:
        print("✗ Проблема с выделением вокала")
    
    if len(notes) > 0:
        print("✓ Определение нот работает")
        
        # Анализируем качество определения нот
        expected_notes = ["C4", "D4", "E4", "F4"]
        detected_names = [note.note_name for note in notes]
        
        print(f"\nОжидаемые ноты: {expected_notes}")
        print(f"Найденные ноты: {detected_names}")
        
        # Простая проверка - есть ли хотя бы одна правильная нота
        correct_notes = sum(1 for note in detected_names if note in expected_notes)
        print(f"Правильно определено: {correct_notes}/{len(expected_notes)} нот")
        
        if correct_notes > 0:
            print("✓ Система частично работает корректно")
        else:
            print("! Возможно нужна настройка параметров")
            
    else:
        print("✗ Ноты не найдены")
    
    print("\n=== Тест завершен ===")


if __name__ == "__main__":
    test_system()