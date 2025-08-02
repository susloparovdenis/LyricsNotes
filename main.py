"""
Пример использования системы LyricsNotes.
"""
import sys
from pathlib import Path
from src.pipeline import LyricsNotesProcessor
from src.pipeline import DemucsSeparator
from src.pitch_detectors.librosa_detector import LibrosaPitchDetector


def main():
    """Основная функция для демонстрации работы системы."""
    
    print("=== LyricsNotes: Выделение вокала и определение нот ===")
    
    # Создаем процессор с HT Demucs
    processor = LyricsNotesProcessor(vocal_separator=DemucsSeparator())
    
    print(f"Доступные алгоритмы выделения вокала: {processor.get_available_separators()}")
    print(f"Доступные алгоритмы определения нот: {processor.get_available_detectors()}")
    
    # Проверяем аргументы командной строки
    if len(sys.argv) < 2:
        print("\nИспользование: python main.py <путь_к_аудио_файлу>")
        print("Пример: python main.py example.wav")
        return
    
    input_file = Path(sys.argv[1])
    
    if not input_file.exists():
        print(f"Ошибка: файл {input_file} не найден.")
        return
    
    try:
        # Обрабатываем аудио файл
        vocals, notes, sample_rate = processor.process_file(input_file)
        
        # Выводим сводку по нотам
        processor.print_notes_summary(notes)
        
        # Сохраняем результаты
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        
        # Сохраняем выделенный вокал
        vocals_file = output_dir / f"{input_file.stem}_vocals.wav"
        processor.save_vocals(vocals, sample_rate, vocals_file)
        
        # Экспортируем ноты
        notes_file = output_dir / f"{input_file.stem}_notes.txt"
        processor.export_notes(notes, notes_file)
        
        print(f"\nОбработка завершена!")
        print(f"Результаты сохранены в папке: {output_dir}")
        
    except Exception as e:
        print(f"Ошибка при обработке: {e}")
        return


def demo_different_algorithms():
    """Демонстрация различных алгоритмов."""
    
    print("\n=== Демонстрация HT Demucs ===")
    
    # Тестируем HT Demucs
    separator = DemucsSeparator()
    pitch_detector = LibrosaPitchDetector()
    
    if separator.is_available():
        print(f"\nТестируем {separator.get_name()}:")
        processor = LyricsNotesProcessor(
            vocal_separator=separator,
            pitch_detector=pitch_detector
        )
        print(f"  - Алгоритм доступен и готов к использованию")


if __name__ == "__main__":
    main()
    
    # Раскомментируйте для демонстрации разных алгоритмов
    # demo_different_algorithms()