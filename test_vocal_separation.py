#!/usr/bin/env python3
"""
Тест выделения голосовой дорожки с помощью Demucs
"""

import sys
from pathlib import Path
from src.vocal_separators import DemucsVocalSeparator

def test_vocal_separation(audio_file: str):
    """Тест выделения вокала"""
    
    print("🎵 Тест выделения голосовой дорожки")
    print("=" * 50)
    
    audio_path = Path(audio_file)
    if not audio_path.exists():
        print(f"❌ Файл не найден: {audio_path}")
        return False
    
    print(f"📁 Входной файл: {audio_path}")
    print(f"📏 Размер файла: {audio_path.stat().st_size / (1024*1024):.1f} MB")
    
    # Создаем папку output если её нет
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    try:
        # Инициализируем Demucs
        print("\n🔧 Инициализация Demucs...")
        separator = DemucsVocalSeparator(device="auto")  # auto определит CUDA/CPU
        print(f"✅ Используется: {separator.name}")
        
        # Выделяем вокал
        print("\n🎤 Выделение вокала...")
        print("⏳ Это может занять несколько минут...")
        
        vocal_audio = separator.separate_vocals(audio_path)
        sample_rate = separator.get_sample_rate()
        
        print(f"✅ Вокал выделен!")
        print(f"📊 Длительность аудио: {len(vocal_audio) / sample_rate:.1f} секунд")
        print(f"📊 Sample rate: {sample_rate} Hz")
        print(f"📊 Размер массива: {vocal_audio.shape}")
        
        # Сохраняем результат
        import soundfile as sf
        output_path = output_dir / f"{audio_path.stem}_vocals.wav"
        sf.write(output_path, vocal_audio, sample_rate)
        
        print(f"\n💾 Голосовая дорожка сохранена:")
        print(f"   {output_path}")
        print(f"   Размер: {output_path.stat().st_size / (1024*1024):.1f} MB")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Использование: python test_vocal_separation.py <audio_file>")
        print("Пример: python test_vocal_separation.py ljapis-trubeckojj-v-plate-belom.mp3")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    success = test_vocal_separation(audio_file)
    
    if success:
        print("\n🎉 Тест прошел успешно!")
        print("📁 Проверьте папку output/ для файла с вокалом")
    else:
        print("\n❌ Тест не прошел")
        sys.exit(1)