"""
Скрипт для проверки и установки GPU поддержки для GTX 1080 TI
"""

import subprocess
import sys
import importlib


def check_package(package_name):
    """Проверка установлен ли пакет"""
    try:
        importlib.import_module(package_name)
        return True
    except ImportError:
        return False


def install_package(package):
    """Установка пакета через pip"""
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def check_gpu_support():
    """Проверка GPU поддержки"""
    print("🔍 Проверка GPU поддержки...")
    
    # Проверка TensorFlow
    if check_package('tensorflow'):
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} установлен")
        
        # Проверка GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"🎮 Найдено GPU устройств: {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu.name}")
        else:
            print("⚠️  GPU не найден или не настроен")
    else:
        print("❌ TensorFlow не установлен")
    
    # Проверка PyTorch
    if check_package('torch'):
        import torch
        print(f"✅ PyTorch {torch.__version__} установлен")
        
        if torch.cuda.is_available():
            print(f"🎮 CUDA доступна: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  CUDA не доступна для PyTorch")
    else:
        print("❌ PyTorch не установлен")
    
    # Проверка Basic Pitch
    if check_package('basic_pitch'):
        print("✅ Basic Pitch установлен")
    else:
        print("❌ Basic Pitch не установлен")
        
        # Предложение установить
        response = input("Установить Basic Pitch? (y/N): ")
        if response.lower() == 'y':
            try:
                print("📦 Устанавливаю Basic Pitch...")
                install_package("basic-pitch")
                install_package("tensorflow>=2.13.0,<2.16.0")
                print("✅ Basic Pitch установлен!")
            except subprocess.CalledProcessError as e:
                print(f"❌ Ошибка установки: {e}")
                print("💡 Рекомендуем использовать conda:")
                print("   conda install tensorflow")
                print("   pip install basic-pitch")


if __name__ == "__main__":
    print("🎵 LyricsNotes - Проверка GPU поддержки")
    print("=" * 50)
    
    check_gpu_support()
    
    print("\n💡 Для оптимальной работы на GTX 1080 TI:")
    print("   1. Убедитесь что установлены последние драйверы NVIDIA")
    print("   2. Установите CUDA Toolkit 11.8 или 12.x")
    print("   3. Используйте conda для установки TensorFlow")