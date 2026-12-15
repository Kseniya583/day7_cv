"""
Основной скрипт для запуска детекции и анализа
"""

import subprocess
import sys

def install_requirements():
    """Установка необходимых пакетов"""
    required = ['ultralytics', 'torch', 'torchvision']
    for package in required:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

if __name__ == "__main__":
   
    install_requirements()

    
    print("=== Запуск детекции ===")
    subprocess.run([sys.executable, "scripts/detect_objects.py"])

    
    print("\n=== Расчёт IoU ===")
    subprocess.run([sys.executable, "scripts/calculate_iou.py"])
    
    print("\n=== Анализ результатов ===")
    subprocess.run([sys.executable, "scripts/analyze_results.py"])

    print("\nГотово! Результаты сохранены в папке runs/")
