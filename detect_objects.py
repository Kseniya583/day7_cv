from ultralytics import YOLO
import os

import cv2
import numpy as np


test_img = np.zeros((480, 640, 3), dtype=np.uint8)
test_img[:, :] = [255, 0, 0]  # синий фон
cv2.rectangle(test_img, (100, 100), (300, 200), (255, 255, 255), -1)  # белый прямоугольник



os.makedirs("data/detection_examples", exist_ok=True)
cv2.imwrite("data/detection_examples/test_img.jpg", test_img)
print("Создано тестовое изображение: data/detection_examples/test_img.jpg")

detector = YOLO("yolov8s.pt")  


print("Информация о модели:")
print(f"Поддерживаемые классы: {detector.names}")
print(f"Количество классов: {len(detector.names)}")


conf_thresholds = [0.25, 0.5, 0.75]

for conf_th in conf_thresholds:
    print(f"\n--- Inference с conf={conf_th} ---")
    results = detector.predict(
        source="data/detection_examples",
        conf=conf_th,
        save=True,
        project="runs",
        name=f"day7_conf{conf_th}"
    )

   
    for result in results:
        print(f"Изображение: {result.path}")
        print(f"Классы: {result.names}")

        if result.boxes is not None:
            print(f"Найдено объектов: {len(result.boxes)}")
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                class_name = result.names[cls_id]
                print(f"  Объект {i+1}: класс '{class_name}' (ID: {cls_id}), "
                      f"confidence: {confidence:.3f}, координаты: {xyxy}")
        else:
            print("  Объекты не обнаружены")
