from ultralytics import YOLO


# Загрузка предобученной модели
model = YOLO("yolov8n.pt")  # можно использовать yolov8s.pt, yolov8m.pt и т. д.


# Обучение
results = model.train(
    data="./datasets/my_dataset/dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="day7_detection"
)
