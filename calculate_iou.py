def iou_xyxy(a, b):
    """
    Расчёт IoU для двух рамок в формате [x1, y1, x2, y2]
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


print("Пример расчёта IoU:")
truth = [40, 35, 180, 160]  
prediction = [50, 30, 190, 155]  

iou_score = iou_xyxy(truth, prediction)
print(f"Ground truth: {truth}")
print(f"Prediction: {prediction}")
print(f"IoU: {round(iou_score, 3)}")


if iou_score >= 0.5:
    print("✓ Хорошее совпадение (IoU ≥ 0.5)")
elif iou_score > 0:
    print("⚠ Частичное совпадение (0 < IoU < 0.5) — неточная локализация")
else:
    print("✗ Нет пересечения (IoU = 0) — missed detection или лишний объект")
