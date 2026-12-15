import json
from calculate_iou import iou_xyxy

def analyze_detection_results(image_name, ground_truth, predictions):
    """
    Анализ детекции: сопоставление с ground truth
    ground_truth: список рамок [x1,y1,x2,y2, class_id]
    predictions: список предсказаний [x1,y1,x2,y2, class_id, confidence]
    """
    print(f"\nАнализ изображения: {image_name}")
    print(f"Ground truth объектов: {len(ground_truth)}")
    print(f"Предсказанных объектов: {len(predictions)}")

    matched = []
    unmatched_gt = list(range(len(ground_truth)))
    unmatched_pred = list(range(len(predictions)))


    for gt_idx, gt in enumerate(ground_truth):
        for pred_idx, pred in enumerate(predictions):
            if gt[4] == pred[4]: 
                iou = iou_xyxy(gt[:4], pred[:4])
                if iou >= 0.5:  
                    matched.append((gt_idx, pred_idx, iou, pred[5]))
                    unmatched_gt.remove(gt_idx)
                    unmatched_pred.remove(pred_idx)

    print(f"Сопоставлено пар: {len(matched)}")
    for gt_idx, pred_idx, iou, conf in matched:
        print(f"  GT{gt_idx} ↔ Pred{pred_idx}: IoU={iou:.3f}, conf={conf:.3f}")

    if unmatched_gt:
        print(f"Missed detection: {len(unmatched_gt)} объектов не обнаружено")
    if unmatched_pred:
        print(f"Лишние объекты: {len(unmatched_pred)} предсказаний без соответствия")


example_ground_truth = [
    [40, 35, 180, 160, 0], 
    [200, 100, 300, 200, 1]  
]

example_predictions = [
    [50, 30, 190, 155, 0, 0.85],  
    [350, 50, 450, 150, 2, 0.6]  
]

analyze_detection_results("example_img.jpg", example_ground_truth, example_predictions)
