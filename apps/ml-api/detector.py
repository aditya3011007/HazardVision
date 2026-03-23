from pathlib import Path
from typing import List, Dict, Any
import uuid

import cv2
from ultralytics import YOLO


def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = box_area(box1)
    area2 = box_area(box2)
    union = area1 + area2 - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


def intersection_over_smaller(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    smaller = min(box_area(box1), box_area(box2))
    if smaller <= 0:
        return 0.0
    return inter_area / smaller


def center_of(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def point_inside_box(point, box):
    x, y = point
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def should_merge_same_object(det_a: Dict[str, Any], det_b: Dict[str, Any]) -> bool:
    if det_a["class_id"] != det_b["class_id"]:
        return False

    box_a = det_a["bbox_xyxy"]
    box_b = det_b["bbox_xyxy"]

    iou = compute_iou(box_a, box_b)
    ios = intersection_over_smaller(box_a, box_b)

    center_a = center_of(box_a)
    center_b = center_of(box_b)

    center_a_in_b = point_inside_box(center_a, box_b)
    center_b_in_a = point_inside_box(center_b, box_a)

    area_a = box_area(box_a)
    area_b = box_area(box_b)
    bigger = max(area_a, area_b)
    smaller = min(area_a, area_b)
    area_ratio = bigger / max(smaller, 1.0)

    # Standard overlap duplicate
    if iou >= 0.30:
        return True

    # Strong nested overlap duplicate
    if ios >= 0.75:
        return True

    # One box mostly encloses the other's center and is much bigger
    if (center_a_in_b or center_b_in_a) and area_ratio >= 1.8 and ios >= 0.45:
        return True

    return False


def choose_better_box(det_a: Dict[str, Any], det_b: Dict[str, Any]) -> Dict[str, Any]:
    box_a = det_a["bbox_xyxy"]
    box_b = det_b["bbox_xyxy"]

    area_a = box_area(box_a)
    area_b = box_area(box_b)

    conf_a = det_a["confidence"]
    conf_b = det_b["confidence"]

    # If confidences are close, prefer the tighter box
    if abs(conf_a - conf_b) <= 0.15:
        return det_a if area_a <= area_b else det_b

    # Otherwise prefer higher confidence
    return det_a if conf_a >= conf_b else det_b


def filter_duplicate_detections(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []

    for det in detections:
        replaced = False

        for i, kept in enumerate(filtered):
            if should_merge_same_object(det, kept):
                filtered[i] = choose_better_box(det, kept)
                replaced = True
                break

        if not replaced:
            filtered.append(det)

    # Final sort for clean output
    filtered.sort(key=lambda x: x["confidence"], reverse=True)
    return filtered


class WeaponDetector:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.class_names = self.model.names

    def predict_image(self, image_path: str, conf: float = 0.30) -> List[Dict[str, Any]]:
        results = self.model.predict(
            source=image_path,
            conf=conf,
            save=False,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            for box in result.boxes:
                cls_id = int(box.cls.item())
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "class_id": cls_id,
                    "class_name": self.class_names[cls_id],
                    "confidence": round(confidence, 4),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                })

        return filter_duplicate_detections(detections)

    def draw_and_save(self, image_path: str, detections: List[Dict[str, Any]], output_root: str) -> str:
        request_id = uuid.uuid4().hex
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not read image for annotation.")

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
            label = f"{det['class_name']} {det['confidence']:.2f}"

            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                image,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
                cv2.LINE_AA
            )

        output_path = output_root / f"{request_id}.jpg"
        cv2.imwrite(str(output_path), image)
        return str(output_path)