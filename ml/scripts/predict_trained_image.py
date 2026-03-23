from ultralytics import YOLO







MODEL_PATH = "runs/detect/runs/merged_weapon_yolov8m/weights/best.pt"
SOURCE_PATH = "sample_inputs"


def main():
    model = YOLO(MODEL_PATH)
    print("Class names:", model.names)

    results = model(
        SOURCE_PATH,
        save=True,
        project="ml/runs",
        name="trained_predictions_lowconf",
        conf=0.15
    )

    print("Prediction complete.\n")

    for result in results:
        print(f"Image: {result.path}")
        if result.boxes is None or len(result.boxes) == 0:
            print("  No detections found.")
            continue

        for box in result.boxes:
            cls_id = int(box.cls.item())
            cls_name = model.names[cls_id]
            conf = float(box.conf.item())
            xyxy = box.xyxy[0].tolist()
            print(f"  class_id={cls_id}, class_name={cls_name}, conf={conf:.4f}, box={xyxy}")


if __name__ == "__main__":
    main()