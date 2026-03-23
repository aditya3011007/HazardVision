from ultralytics import YOLO


def main():
    model = YOLO("ml/runs/weapon2_yolov8n/weights/best.pt")
    metrics = model.val(data="ml/data/processed/weapon2/data.yaml")
    print(metrics)


if __name__ == "__main__":
    main()