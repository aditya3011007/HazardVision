from ultralytics import YOLO


def main():
    model = YOLO("yolov8m.pt")

    model.train(
        data="ml/data/merged_weapon/data.yaml",
        epochs=60,
        imgsz=1024,
        batch=16,
        project="runs",
        name="merged_weapon_yolov8m",
        device=0,
        pretrained=True,
        patience=20,
        save=True
    )


if __name__ == "__main__":
    main()