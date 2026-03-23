from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")
    results = model("sample_inputs", save=True, project="ml/runs", name="sample_preds")
    print(results)


if __name__ == "__main__":
    main()