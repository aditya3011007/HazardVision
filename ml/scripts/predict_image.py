from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")
    results = model("https://ultralytics.com/images/bus.jpg", save=True)
    print("Prediction complete.")
    print(results[0].boxes)


if __name__ == "__main__":
    main()