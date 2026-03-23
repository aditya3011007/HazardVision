from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")
    print("YOLO model loaded successfully.")


if __name__ == "__main__":
    main()