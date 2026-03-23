# HazardVision

HazardVision is a real-time safety detection platform for identifying potentially dangerous handheld objects in images and video. It combines deep learning-based object detection with incident-level reasoning to surface alerts, reduce noisy detections, and provide a foundation for a broader public-safety awareness system.

## Overview

The project began as a weapon-detection prototype and evolved into a more complete safety-focused pipeline. The current version uses a YOLO-based detector trained on merged gun/knife datasets, a FastAPI backend for inference, and an incident analysis layer that classifies detections into actionable states such as `ignore`, `monitor`, `needs_review`, and `critical`.

The system is designed to support future expansion into a larger agentic safety platform with event memory, human review workflows, and additional public-safety modules.

## Features

- Real-time image-based hazardous object detection
- Detection of `guns` and `knife` classes
- Post-processing to reduce duplicate overlapping detections
- Incident triage layer with severity and reasoning
- FastAPI backend with structured JSON responses
- Annotated output image generation
- Modular code structure for future verifier, tracking, and frontend integration
- Training pipeline for custom YOLO models on merged datasets

## Tech Stack

**Backend / ML**
- Python
- PyTorch
- Ultralytics YOLO
- OpenCV
- FastAPI
- Uvicorn

**Planned / Extendable**
- Next.js
- TypeScript
- Tailwind CSS
- PostgreSQL
- Docker

## Project Structure

```text
HazardVision/
├── apps/
│   └── ml-api/
│       ├── main.py
│       ├── detector.py
│       ├── incident_agent.py
│       ├── config.py
│       ├── schemas.py
│       ├── uploads/
│       └── outputs/
├── ml/
│   ├── scripts/
│   │   ├── train_yolo.py
│   │   ├── predict_trained_image.py
│   │   ├── validate_yolo.py
│   │   └── merge_weapon_datasets.py
│   ├── data/
│   └── models/
├── sample_inputs/
├── .gitignore
├── requirements.txt
└── README.md
```

## How It Works

### 1. Detection
A custom YOLO model detects hazardous handheld objects in an input image and returns candidate bounding boxes with class labels and confidences.

### 2. Post-Processing
The detector output is filtered to reduce duplicate overlapping boxes using custom geometric suppression logic.

### 3. Incident Analysis
The API passes filtered detections into an incident agent that assigns:
- a status
- a severity
- a short reasoning trail

This makes the output more useful than raw object detection alone.

## API Response Example

```json
{
  "filename": "example.jpg",
  "num_detections": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "guns",
      "confidence": 0.82,
      "bbox_xyxy": [214.2, 133.4, 311.8, 256.7]
    }
  ],
  "incident": {
    "status": "critical",
    "severity": "high",
    "reasoning": [
      "1 hazardous object(s) detected",
      "Detected classes: guns",
      "Highest confidence: 0.82",
      "Critical class detected with high confidence"
    ]
  },
  "annotated_image_path": "apps/ml-api/outputs/<request_id>.jpg"
}
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/aditya3011007/HazardVision.git
cd HazardVision
```

### 2. Create and activate a virtual environment

#### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you do not have a `requirements.txt` ready yet, install the core packages manually:

```bash
pip install ultralytics opencv-python fastapi uvicorn python-multipart pillow numpy pydantic torch torchvision scikit-learn matplotlib
```

## Running the API

From the project root:

```bash
cd apps/ml-api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Then open:

```text
http://127.0.0.1:8000/docs
```

This opens the Swagger UI where you can test:
- `GET /health`
- `POST /predict/image`

## Running Local Image Prediction

Place test images inside `sample_inputs/`, then run:

```bash
python ml/scripts/predict_trained_image.py
```

This will load the trained model, run inference on local images, and print detections.

## Training

### Detector Training
Train a YOLO model on the prepared merged dataset:

```bash
python ml/scripts/train_yolo.py
```

### Validation
Validate a trained model:

```bash
python ml/scripts/validate_yolo.py
```

## Dataset Strategy

The current detector was improved by merging multiple gun/knife datasets into a unified label space:

- `guns`
- `knife`

This significantly improved generalization compared to the initial baseline model.

### Current limitation
Although merged positive datasets improved performance, the system can still produce false positives on visually similar non-weapon objects in difficult real-world scenes.

## Key Improvements Made

- Built a working end-to-end detection backend
- Trained a custom YOLO detector on a merged multi-source dataset
- Improved prediction quality over the initial baseline
- Added duplicate detection filtering to reduce overlapping boxes
- Added incident reasoning to make outputs more actionable

## Limitations

- The current version focuses only on image-based hazardous object detection
- Some semantic false positives can still occur in challenging scenes
- No second-stage verifier is integrated in the current GitHub version
- No persistent database or frontend dashboard is included yet
- Video tracking and temporal reasoning are planned but not finalized in this version

## Future Work

- Add hard-negative mining for better false-positive rejection
- Add a second-stage verifier (`gun`, `knife`, `non_threat`)
- Add video inference and multi-frame incident tracking
- Add PostgreSQL-backed incident history
- Add a modern Next.js frontend dashboard
- Expand into a broader public-safety awareness platform with intrusion and suspicious-object monitoring

## Why This Project Matters

HazardVision is not just a model-training exercise. It is a step toward a more practical public-safety awareness system that combines computer vision, decision logic, and structured incident analysis. The long-term goal is to evolve it into an intelligent safety platform that can reason over risky situations rather than only output raw object labels.

## Author

**Aditya Singh**

## License

This project is for educational and portfolio purposes. Check the licenses of any external datasets before redistribution or commercial use.
