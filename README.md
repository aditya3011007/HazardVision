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
