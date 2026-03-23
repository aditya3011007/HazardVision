from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from detector import WeaponDetector
from incident_agent import IncidentAgent
from config import CONFIG

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploads"
OUTPUT_DIR = APP_DIR / "outputs"
MODEL_PATH = Path("../../runs/detect/runs/merged_weapon_yolov8m/weights/best.pt").resolve()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="HazardVision ML API", version="0.2.0")

detector = None
incident_agent = None


@app.on_event("startup")
def startup_event():
    global detector, incident_agent
    detector = WeaponDetector(str(MODEL_PATH))
    incident_agent = IncidentAgent()


@app.get("/health")
def health():
    return {"status": "ok", "model_path": str(MODEL_PATH)}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    saved_path = UPLOAD_DIR / unique_name

    try:
        with saved_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        detections = detector.predict_image(
            str(saved_path),
            conf=CONFIG.detection_conf_threshold
        )

        incident = incident_agent.analyze(detections)

        annotated_image_path = detector.draw_and_save(
            image_path=str(saved_path),
            detections=detections,
            output_root=str(OUTPUT_DIR)
        )

        return JSONResponse(content={
            "filename": file.filename,
            "num_detections": len(detections),
            "detections": detections,
            "incident": incident,
            "annotated_image_path": annotated_image_path
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))