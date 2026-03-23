from pydantic import BaseModel
from typing import List


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: List[float]


class IncidentSummary(BaseModel):
    status: str
    severity: str
    reasoning: List[str]


class PredictImageResponse(BaseModel):
    filename: str
    num_detections: int
    detections: List[Detection]
    incident: IncidentSummary
    annotated_image_path: str