from typing import Dict, List, Any

from config import CONFIG


class IncidentAgent:
    def analyze(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not detections:
            return {
                "status": "ignore",
                "severity": "none",
                "reasoning": [
                    "No hazardous objects detected"
                ],
            }

        hazard_detections = [
            d for d in detections
            if d["class_name"] in CONFIG.hazard_classes
        ]

        if not hazard_detections:
            return {
                "status": "ignore",
                "severity": "none",
                "reasoning": [
                    "No configured hazard classes detected"
                ],
            }

        highest_conf = max(d["confidence"] for d in hazard_detections)
        detected_classes = sorted(set(d["class_name"] for d in hazard_detections))
        reasoning = [
            f"{len(hazard_detections)} hazardous object(s) detected",
            f"Detected classes: {', '.join(detected_classes)}",
            f"Highest confidence: {highest_conf:.2f}"
        ]

        has_critical_class = any(
            d["class_name"] in CONFIG.critical_classes for d in hazard_detections
        )

        if has_critical_class and highest_conf >= CONFIG.critical_conf_threshold:
            reasoning.append("Critical class detected with high confidence")
            return {
                "status": "critical",
                "severity": "high",
                "reasoning": reasoning,
            }

        if highest_conf >= CONFIG.review_conf_threshold:
            reasoning.append("Hazard detected with moderate confidence; review recommended")
            return {
                "status": "needs_review",
                "severity": "medium",
                "reasoning": reasoning,
            }

        reasoning.append("Detection confidence is low; monitor but do not escalate")
        return {
            "status": "monitor",
            "severity": "low",
            "reasoning": reasoning,
        }