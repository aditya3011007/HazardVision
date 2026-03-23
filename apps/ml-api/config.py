from dataclasses import dataclass


@dataclass
class AgentConfig:
    detection_conf_threshold: float = 0.30

    critical_conf_threshold: float = 0.80
    review_conf_threshold: float = 0.40

    critical_classes: tuple[str, ...] = ("guns",)
    hazard_classes: tuple[str, ...] = ("guns", "knife")


CONFIG = AgentConfig()