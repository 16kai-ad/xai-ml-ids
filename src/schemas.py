from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class IncomingEvent(BaseModel):
    event_id: str = Field(..., description="Unique event identifier from the log collector")
    source_type: Literal["linux", "windows", "network"] = Field(
        ..., description="Telemetry source type: linux, windows, or network"
    )
    raw_log: Optional[str] = Field(
        default="", description="Raw log message string (for linux or windows sources)"
    )
    fields: Dict[str, Any] = Field(
        default_factory=dict,
        description="Structured event attributes (flow metrics for network or EventID/Image/CommandLine for windows)",
    )


class FactorItem(BaseModel):
    feature: str
    impact: float


class PredictionResponse(BaseModel):
    event_id: str
    source_type: str
    is_attack: bool
    confidence: float
    attack_type: str
    severity: Literal["info", "low", "medium", "high", "critical"]
    highlights: List[str] = Field(default_factory=list)
    factors: List[FactorItem] = Field(default_factory=list)
    cached: bool = False
