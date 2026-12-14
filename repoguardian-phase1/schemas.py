from typing import Literal, List
from pydantic import BaseModel, Field, field_validator


class IngestRequest(BaseModel):
    service_name: str = Field(..., min_length=2)
    file_path: str = Field(..., min_length=1)
    content_type: Literal["python", "log"] = "python"
    content: str = Field(..., min_length=10)

    
class IncidentRequest(BaseModel):
    service_name: str = Field(..., min_length=2, example="payment-worker")
    error_log: str = Field(..., min_length=10, example="psycopg2.OperationalError: connection pool exhausted")


class IncidentAnalysis(BaseModel):
    severity: Literal["P1", "P2", "P3"] = Field(
        ...,
        description="P1 = outage/critical, P2 = degraded service, P3 = minor warning"
    )
    root_cause: str = Field(
        ...,
        description="Clear technical explanation of why the error happened"
    )
    affected_components: List[str] = Field(
        ...,
        description="List of services, databases, or modules impacted"
    )
    suggested_fix: str = Field(
        ...,
        description="Concrete, actionable engineering fix"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0"
    )

    @field_validator("root_cause")
    @classmethod
    def root_cause_must_be_detailed(cls, v: str) -> str:
        if len(v.strip().split()) < 4:
            raise ValueError("root_cause must be a meaningful explanation, not a 1-2 word label")
        return v.strip()
