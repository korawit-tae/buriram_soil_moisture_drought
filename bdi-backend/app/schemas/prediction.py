from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    district_code: str = Field(min_length=1, max_length=64)
    month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class ClassProbability(BaseModel):
    class_id: int = Field(ge=0, le=2)
    risk_level: str
    description: str
    probability: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    district_code: str
    district_name: str
    month: str
    risk_level: str
    risk_class: int = Field(ge=0, le=2)
    class_probabilities: list[ClassProbability]
    probabilities_calibrated: bool
    target_definition: str
    model_name: str
    model_version: str
    feature_period: str
    input_features: dict[str, float | None]
    reference_data: dict[str, float | int | None]
    limitations: list[str]

    @field_validator("month")
    @classmethod
    def validate_month(cls, value: str) -> str:
        try:
            parsed = datetime.strptime(value, "%Y-%m")
        except ValueError as error:
            raise ValueError("month must be a valid YYYY-MM date") from error
        if parsed.year < 1981:
            raise ValueError("month must be in the available SPI baseline period (1981 or later)")
        return value
