from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HistoricalRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    district_code: str
    district_name: str
    month: str
    spi3: float | None = None
    spi3_class: int | None = None
    precip_3m_mm: float | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class HistoricalResponse(BaseModel):
    district_code: str | None
    from_month: str | None
    to_month: str | None
    total: int
    limit: int
    offset: int
    records: list[HistoricalRecord]
