import re
import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Query

from app.database.connection import get_connection
from app.schemas.historical import HistoricalRecord, HistoricalResponse
from app.services.historical_service import get_historical_records

router = APIRouter(prefix="/historical", tags=["historical"])
MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _validate_month(value: str | None, parameter_name: str) -> str | None:
    if value is not None and not MONTH_PATTERN.fullmatch(value):
        raise HTTPException(status_code=422, detail=f"{parameter_name} must use YYYY-MM format")
    return value


@router.get("", response_model=HistoricalResponse)
def read_historical(
    district_code: str | None = None,
    from_month: str | None = Query(default=None),
    to_month: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    connection: sqlite3.Connection = Depends(get_connection),
):
    from_month = _validate_month(from_month, "from_month")
    to_month = _validate_month(to_month, "to_month")
    if from_month and to_month and from_month > to_month:
        raise HTTPException(status_code=422, detail="from_month must be on or before to_month")
    total, records = get_historical_records(
        connection, district_code, from_month, to_month, limit, offset
    )
    return HistoricalResponse(
        district_code=district_code,
        from_month=from_month,
        to_month=to_month,
        total=total,
        limit=limit,
        offset=offset,
        records=[HistoricalRecord(**record) for record in records],
    )
