import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from app.config import DISTRICT_GEOJSON_PATH
from app.database.connection import get_connection
from app.services.district_service import get_district_geojson, get_district_list

router = APIRouter(prefix="/districts", tags=["districts"])


@router.get("")
def read_districts(connection: sqlite3.Connection = Depends(get_connection)):
    return {"districts": get_district_list(connection)}


@router.get("/geojson")
def read_district_boundaries():
    try:
        return get_district_geojson(DISTRICT_GEOJSON_PATH)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=500, detail=f"Cannot read district boundary data: {error}") from error
