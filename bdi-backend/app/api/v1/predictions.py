import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from app.config import MODEL_PATH
from app.database.connection import get_connection
from app.database.repositories import get_district_month_features, get_district_month_label
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.prediction_service import predict_district_month

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("", response_model=PredictionResponse)
def create_prediction(
    request: PredictionRequest,
    connection: sqlite3.Connection = Depends(get_connection),
):
    row = get_district_month_features(connection, request.district_code, request.month)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail="No stored satellite/climate features exist for this district and month; this API does not forecast future months.",
        )
    label = get_district_month_label(connection, request.district_code, request.month)
    try:
        result = predict_district_month(row, label, MODEL_PATH)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=f"Experimental classifier is not packaged: {error}") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return PredictionResponse(**result)
