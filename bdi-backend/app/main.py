from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import districts, historical, performance, predictions, soil_moisture
from app.config import API_PREFIX, MODEL_PATH
from app.database.connection import initialize_database


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="Buriram Drought and Soil-Moisture Research API",
    version="0.1.0",
    description=(
        "Research API for historical district-month satellite/climate data and an experimental "
        "SPI-3 drought classifier. Model predictions are not operational drought warnings."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://bdi-frontend-b8js0js7b-taeezx44s-projects.vercel.app",
        "https://bdi-frontend.vercel.app",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(historical.router, prefix=API_PREFIX)
app.include_router(predictions.router, prefix=API_PREFIX)
app.include_router(districts.router, prefix=API_PREFIX)
app.include_router(performance.router, prefix=API_PREFIX)
app.include_router(soil_moisture.router, prefix=API_PREFIX)


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "model_artifact_available": MODEL_PATH.is_file()}
