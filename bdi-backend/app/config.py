import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = Path(os.getenv("BDI_DATA_DIR", str(BACKEND_DIR / "data"))).resolve()
DATABASE_PATH = Path(os.getenv("BDI_DATABASE_PATH", str(DATA_DIR / "bdi.sqlite3"))).resolve()
MODEL_PATH = Path(os.getenv("BDI_MODEL_PATH", str(BACKEND_DIR / "app" / "models" / "drought_classifier.joblib"))).resolve()
DISTRICT_GEOJSON_PATH = Path(
    os.getenv("BDI_DISTRICT_GEOJSON", str(PROJECT_DIR / "01_boundaries" / "buriram_district_boundaries.geojson"))
).resolve()
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "BDI_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,https://bdi-frontend-b8js0js7b-taeezx44s-projects.vercel.app"
    ).split(",")
    if origin.strip()
]
CORS_ORIGIN_REGEX = os.getenv(
    "BDI_CORS_ORIGIN_REGEX", r"^https://[a-zA-Z0-9.-]+\.vercel\.app$"
).strip() or None
API_PREFIX = "/api/v1"
