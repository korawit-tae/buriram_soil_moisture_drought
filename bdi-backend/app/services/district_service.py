import json
from pathlib import Path

from app.config import DISTRICT_GEOJSON_PATH
from app.database.repositories import list_districts


def get_district_list(connection):
    return list_districts(connection)


def get_district_geojson(path: Path = DISTRICT_GEOJSON_PATH) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"District GeoJSON does not exist: {path}")
    with path.open(encoding="utf-8") as source:
        geojson = json.load(source)
    if geojson.get("type") != "FeatureCollection":
        raise ValueError("District boundary file is not a GeoJSON FeatureCollection")
    return geojson
