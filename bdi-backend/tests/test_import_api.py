import csv
import sqlite3

from fastapi.testclient import TestClient

from app.database.connection import get_connection, initialize_database
from app.main import app
from scripts.import_data import import_csvs


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_import_and_historical_endpoint(tmp_path):
    features_path = tmp_path / "features.csv"
    labels_path = tmp_path / "labels.csv"
    database_path = tmp_path / "research.sqlite3"
    _write_csv(features_path, [
        {
            "month": "2024-01", "year": "2024", "district_code": "123", "district_name": "Test District",
            "rice_area_stack_grid_km2": "1.5", "s1_vv_db_rice_weighted_mean": "-10.5",
        }
    ])
    _write_csv(labels_path, [
        {
            "district_code": "123", "district_name": "Test District", "month": "2024-01-01",
            "precip_3m_mm": "99.2", "spi3": "-1.2", "spi3_class": "1",
        },
        {
            "district_code": "123", "district_name": "Test District", "month": "1981-01-01",
            "precip_3m_mm": "88.0", "spi3": "-0.5", "spi3_class": "0",
        },
    ])
    assert import_csvs(features_path, labels_path, database_path) == (1, 2)

    def override_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    app.dependency_overrides[get_connection] = override_connection
    try:
        with TestClient(app) as client:
            response = client.get("/api/v1/historical?district_code=123&from_month=2024-01")
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        record = body["records"][0]
        assert record["month"] == "2024-01"
        assert record["spi3"] == -1.2
        assert record["spi3_class"] == 1
        assert record["data"]["s1_vv_db_rice_weighted_mean"] == -10.5
        early_history = client.get("/api/v1/historical?district_code=123&from_month=1981-01&to_month=1981-01")
        assert early_history.status_code == 200
        assert early_history.json()["records"][0]["data"] == {}
    finally:
        app.dependency_overrides.pop(get_connection, None)


def test_historical_rejects_invalid_month():
    with TestClient(app) as client:
        response = client.get("/api/v1/historical?from_month=2024-13")
    assert response.status_code == 422


def test_model_performance_endpoint_exposes_validated_metrics():
    with TestClient(app) as client:
        response = client.get("/api/v1/performance")
    assert response.status_code == 200
    body = response.json()
    risk_metrics = body["risk_model"]["metrics"]
    assert len(risk_metrics["confusion_matrix"]) == 3
    assert risk_metrics["sample_count"] == sum(sum(row) for row in risk_metrics["confusion_matrix"])
    assert body["soil_moisture_model"]["metrics_by_year"]
    assert body["soil_moisture_model"]["serving_model"]
    assert len(body["soil_moisture_model"]["anomaly_by_year"]) == 3
    assert len(body["soil_moisture_model"]["anomaly_spatial_metrics"]) == 3
    assert body["soil_moisture_model"]["worst_temporal_districts"][0]["district_name"] == "Non Din Daeng"
    assert body["soil_moisture_model"]["temporal_residual_findings"]["absolute_error_over_0_05_count"] == 54
    soil_experiments = body["soil_moisture_model"]
    assert len(soil_experiments["spatial_feature_metrics"]) == 3
    assert len(soil_experiments["spatial_permutation_importance"]) == 8
    assert len(soil_experiments["bias_correction_metrics"]) == 6
    assert len(soil_experiments["training_residual_by_month"]) == 12
    assert len(soil_experiments["training_residual_by_moisture"]) == 3
    assert len(soil_experiments["training_residual_by_district"]) == 5
    risk_holdout = body["risk_model"]["temporal_holdout"]
    assert len(risk_holdout["metrics_by_year"]) == 3
    assert len(risk_holdout["class_recall_by_year"]) == 9
    high_class_2026 = next(
        row for row in risk_holdout["class_recall_by_year"]
        if row["year"] == "2026" and row["class_id"] == 2
    )
    assert high_class_2026["recall"] == 0.0
    assert high_class_2026["n"] == 12


def test_local_frontend_origins_are_allowed():
    with TestClient(app) as client:
        for origin in (
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "https://bdi-frontend-ajyo1jpmd-taeezx44s-projects.vercel.app",
        ):
            response = client.get("/api/v1/districts", headers={"Origin": origin})
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin


def test_prediction_rejects_unavailable_month(tmp_path):
    database_path = tmp_path / "empty.sqlite3"
    initialize_database(database_path)

    def override_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    app.dependency_overrides[get_connection] = override_connection
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/predictions",
                json={"district_code": "123", "month": "2026-11"},
            )
        assert response.status_code == 404
        assert "No stored satellite/climate features" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_connection, None)
