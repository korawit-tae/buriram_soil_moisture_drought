import json
import sqlite3
from typing import Any


def list_districts(connection: sqlite3.Connection) -> list[dict[str, str]]:
    rows = connection.execute(
        """
        SELECT district_code, district_name
        FROM district_month_features
        WHERE district_code != 'BOUNDARY_UNALLOCATED'
        GROUP BY district_code, district_name
        ORDER BY district_name COLLATE NOCASE
        """
    ).fetchall()
    return [dict(row) for row in rows]


def query_historical(
    connection: sqlite3.Connection,
    district_code: str | None,
    from_month: str | None,
    to_month: str | None,
    limit: int,
    offset: int,
) -> tuple[int, list[dict[str, Any]]]:
    conditions = ["l.district_code != 'BOUNDARY_UNALLOCATED'"]
    parameters: list[Any] = []
    if district_code:
        conditions.append("l.district_code = ?")
        parameters.append(district_code)
    if from_month:
        conditions.append("l.month >= ?")
        parameters.append(from_month)
    if to_month:
        conditions.append("l.month <= ?")
        parameters.append(to_month)
    where_sql = " AND ".join(conditions)
    total = connection.execute(
        f"SELECT COUNT(*) FROM district_month_labels l WHERE {where_sql}", parameters
    ).fetchone()[0]
    rows = connection.execute(
        f"""
        SELECT f.payload_json AS features_json, l.payload_json AS labels_json
        FROM district_month_labels l
        LEFT JOIN district_month_features f
          ON f.district_code = l.district_code AND f.month = l.month
        WHERE {where_sql}
        ORDER BY l.month, l.district_name COLLATE NOCASE
        LIMIT ? OFFSET ?
        """,
        [*parameters, limit, offset],
    ).fetchall()
    records = []
    for row in rows:
        labels = json.loads(row["labels_json"])
        features = json.loads(row["features_json"]) if row["features_json"] else {}
        records.append({
            "district_code": str(labels["district_code"]),
            "district_name": str(labels["district_name"]),
            "month": str(labels["month"]),
            "spi3": _to_optional_float(labels.get("spi3")),
            "spi3_class": _to_optional_int(labels.get("spi3_class")),
            "precip_3m_mm": _to_optional_float(labels.get("precip_3m_mm")),
            "data": features,
        })
    return int(total), records


def get_district_month_features(
    connection: sqlite3.Connection, district_code: str, month: str
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT payload_json FROM district_month_features
        WHERE district_code = ? AND month = ?
        """,
        (district_code, month),
    ).fetchone()
    return json.loads(row["payload_json"]) if row else None


def get_district_month_label(
    connection: sqlite3.Connection, district_code: str, month: str
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT payload_json FROM district_month_labels
        WHERE district_code = ? AND month = ?
        """,
        (district_code, month),
    ).fetchone()
    return json.loads(row["payload_json"]) if row else None


def query_district_features(
    connection: sqlite3.Connection, district_code: str, from_month: str, to_month: str
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT payload_json FROM district_month_features
        WHERE district_code = ? AND month >= ? AND month <= ?
        ORDER BY month
        """,
        (district_code, from_month, to_month),
    ).fetchall()
    return [json.loads(row["payload_json"]) for row in rows]


def _to_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_optional_int(value: Any) -> int | None:
    number = _to_optional_float(value)
    return int(number) if number is not None else None
