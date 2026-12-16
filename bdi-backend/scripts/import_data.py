import argparse
import csv
import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import DATABASE_PATH, PROJECT_DIR
from app.database.connection import connect, initialize_database

DEFAULT_FEATURES = PROJECT_DIR / "06_processed" / "district_month_rice_weighted.csv"
DEFAULT_LABELS = PROJECT_DIR / "09_results" / "spi3_drought_classification" / "spi3_district_month_labels.csv"
KEY_FIELDS = {"district_code", "district_name", "month"}


def _normalize_month(value: str) -> str:
    text = value.strip()
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])(?:-(0[1-9]|[12]\d|3[01]))?", text):
        raise ValueError(f"Invalid month value: {value!r}; expected YYYY-MM or YYYY-MM-DD")
    try:
        datetime.strptime(text, "%Y-%m-%d" if len(text) == 10 else "%Y-%m")
    except ValueError as error:
        raise ValueError(f"Invalid month value: {value!r}; expected a real calendar date") from error
    return text[:7]


def _parse_value(value: str) -> Any:
    text = value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if not math.isfinite(number):
        return None
    if number.is_integer():
        return int(number)
    return number


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Source CSV does not exist: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or [])
        missing = KEY_FIELDS.difference(fields)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            row = {key: _parse_value(value or "") for key, value in raw.items() if key}
            row["district_code"] = str(raw["district_code"]).strip()
            row["district_name"] = str(raw["district_name"]).strip()
            row["month"] = _normalize_month(str(raw["month"]))
            key = row["district_code"], row["month"]
            if not row["district_code"] or not row["district_name"]:
                raise ValueError(f"Empty district code/name in {path}, line {line_number}")
            if key in seen:
                raise ValueError(f"Duplicate district-month key {key} in {path}, line {line_number}")
            seen.add(key)
            rows.append(row)
    return rows


def import_csvs(features_path: Path, labels_path: Path, database_path: Path = DATABASE_PATH) -> tuple[int, int]:
    features = _read_rows(features_path)
    labels = _read_rows(labels_path)
    initialize_database(database_path)
    connection = connect(database_path)
    try:
        with connection:
            for table, rows in (("district_month_features", features), ("district_month_labels", labels)):
                connection.execute(f"DELETE FROM {table}")
                connection.executemany(
                    f"INSERT INTO {table} (district_code, month, district_name, payload_json) VALUES (?, ?, ?, ?)",
                    [
                        (
                            str(row["district_code"]),
                            str(row["month"]),
                            str(row["district_name"]),
                            json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                        )
                        for row in rows
                    ],
                )
    finally:
        connection.close()
    return len(features), len(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replace stored district-month features and SPI-3 reference labels from CSV exports")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    feature_count, label_count = import_csvs(args.features, args.labels, args.database)
    print(f"Imported {feature_count} feature rows and {label_count} SPI-3 label rows into {args.database}")


if __name__ == "__main__":
    main()
