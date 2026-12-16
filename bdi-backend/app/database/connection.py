import sqlite3
from collections.abc import Iterator
from contextlib import closing

from app.config import DATABASE_PATH


def connect(database_path=DATABASE_PATH) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=30, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def get_connection() -> Iterator[sqlite3.Connection]:
    connection = connect()
    try:
        yield connection
    finally:
        connection.close()


def initialize_database(database_path=DATABASE_PATH) -> None:
    with closing(connect(database_path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS district_month_features (
                district_code TEXT NOT NULL,
                month TEXT NOT NULL,
                district_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (district_code, month)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS district_month_labels (
                district_code TEXT NOT NULL,
                month TEXT NOT NULL,
                district_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (district_code, month)
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_features_month ON district_month_features(month)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_labels_month ON district_month_labels(month)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_features_district_month ON district_month_features(district_code, month)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_labels_district_month ON district_month_labels(district_code, month)"
        )
