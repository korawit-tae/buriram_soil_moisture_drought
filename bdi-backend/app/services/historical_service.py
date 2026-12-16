import sqlite3

from app.database.repositories import query_historical


def get_historical_records(
    connection: sqlite3.Connection,
    district_code: str | None,
    from_month: str | None,
    to_month: str | None,
    limit: int,
    offset: int,
):
    return query_historical(connection, district_code, from_month, to_month, limit, offset)
