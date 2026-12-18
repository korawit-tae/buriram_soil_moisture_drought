import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import ee


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument(
        "--csv",
        default=str(Path(__file__).resolve().parents[2] / "00_metadata" / "validated_export_tasks.csv"),
    )
    args = parser.parse_args()

    ee.Initialize(project=args.project)
    table = pd.read_csv(args.csv, dtype=str).fillna("")
    for column in ("error", "destination_uri"):
        if column not in table.columns:
            table[column] = ""
    states = Counter()
    errors = []

    for index, row in table.iterrows():
        operation = ee.data.getOperation(row["task_id"])
        state = operation.get("metadata", {}).get("state", "UNKNOWN")
        table.at[index, "status"] = state
        table.at[index, "error"] = operation.get("error", {}).get("message", "")
        destination = operation.get("metadata", {}).get("destinationUris", [])
        if destination:
            table.at[index, "destination_uri"] = destination[0]
        states[state] += 1
        if state == "FAILED":
            errors.append((row["month"], table.at[index, "error"]))

    table.to_csv(args.csv, index=False, encoding="utf-8-sig")
    print(dict(states))
    for month, message in errors:
        print(f"FAILED {month}: {message}")


if __name__ == "__main__":
    main()
