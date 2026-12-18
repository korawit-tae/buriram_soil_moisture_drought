import argparse
import time
from collections import Counter
from pathlib import Path

import ee
import pandas as pd
import rasterio
from google.auth.transport.requests import AuthorizedSession


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "00_metadata" / "smap_export_tasks_2015_2020.csv"
DEFAULT_OUT_DIR = ROOT / "06_processed" / "smap_monthly_stacks"
EXPECTED_BANDS = (
    "sm_surface_mean",
    "sm_surface_median",
    "sm_rootzone_mean",
    "smap_valid_obs_count",
)


def refresh_task_statuses(csv_path):
    table = pd.read_csv(csv_path, dtype=str).fillna("")
    for column in ("error", "destination_uri"):
        if column not in table.columns:
            table[column] = ""
    states = Counter()
    for index, row in table.iterrows():
        if row["status"] == "SUCCEEDED" and row.get("destination_uri"):
            states["SUCCEEDED"] += 1
            continue
        operation = ee.data.getOperation(row["task_id"])
        state = operation.get("metadata", {}).get("state", "UNKNOWN")
        table.at[index, "status"] = state
        table.at[index, "error"] = operation.get("error", {}).get("message", "")
        destination = operation.get("metadata", {}).get("destinationUris", [])
        if destination:
            table.at[index, "destination_uri"] = destination[0]
        states[state] += 1
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return table, states


def find_drive_folder_id(session, folder_name):
    resp = session.get(
        "https://www.googleapis.com/drive/v3/files",
        params={
            "q": f"name = '{folder_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
            "fields": "files(id,name,createdTime)",
            "orderBy": "createdTime desc",
            "pageSize": 10,
        },
        timeout=30,
    )
    resp.raise_for_status()
    files = resp.json().get("files", [])
    return files[0]["id"] if files else None


def list_drive_tifs(session, folder_id):
    by_name = {}
    page_token = None
    while True:
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": "nextPageToken,files(id,name,size,createdTime)",
            "orderBy": "createdTime desc",
            "pageSize": 200,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = session.get("https://www.googleapis.com/drive/v3/files", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("files", []):
            if item["name"] not in by_name:
                by_name[item["name"]] = item
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return by_name


def validate_smap_tif(path):
    with rasterio.open(path) as raster:
        if raster.count != 4 or str(raster.crs) != "EPSG:4326" or raster.nodata != -9999:
            raise ValueError(
                f"Invalid schema in {path.name}: count={raster.count}, crs={raster.crs}, nodata={raster.nodata}"
            )
        if raster.width != 239 or raster.height != 370:
            raise ValueError(f"Unexpected dimensions in {path.name}: {raster.width}x{raster.height}")
        if tuple(raster.descriptions) != EXPECTED_BANDS:
            raise ValueError(f"Unexpected bands in {path.name}: {raster.descriptions}")


def main():
    parser = argparse.ArgumentParser(
        description="Wait for SMAP GEE export tasks and download/validate GeoTIFFs from Google Drive."
    )
    parser.add_argument("--project", required=True)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--wait", action="store_true", help="Poll Earth Engine until all tasks finish.")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    ee.Initialize(project=args.project)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    while True:
        table, states = refresh_task_statuses(args.csv)
        print("Task states:", dict(states), flush=True)
        failed = table.loc[table["status"] == "FAILED"]
        if not failed.empty:
            for _, row in failed.iterrows():
                print(f"FAILED {row['month']}: {row['error']}")
            raise RuntimeError(f"{len(failed)} GEE export tasks failed")
        pending = states.get("PENDING", 0) + states.get("RUNNING", 0) + states.get("UNKNOWN", 0)
        if pending == 0 or not args.wait:
            break
        time.sleep(args.poll_seconds)

    succeeded = table.loc[table["status"] == "SUCCEEDED"]
    if len(succeeded) < len(table):
        print(f"Downloaded/available only for {len(succeeded)}/{len(table)} succeeded tasks so far.")
        return

    session = AuthorizedSession(ee.data.get_persistent_credentials())
    folder_names = [f for f in table["drive_folder"].unique() if f]
    if len(folder_names) != 1:
        raise ValueError(f"Expected 1 Drive folder in task CSV, found {folder_names}")
    folder_id = find_drive_folder_id(session, folder_names[0])
    if not folder_id:
        raise RuntimeError(f"Drive folder {folder_names[0]!r} not found")

    drive_files = list_drive_tifs(session, folder_id)
    downloaded = 0
    for _, row in table.iterrows():
        filename = f"{row['description']}.tif"
        out_path = args.output_dir / filename
        if out_path.exists():
            validate_smap_tif(out_path)
            continue
        meta = drive_files.get(filename)
        if not meta:
            raise FileNotFoundError(f"Drive file {filename!r} not found in folder {folder_names[0]!r}")
        resp = session.get(
            f"https://www.googleapis.com/drive/v3/files/{meta['id']}",
            params={"alt": "media"},
            timeout=120,
        )
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        validate_smap_tif(out_path)
        downloaded += 1

    print(f"All {len(table)} SMAP GeoTIFFs validated in {args.output_dir} (newly downloaded: {downloaded}).")


if __name__ == "__main__":
    main()
