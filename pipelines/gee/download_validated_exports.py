import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import rasterio
from google.auth.transport.requests import AuthorizedSession


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "00_metadata" / "validated_export_tasks_2015_2020.csv"
DEFAULT_OUT_DIR = ROOT / "06_processed" / "monthly_stacks"
QA_PATH = ROOT / "06_processed" / "monthly_stack_band_qa.csv"
COVERAGE_PATH = ROOT / "06_processed" / "monthly_stack_coverage.csv"
REFERENCE_STACK = DEFAULT_OUT_DIR / "buriram_validated_202101.tif"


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


def find_drive_folder_ids(session, folder_name, table):
    folder_ids = []
    seen = set()
    for uri in table.get("destination_uri", []):
        if "#folders/" in str(uri):
            fid = str(uri).rsplit("#folders/", 1)[-1].strip()
            if fid and fid not in seen:
                seen.add(fid)
                folder_ids.append(fid)

    resp = session.get(
        "https://www.googleapis.com/drive/v3/files",
        params={
            "q": f"name = '{folder_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
            "fields": "files(id,name,createdTime)",
            "orderBy": "createdTime desc",
            "pageSize": 20,
        },
        timeout=30,
    )
    resp.raise_for_status()
    for item in resp.json().get("files", []):
        if item["id"] not in seen:
            seen.add(item["id"])
            folder_ids.append(item["id"])
    return folder_ids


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


def load_reference_schema():
    with rasterio.open(REFERENCE_STACK) as ref:
        return {
            "count": ref.count,
            "crs": str(ref.crs),
            "width": ref.width,
            "height": ref.height,
            "nodata": ref.nodata,
            "descriptions": tuple(ref.descriptions),
        }


def validate_full_tif(path, ref_schema):
    with rasterio.open(path) as raster:
        if (
            raster.count != ref_schema["count"]
            or str(raster.crs) != ref_schema["crs"]
            or raster.width != ref_schema["width"]
            or raster.height != ref_schema["height"]
            or raster.nodata != ref_schema["nodata"]
            or tuple(raster.descriptions) != ref_schema["descriptions"]
        ):
            raise ValueError(f"Schema mismatch in {path.name}")


def rebuild_qa_tables(stack_dir):
    stack_paths = sorted(stack_dir.glob("buriram_validated_*.tif"))
    qa_rows = []
    coverage_rows = []
    for stack_path in stack_paths:
        ym = stack_path.stem.rsplit("_", 1)[-1]
        month_label = f"{ym[:4]}-{ym[4:]}"
        with rasterio.open(stack_path) as raster:
            data = raster.read(masked=True)
            total_pixels = raster.width * raster.height
            band_stats = {}
            for idx, var_name in enumerate(raster.descriptions, start=1):
                band = data[idx - 1]
                raw = band.data
                valid_mask = (~band.mask) & np.isfinite(raw)
                valid_count = int(valid_mask.sum())
                nodata_count = int(total_pixels - valid_count)
                nonfinite_count = int((~np.isfinite(raw)).sum())
                if valid_count > 0:
                    vals = raw[valid_mask].astype("float64")
                    vmin = float(vals.min())
                    vmax = float(vals.max())
                    vmean = float(vals.mean())
                else:
                    vmin = ""
                    vmax = ""
                    vmean = ""
                qa_rows.append({
                    "month": month_label,
                    "file": stack_path.name,
                    "band": idx,
                    "variable": var_name,
                    "valid_pixels": valid_count,
                    "nodata_pixels": nodata_count,
                    "nonfinite_pixels": nonfinite_count,
                    "valid_fraction": valid_count / total_pixels,
                    "minimum": vmin,
                    "maximum": vmax,
                    "mean": vmean,
                })
                band_stats[var_name] = (valid_count, vmin, vmax, vmean)

        coverage_rows.append({
            "month": month_label,
            "file": stack_path.name,
            "bytes": stack_path.stat().st_size,
            "smap_valid_pixels": band_stats["sm_surface_mean"][0],
            "smap_obs_max": band_stats["smap_valid_obs_count"][2],
            "s1_valid_pixels": band_stats["s1_vv_db"][0],
            "s1_scene_count_max": band_stats["s1_scene_count"][2],
            "s2_valid_pixels": band_stats["ndvi"][0],
            "s2_obs_max": band_stats["s2_valid_obs_count"][2],
            "s2_scene_count_max": band_stats["s2_scene_count"][2],
            "chirps_valid_pixels": band_stats["rainfall_mm"][0],
            "chirps_days_max": band_stats["chirps_valid_day_count"][2],
            "era5_valid_pixels": band_stats["temperature_c_mean"][0],
            "era5_days_max": band_stats["era5_valid_day_count"][2],
        })

    with QA_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(qa_rows[0]))
        writer.writeheader()
        writer.writerows(qa_rows)

    with COVERAGE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)

    print(f"Rebuilt {QA_PATH.name} ({len(qa_rows)} rows) and {COVERAGE_PATH.name} ({len(coverage_rows)} months).")


def main():
    parser = argparse.ArgumentParser(
        description="Wait for 35-band GEE export tasks, download GeoTIFFs, validate schema, and rebuild QA CSVs."
    )
    parser.add_argument("--project", required=True)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--qa-only", action="store_true")
    args = parser.parse_args()

    if args.qa_only:
        rebuild_qa_tables(args.output_dir)
        return

    ref_schema = load_reference_schema()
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
        print(f"Only {len(succeeded)}/{len(table)} tasks succeeded so far.")
        return

    session = AuthorizedSession(ee.data.get_persistent_credentials())
    folder_names = [f for f in table["drive_folder"].unique() if f]
    if len(folder_names) != 1:
        raise ValueError(f"Expected 1 Drive folder, found {folder_names}")
    folder_ids = find_drive_folder_ids(session, folder_names[0], table)
    if not folder_ids:
        raise RuntimeError(f"Drive folder {folder_names[0]!r} not found")

    drive_files = {}
    for fid in folder_ids:
        for name, item in list_drive_tifs(session, fid).items():
            if name not in drive_files:
                drive_files[name] = item
    downloaded = 0
    for _, row in table.iterrows():
        filename = f"{row['description']}.tif"
        out_path = args.output_dir / filename
        if out_path.exists():
            validate_full_tif(out_path, ref_schema)
            continue
        meta = drive_files.get(filename)
        if not meta:
            raise FileNotFoundError(f"Drive file {filename!r} not found in folder {folder_names[0]!r}")
        resp = session.get(
            f"https://www.googleapis.com/drive/v3/files/{meta['id']}",
            params={"alt": "media"},
            timeout=180,
        )
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        validate_full_tif(out_path, ref_schema)
        downloaded += 1
        if downloaded % 10 == 0:
            print(f"Downloaded & validated {downloaded} new files...", flush=True)

    print(f"All {len(table)} validated stacks ready in {args.output_dir} (newly downloaded: {downloaded}).")
    rebuild_qa_tables(args.output_dir)


if __name__ == "__main__":
    main()
