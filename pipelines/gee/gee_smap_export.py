import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import ee


SMAP_COLLECTION = "NASA/SMAP/SPL4SMGP/008"
SMAP_BANDS = ["sm_surface", "sm_rootzone"]
EXPORT_BANDS = [
    "sm_surface_mean",
    "sm_surface_median",
    "sm_rootzone_mean",
    "smap_valid_obs_count",
]


def masked_image(bands):
    return ee.Image.constant([0] * len(bands)).rename(bands).updateMask(ee.Image.constant(0))


def with_empty_image(collection, bands):
    return collection.merge(ee.ImageCollection([masked_image(bands)]))


def month_ranges(start, end):
    current = datetime.strptime(start, "%Y-%m-%d")
    stop = datetime.strptime(end, "%Y-%m-%d")
    while current < stop:
        next_month = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield current.strftime("%Y-%m-%d"), next_month.strftime("%Y-%m-%d")
        current = next_month


def load_buriram_geometry(boundary_path):
    with open(boundary_path, encoding="utf-8") as boundary_file:
        boundary_data = json.load(boundary_file)
    province_features = [
        feature for feature in boundary_data["features"]
        if feature.get("properties", {}).get("shapeISO") == "TH-31"
    ]
    if len(province_features) != 1:
        raise ValueError(f"Expected one Buriram province feature, found {len(province_features)}")
    return province_features[0]["geometry"]


def main():
    parser = argparse.ArgumentParser(
        description="Export monthly SMAP L4 surface and rootzone soil moisture for Buri Ram (TH-31)."
    )
    parser.add_argument("--project", required=True, help="Google Earth Engine Cloud project ID")
    # NASA/SMAP/SPL4SMGP/008 starts 2015-03-31, so 2015-04-01 is the first full calendar month.
    parser.add_argument("--start", default="2015-04-01")
    parser.add_argument("--end", default="2021-01-01")
    parser.add_argument("--drive-folder", default="buriram_smap_exports_2015_2020")
    parser.add_argument("--prefix", default="buriram_smap")
    parser.add_argument("--scale", type=int, default=500)
    parser.add_argument(
        "--boundary",
        default=str(Path(__file__).resolve().parents[2] / "01_boundaries" / "buriram_province_boundary.geojson"),
    )
    parser.add_argument(
        "--log",
        default=str(Path(__file__).resolve().parents[2] / "00_metadata" / "smap_export_tasks_2015_2020.csv"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate boundary and print planned monthly tasks without initializing Earth Engine.",
    )
    args = parser.parse_args()

    months = list(month_ranges(args.start, args.end))
    if not months:
        raise ValueError(f"Empty date range: start={args.start}, end={args.end}")

    raw_geometry = load_buriram_geometry(args.boundary)
    if args.dry_run:
        print(
            f"Dry run: {len(months)} monthly SMAP tasks "
            f"({months[0][0][:7]} to {months[-1][0][:7]}), "
            f"drive_folder={args.drive_folder}, prefix={args.prefix}, bands={EXPORT_BANDS}"
        )
        return

    ee.Initialize(project=args.project)
    geometry = ee.Geometry(raw_geometry)
    smap = ee.ImageCollection(SMAP_COLLECTION)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_rows = []

    for month_start, month_end in months:
        label = month_start[:7].replace("-", "")
        description = f"{args.prefix}_{label}"

        smap_col = smap.filterBounds(geometry).filterDate(month_start, month_end).select(SMAP_BANDS)
        smap_safe = with_empty_image(smap_col, SMAP_BANDS)
        smap_surface = smap_safe.select("sm_surface").mean().rename("sm_surface_mean")
        smap_surface_median = smap_safe.select("sm_surface").median().rename("sm_surface_median")
        smap_root = smap_safe.select("sm_rootzone").mean().rename("sm_rootzone_mean")
        smap_count = smap_safe.select("sm_surface").count().unmask(0).rename("smap_valid_obs_count")

        stack = (
            smap_surface.addBands([smap_surface_median, smap_root, smap_count])
            .clip(geometry)
            .unmask(-9999, False)
            .toFloat()
        )

        task = ee.batch.Export.image.toDrive(
            image=stack,
            description=description,
            folder=args.drive_folder,
            fileNamePrefix=description,
            region=geometry,
            scale=args.scale,
            crs="EPSG:4326",
            maxPixels=1e13,
            fileFormat="GeoTIFF",
            formatOptions={"noData": -9999},
        )
        task.start()
        task_id = task.status()["name"]
        log_rows.append({
            "month": month_start[:7],
            "task_id": task_id,
            "description": description,
            "status": "SUBMITTED",
            "drive_folder": args.drive_folder,
        })
        with log_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["month", "task_id", "description", "status", "drive_folder"],
            )
            writer.writeheader()
            writer.writerows(log_rows)
        print(task_id, label, flush=True)


if __name__ == "__main__":
    main()
