import argparse
import json
from datetime import datetime
from pathlib import Path

import ee


ROOT = Path(__file__).resolve().parents[2]
BOUNDARIES = ROOT / "01_boundaries" / "buriram_district_boundaries.geojson"
CHIRPS_COLLECTION = "UCSB-CHC/CHIRPS/V3/DAILY_RNL"


def month_count(start, end):
    start_date = datetime.strptime(start, "%Y-%m-%d")
    end_date = datetime.strptime(end, "%Y-%m-%d")
    if start_date.day != 1 or end_date.day != 1 or end_date <= start_date:
        raise ValueError("Start and end must be increasing first-of-month dates")
    return (end_date.year - start_date.year) * 12 + end_date.month - start_date.month


def load_district_features():
    with BOUNDARIES.open(encoding="utf-8") as source:
        data = json.load(source)
    features = []
    for feature in data["features"]:
        properties = feature["properties"]
        features.append(ee.Feature(
            ee.Geometry(feature["geometry"]),
            {
                "district_code": str(properties["shapeID"]),
                "district_name": str(properties["shapeName"]),
            },
        ))
    if len(features) != 23:
        raise ValueError(f"Expected 23 Buriram districts, found {len(features)}")
    return ee.FeatureCollection(features)


def main():
    parser = argparse.ArgumentParser(
        description="Export district-average 3-month CHIRPS precipitation for an auditable SPI-3 reference."
    )
    parser.add_argument("--project", required=True, help="Google Earth Engine Cloud project ID")
    parser.add_argument("--start", default="1981-01-01", help="First month to export (YYYY-MM-01)")
    parser.add_argument(
        "--end", default="2026-11-01", help="Exclusive end month; default stops after Oct 2026 CHIRPS coverage"
    )
    parser.add_argument("--drive-folder", default="buriram_spi3_reference")
    parser.add_argument("--description", default="buriram_chirps_3month_precip_1981_2026")
    args = parser.parse_args()

    count = month_count(args.start, args.end)
    if args.start < "1981-01-01":
        raise ValueError("CHIRPS v3 DAILY_RNL begins on 1981-01-01; start cannot be earlier")
    if args.end > "2026-11-01":
        raise ValueError("The checked CHIRPS v3 DAILY_RNL catalog ends on 2026-10-31; end cannot exceed 2026-11-01")
    ee.Initialize(project=args.project)
    districts = load_district_features()
    chirps = ee.ImageCollection(CHIRPS_COLLECTION).select("precipitation")
    start = ee.Date(args.start)

    def aggregate_month(offset):
        month_start = start.advance(ee.Number(offset), "month")
        month_end = month_start.advance(1, "month")
        window_start = month_start.advance(-2, "month")
        expected_days = month_end.difference(window_start, "day")
        window = chirps.filterDate(window_start, month_end)
        rainfall = window.sum().rename("precip_3m_mm")
        valid_days = window.count().rename("valid_days_3m")
        adequate = valid_days.gte(expected_days.multiply(0.9))
        valid_pixel = adequate.unmask(0).rename("valid_pixel")
        image = rainfall.updateMask(adequate).addBands(valid_pixel)
        means = image.reduceRegions(
            collection=districts,
            reducer=ee.Reducer.mean(),
            scale=5566,
            crs="EPSG:4326",
            tileScale=4,
        )

        def add_time(feature):
            return ee.Feature(feature).set({
                "month": month_start.format("YYYY-MM"),
                "year": month_start.get("year"),
                "expected_days_3m": expected_days,
                "chirps_image_count_3m": window.size(),
            })

        return means.map(add_time)

    offsets = ee.List.sequence(0, count - 1)
    monthly_features = ee.FeatureCollection(offsets.map(aggregate_month)).flatten()
    task = ee.batch.Export.table.toDrive(
        collection=monthly_features,
        description=args.description,
        folder=args.drive_folder,
        fileNamePrefix=args.description,
        fileFormat="CSV",
        selectors=[
            "district_code", "district_name", "month", "year",
            "precip_3m_mm", "valid_pixel", "expected_days_3m", "chirps_image_count_3m",
        ],
    )
    task.start()
    print(f"Submitted Earth Engine export: {task.status()['name']}")
    print(f"Months: {args.start} through (exclusive) {args.end}; districts: 23; expected rows: {count * 23}")
    print("Do not use the exported rainfall as an input predictor when SPI-3 derived from it is the target.")


if __name__ == "__main__":
    main()
