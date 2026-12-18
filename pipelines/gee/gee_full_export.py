import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import ee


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2027-01-01")
    parser.add_argument("--drive-folder", default="buriram_validated_exports_2021_2026")
    parser.add_argument("--scale", type=int, default=500)
    parser.add_argument(
        "--boundary",
        default=str(Path(__file__).resolve().parents[2] / "01_boundaries" / "buriram_province_boundary.geojson"),
    )
    parser.add_argument("--log", default=str(Path(__file__).resolve().parents[2] / "00_metadata" / "validated_export_tasks.csv"))
    args = parser.parse_args()

    ee.Initialize(project=args.project)

    with open(args.boundary, encoding="utf-8") as boundary_file:
        boundary_data = json.load(boundary_file)
    province_features = [
        feature for feature in boundary_data["features"]
        if feature.get("properties", {}).get("shapeISO") == "TH-31"
    ]
    if len(province_features) != 1:
        raise ValueError(f"Expected one Buriram province feature, found {len(province_features)}")
    geometry = ee.Geometry(province_features[0]["geometry"])

    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008")
    s1 = ee.ImageCollection("COPERNICUS/S1_GRD")
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    chirps = ee.ImageCollection("UCSB-CHC/CHIRPS/V3/DAILY_SAT")
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")

    tasks = []
    log_rows = []

    for month_start, month_end in month_ranges(args.start, args.end):
        label = month_start[:7].replace("-", "")

        smap_col = smap.filterBounds(geometry).filterDate(month_start, month_end).select(["sm_surface", "sm_rootzone"])
        smap_safe = with_empty_image(smap_col, ["sm_surface", "sm_rootzone"])
        smap_surface = smap_safe.select("sm_surface").mean().rename("sm_surface_mean")
        smap_surface_median = smap_safe.select("sm_surface").median().rename("sm_surface_median")
        smap_root = smap_safe.select("sm_rootzone").mean().rename("sm_rootzone_mean")
        smap_count = smap_safe.select("sm_surface").count().unmask(0).rename("smap_valid_obs_count")

        s1_col = (s1.filterBounds(geometry).filterDate(month_start, month_end)
                  .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                  .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                  .filter(ee.Filter.eq("instrumentMode", "IW"))
                  .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
                  .select(["VV", "VH"]))
        s1_safe = with_empty_image(s1_col, ["VV", "VH"])
        s1_vv = s1_safe.select("VV").median().rename("s1_vv_db")
        s1_vh = s1_safe.select("VH").median().rename("s1_vh_db")
        s1_diff = s1_vv.subtract(s1_vh).rename("s1_vv_minus_vh_db")
        s1_ratio = ee.Image(10).pow(s1_diff.divide(10)).rename("s1_vv_vh_linear_ratio")
        s1_scene_count = ee.Image.constant(s1_col.size()).rename("s1_scene_count")

        s2_col = (s2.filterBounds(geometry).filterDate(month_start, month_end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))

        def mask_s2(image):
            scl = image.select("SCL")
            clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
            scaled = image.select(["B2", "B3", "B4", "B8", "B11", "B12"]).divide(10000)
            return scaled.updateMask(clear).copyProperties(image, ["system:time_start"])

        s2_masked = s2_col.map(mask_s2)
        s2_safe = with_empty_image(s2_masked, ["B2", "B3", "B4", "B8", "B11", "B12"])
        s2_bands = s2_safe.median().rename(["b2", "b3", "b4", "b8", "b11", "b12"])
        b2 = s2_bands.select("b2")
        b3 = s2_bands.select("b3")
        b4 = s2_bands.select("b4")
        b8 = s2_bands.select("b8")
        b11 = s2_bands.select("b11")
        b12 = s2_bands.select("b12")
        ndvi_denominator = b8.add(b4)
        ndmi_denominator = b8.add(b11)
        evi_denominator = b8.add(b4.multiply(6)).subtract(b2.multiply(7.5)).add(1)
        ndvi = b8.subtract(b4).divide(ndvi_denominator).updateMask(ndvi_denominator.neq(0)).rename("ndvi")
        ndmi = b8.subtract(b11).divide(ndmi_denominator).updateMask(ndmi_denominator.neq(0)).rename("ndmi")
        evi = b8.subtract(b4).multiply(2.5).divide(evi_denominator).updateMask(evi_denominator.neq(0)).rename("evi")
        lswi = b8.subtract(b11).divide(ndmi_denominator).updateMask(ndmi_denominator.neq(0)).rename("lswi")
        s2_count = s2_safe.select("B8").count().unmask(0).rename("s2_valid_obs_count")
        s2_scene_count = ee.Image.constant(s2_col.size()).rename("s2_scene_count")

        rain_col = chirps.filterBounds(geometry).filterDate(month_start, month_end).select("precipitation")
        rain_safe = with_empty_image(rain_col, ["precipitation"])
        rain_month = rain_safe.sum().rename("rainfall_mm")
        rain_day_count = rain_safe.count().unmask(0).rename("chirps_valid_day_count")
        end_dt = datetime.strptime(month_end, "%Y-%m-%d")

        def rainfall_window(days):
            start_dt = end_dt - timedelta(days=days)
            rain_window = (chirps.filterBounds(geometry)
                           .filterDate(start_dt.strftime("%Y-%m-%d"), month_end)
                           .select("precipitation"))
            rain_window_safe = with_empty_image(rain_window, ["precipitation"])
            rainfall_total = rain_window_safe.sum().rename(f"rainfall_{days}d_mm")
            valid_days = rain_window_safe.count().unmask(0).rename(f"chirps_valid_days_{days}d")
            return rainfall_total.addBands(valid_days)

        era_bands = ["temperature_2m", "temperature_2m_max", "soil_temperature_level_1",
                     "potential_evaporation_sum", "total_evaporation_sum"]
        era_col = era5.filterBounds(geometry).filterDate(month_start, month_end).select(era_bands)
        era_safe = with_empty_image(era_col, era_bands)
        temperature_mean = era_safe.select("temperature_2m").mean().subtract(273.15).rename("temperature_c_mean")
        temperature_max = era_safe.select("temperature_2m_max").max().subtract(273.15).rename("temperature_c_max")
        soil_temperature = era_safe.select("soil_temperature_level_1").mean().subtract(273.15).rename("soil_temperature_c_level1")
        potential_evap = era_safe.select("potential_evaporation_sum").sum().multiply(-1000).rename("potential_evaporation_mm")
        total_evap = era_safe.select("total_evaporation_sum").sum().multiply(-1000).rename("total_evaporation_mm")
        era_day_count = era_safe.select("temperature_2m").count().unmask(0).rename("era5_valid_day_count")

        stack = (smap_surface.addBands([smap_surface_median, smap_root, smap_count,
                                        s1_vv, s1_vh, s1_ratio, s1_diff, s1_scene_count,
                                        s2_bands, ndvi, ndmi, evi, lswi, s2_count, s2_scene_count,
                                        rain_month, rain_day_count,
                                        rainfall_window(30), rainfall_window(60), rainfall_window(90),
                                        temperature_mean, temperature_max, soil_temperature,
                                        potential_evap, total_evap, era_day_count])
                 .clip(geometry).unmask(-9999, False).toFloat())

        task = ee.batch.Export.image.toDrive(
            image=stack,
            description=f"buriram_validated_{label}",
            folder=args.drive_folder,
            fileNamePrefix=f"buriram_validated_{label}",
            region=geometry,
            scale=args.scale,
            crs="EPSG:4326",
            maxPixels=1e13,
            fileFormat="GeoTIFF",
            formatOptions={"noData": -9999},
        )
        task.start()
        tasks.append(task)
        log_rows.append({
            "month": month_start[:7],
            "task_id": task.status()["name"],
            "description": f"buriram_validated_{label}",
            "status": "SUBMITTED",
            "drive_folder": args.drive_folder,
        })
        with open(args.log, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["month", "task_id", "description", "status", "drive_folder"])
            writer.writeheader()
            writer.writerows(log_rows)
        print(task.status()["name"], label, flush=True)


if __name__ == "__main__":
    main()
