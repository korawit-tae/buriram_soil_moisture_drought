import argparse
from datetime import datetime, timedelta

import ee


def month_range(start, end):
    current = datetime.strptime(start, "%Y-%m-%d")
    stop = datetime.strptime(end, "%Y-%m-%d")
    while current < stop:
        next_month = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield current.strftime("%Y-%m-%d"), next_month.strftime("%Y-%m-%d")
        current = next_month


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, help="Google Cloud project ID registered for Earth Engine")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-03-01")
    parser.add_argument("--drive-folder", default="buriram_test_exports")
    args = parser.parse_args()

    ee.Initialize(project=args.project)

    buriram = ee.Geometry.Rectangle([102.4355316, 14.1316643, 103.5054385, 15.7891645])

    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008")
    chirps = ee.ImageCollection("UCSB-CHC/CHIRPS/V3/DAILY_SAT")
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    s1 = ee.ImageCollection("COPERNICUS/S1_GRD")
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")

    def s1_median(start, end):
        collection = (s1.filterBounds(buriram)
                      .filterDate(start, end)
                      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                      .filter(ee.Filter.eq("instrumentMode", "IW"))
                      .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")))
        return collection.select(["VV", "VH"]).median().clip(buriram)

    def s2_median(start, end):
        collection = (s2.filterBounds(buriram).filterDate(start, end)
                      .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))
        def mask_clouds(image):
            scl = image.select("SCL")
            clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
            scaled = image.select(["B2", "B3", "B4", "B8", "B11", "B12"]).divide(10000)
            return scaled.updateMask(clear).copyProperties(image, ["system:time_start"])
        return collection.map(mask_clouds).median().clip(buriram)

    tasks = []
    for start, end in month_range(args.start, args.end):
        label = start[:7].replace("-", "")

        smap_month = smap.filterBounds(buriram).filterDate(start, end).select(["sm_surface", "sm_rootzone"]).mean().clip(buriram)
        rain_month = chirps.filterBounds(buriram).filterDate(start, end).select("precipitation").sum().clip(buriram)
        era_month = era5.filterBounds(buriram).filterDate(start, end).select("temperature_2m").mean().subtract(273.15).clip(buriram).rename("temperature_c")

        stack = (smap_month.addBands(rain_month.rename("rainfall_mm"))
                 .addBands(era_month)
                 .addBands(s1_median(start, end).rename(["s1_vv", "s1_vh"]))
                 .addBands(s2_median(start, end)).toFloat())

        tasks.append(ee.batch.Export.image.toDrive(
            image=stack,
            description=f"buriram_test_{label}",
            folder=args.drive_folder,
            fileNamePrefix=f"buriram_test_{label}",
            region=buriram,
            scale=500,
            crs="EPSG:4326",
            maxPixels=1e13,
        ))

    for task in tasks:
        task.start()
        print(task.status()["name"], "started")


if __name__ == "__main__":
    main()
