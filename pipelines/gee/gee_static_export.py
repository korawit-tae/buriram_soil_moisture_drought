import argparse
import json
from pathlib import Path

import ee


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--drive-folder", default="buriram_static_validated")
    parser.add_argument(
        "--boundary",
        default=str(Path(__file__).resolve().parents[2] / "01_boundaries" / "buriram_province_boundary.geojson"),
    )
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

    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    terrain = dem.addBands(slope).clip(geometry).unmask(-9999, False).toFloat()

    worldcover = (ee.Image("ESA/WorldCover/v200/2021").select("Map")
                  .clip(geometry).unmask(-9999, False).rename("worldcover_2021"))

    exports = [
        (terrain, "buriram_srtm_terrain", "buriram_srtm_terrain", 30),
        (worldcover, "buriram_worldcover_2021", "buriram_worldcover_2021", 30),
    ]

    for image, description, prefix, scale in exports:
        task = ee.batch.Export.image.toDrive(
            image=image,
            description=description,
            folder=args.drive_folder,
            fileNamePrefix=prefix,
            region=geometry,
            scale=scale,
            crs="EPSG:4326",
            maxPixels=1e13,
            fileFormat="GeoTIFF",
            formatOptions={"noData": -9999},
        )
        task.start()
        print(task.status()["name"], description)


if __name__ == "__main__":
    main()
