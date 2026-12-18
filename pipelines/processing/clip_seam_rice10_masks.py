import argparse
import csv
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Geod
from rasterio.features import rasterize
from rasterio.mask import mask as rasterio_mask
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[2]
RICE_DIR = ROOT / "02_rice_mask"
SOURCE_DIR = RICE_DIR / "source"
BOUNDARY_DIR = ROOT / "01_boundaries"
MANIFEST_PATH = RICE_DIR / "seam_rice10_download_manifest.csv"
INVENTORY_PATH = RICE_DIR / "rice_mask_inventory.csv"
DISTRICT_AREA_PATH = RICE_DIR / "rice_area_by_district.csv"

SEAM_DOI = "https://doi.org/10.57760/sciencedb.015nt"
SEAM_DOI_SHORT = "10.57760/sciencedb.015nt"
SEAM_LICENSE = "CC-BY-4.0"
DEFAULT_YEARS = list(range(2015, 2021))
ALL_YEARS = list(range(2015, 2025))
UNALLOCATED_CODE = "BOUNDARY_UNALLOCATED"


def load_province_geometry():
    province = gpd.read_file(BOUNDARY_DIR / "buriram_province_boundary.geojson")
    selected = province.loc[province["shapeISO"] == "TH-31", "geometry"]
    if len(selected) != 1:
        raise ValueError(f"Expected one TH-31 province polygon, found {len(selected)}")
    return province.crs, selected.iloc[0]


def load_district_zones(province_crs, province_geom, out_shape, transform):
    districts = gpd.read_file(BOUNDARY_DIR / "buriram_district_boundaries.geojson")
    if districts.crs != province_crs:
        raise ValueError(f"CRS mismatch between province ({province_crs}) and districts ({districts.crs})")
    districts = districts.copy()
    districts["geometry"] = districts.geometry.intersection(province_geom)
    districts = districts[~districts.geometry.is_empty].sort_values("shapeName").reset_index(drop=True)
    if len(districts) != 23:
        raise ValueError(f"Expected 23 non-empty district polygons, found {len(districts)}")

    district_union = unary_union(districts.geometry.tolist())
    unallocated = province_geom.difference(district_union)
    geometries = [unallocated] + districts.geometry.tolist()

    zone_ids = rasterize(
        ((geom, idx + 1) for idx, geom in enumerate(geometries)),
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    zones = [(1, UNALLOCATED_CODE, "Province pixels outside district polygon coverage")]
    for idx, district in districts.iterrows():
        zones.append((idx + 2, str(district["shapeID"]), str(district["shapeName"])))
    return zone_ids, zones


def geodesic_row_areas(height, transform):
    geod = Geod(ellps="WGS84")
    areas = np.empty(height, dtype="float64")
    x0 = transform.c
    x1 = x0 + transform.a
    for row in range(height):
        y1 = transform.f + row * transform.e
        y0 = y1 + transform.e
        areas[row] = abs(geod.polygon_area_perimeter([x0, x1, x1, x0], [y1, y1, y0, y0])[0])
    return areas[:, None]


def resolve_scidb_files():
    """Resolve ScienceDB download URLs for SEAM-Rice10 Thailand rasters via DOI redirect + filetree API."""
    doi_req = urllib.request.Request(SEAM_DOI, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(doi_req, timeout=30) as resp:
        landing_url = resp.geturl()
    match = re.search(r"dataSetId=([a-zA-Z0-9]+)", landing_url)
    if not match:
        raise RuntimeError(f"Could not extract ScienceDB dataSetId from {landing_url}")
    dataset_id = match.group(1)

    api_url = f"https://www.scidb.cn/api/gin-sdb-filetree/getAllUrl?dataSetId={dataset_id}&version=V1"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        lines = resp.read().decode("utf-8").splitlines()

    discovered = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parsed = urllib.parse.urlparse(line)
        params = urllib.parse.parse_qs(parsed.query)
        file_id = params.get("fileId", [None])[0]
        file_name = params.get("fileName", [""])[0]
        m = re.fullmatch(r"(\d{4})_Thailand_map\.tif", file_name)
        if m and file_id:
            year = int(m.group(1))
            discovered[year] = {
                "year": year,
                "file_id": file_id,
                "source_file": f"SEAM_Rice10_{year}_Thailand.tif",
                "source_bytes": "",
                "source_url": f"https://download.scidb.cn/download?fileId={file_id}",
                "doi": SEAM_DOI,
                "license": SEAM_LICENSE,
            }
    return discovered


def read_manifest():
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as handle:
        return {int(row["year"]): row for row in csv.DictReader(handle)}


def write_manifest(rows_by_year):
    fieldnames = ["year", "file_id", "source_file", "source_bytes", "source_url", "doi", "license"]
    ordered = [rows_by_year[year] for year in sorted(rows_by_year)]
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered)


def download_missing_sources(years):
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    missing = [
        year for year in years
        if not (SOURCE_DIR / f"SEAM_Rice10_{year}_Thailand.tif").exists()
    ]
    if not missing:
        print("All requested SEAM-Rice10 source files are already present locally.")
        return

    print(f"Resolving ScienceDB file IDs for years {missing} ({SEAM_DOI})...")
    discovered = resolve_scidb_files()
    for year in missing:
        meta = discovered.get(year) or manifest.get(year)
        if not meta or not meta.get("source_url"):
            raise RuntimeError(
                f"Could not resolve ScienceDB download URL for year {year}. "
                f"Download SEAM_Rice10_{year}_Thailand.tif manually from {SEAM_DOI} into {SOURCE_DIR}."
            )
        target = SOURCE_DIR / meta["source_file"]
        tmp_target = SOURCE_DIR / f"{meta['source_file']}.part"
        print(f"Downloading {meta['source_file']} from {meta['source_url']}...", flush=True)
        req = urllib.request.Request(meta["source_url"], headers={"User-Agent": "Mozilla/5.0"})
        downloaded = 0
        next_report = 50 * 1024 * 1024
        with urllib.request.urlopen(req, timeout=300) as resp, tmp_target.open("wb") as out:
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" in content_type.lower():
                raise RuntimeError(
                    f"Unexpected HTML response when downloading {meta['source_file']} from {meta['source_url']}"
                )
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    print(f"  {meta['source_file']}: {downloaded / (1024 * 1024):.0f} MB", flush=True)
                    next_report += 50 * 1024 * 1024
        tmp_target.replace(target)
        actual_bytes = target.stat().st_size
        expected_bytes = meta.get("source_bytes")
        if expected_bytes and int(expected_bytes) != actual_bytes:
            raise RuntimeError(
                f"Downloaded size mismatch for {target.name}: got {actual_bytes}, expected {expected_bytes}"
            )
        meta["source_bytes"] = actual_bytes
        manifest[year] = meta
        write_manifest(manifest)
        print(f"Saved {target} ({actual_bytes:,} bytes) and updated manifest.")


def clip_year(year, province_crs, province_geom):
    source_path = SOURCE_DIR / f"SEAM_Rice10_{year}_Thailand.tif"
    output_path = RICE_DIR / f"rice_mask_{year}.tif"
    if not source_path.exists():
        return None

    with rasterio.open(source_path) as src:
        if src.crs != province_crs:
            raise ValueError(f"CRS mismatch in {source_path.name}: {src.crs} vs {province_crs}")
        clipped, out_transform = rasterio_mask(
            src,
            [province_geom.__geo_interface__],
            crop=True,
            nodata=255,
            all_touched=False,
        )
        band = clipped[0].astype("uint8")
        observed = set(np.unique(band).tolist())
        if not observed.issubset({0, 1, 255}):
            raise ValueError(f"Unexpected class values in {source_path.name}: {sorted(observed)}")
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=band.shape[0],
            width=band.shape[1],
            count=1,
            dtype="uint8",
            crs=src.crs,
            transform=out_transform,
            nodata=255,
            compress="lzw",
        )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(band, 1)
    print(f"Clipped {output_path.name}: shape={band.shape}, classes={sorted(observed)}")
    return output_path


def summarize_mask(mask_path, year, province_crs, province_geom, zone_cache):
    with rasterio.open(mask_path) as raster:
        band = raster.read(1)
        observed = set(np.unique(band).tolist())
        if not observed.issubset({0, 1, 255}):
            raise ValueError(f"Unexpected values in {mask_path.name}: {sorted(observed)}")

        key = (raster.height, raster.width, raster.transform)
        if key not in zone_cache:
            row_areas = geodesic_row_areas(raster.height, raster.transform)
            zone_ids, zones = load_district_zones(
                province_crs, province_geom, (raster.height, raster.width), raster.transform
            )
            zone_cache[key] = (row_areas, zone_ids, zones)
        row_areas, zone_ids, zones = zone_cache[key]

        rice_pixels = int((band == 1).sum())
        non_rice_pixels = int((band == 0).sum())
        nodata_pixels = int((band == 255).sum())
        pixel_area_grid = np.broadcast_to(row_areas, band.shape)
        total_rice_km2 = float(pixel_area_grid[band == 1].sum() / 1e6)

        inventory_row = {
            "year": year,
            "mask_file": mask_path.name,
            "crs": str(raster.crs),
            "width": raster.width,
            "height": raster.height,
            "resolution_x_deg": round(abs(raster.transform.a), 10),
            "resolution_y_deg": round(abs(raster.transform.e), 10),
            "rice_pixel_count": rice_pixels,
            "non_rice_pixel_count": non_rice_pixels,
            "nodata_pixel_count": nodata_pixels,
            "rice_area_km2_geodesic": total_rice_km2,
            "source": "SEAM-Rice10 DOI 10.57760/sciencedb.015nt",
            "class_1": "paddy rice",
            "class_0": "non-paddy rice",
        }

        flat_zones = zone_ids.ravel()
        flat_band = band.ravel()
        flat_areas = np.broadcast_to(row_areas, band.shape).ravel()
        is_rice = flat_band == 1
        is_non_rice = flat_band == 0
        is_valid = flat_band != 255

        rice_counts = np.bincount(flat_zones[is_rice], minlength=len(zones) + 1)
        non_rice_counts = np.bincount(flat_zones[is_non_rice], minlength=len(zones) + 1)
        valid_area_sums = np.bincount(flat_zones[is_valid], weights=flat_areas[is_valid], minlength=len(zones) + 1)
        rice_area_sums = np.bincount(flat_zones[is_rice], weights=flat_areas[is_rice], minlength=len(zones) + 1)

        district_rows = []
        for zone_id, district_code, district_name in zones:
            rc = int(rice_counts[zone_id])
            nrc = int(non_rice_counts[zone_id])
            vc = rc + nrc
            valid_km2 = float(valid_area_sums[zone_id] / 1e6)
            rice_km2 = float(rice_area_sums[zone_id] / 1e6)
            rice_fraction = (rice_km2 / valid_km2) if valid_km2 > 0 else 0.0
            district_rows.append({
                "year": year,
                "district_code": district_code,
                "district_name": district_name,
                "rice_pixel_count": rc,
                "non_rice_pixel_count": nrc,
                "valid_pixel_count": vc,
                "valid_area_km2": valid_km2,
                "rice_area_km2": rice_km2,
                "rice_fraction": rice_fraction,
            })

    return inventory_row, district_rows


def main():
    parser = argparse.ArgumentParser(
        description="Clip SEAM-Rice10 Thailand rasters to Buri Ram (TH-31) and update inventory/district tables."
    )
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    parser.add_argument("--all", action="store_true", help="Process all years 2015-2024.")
    parser.add_argument("--download", action="store_true", help="Attempt to download missing Thailand GeoTIFFs from ScienceDB.")
    parser.add_argument("--overwrite", action="store_true", help="Re-clip even if rice_mask_<year>.tif already exists.")
    parser.add_argument("--verify-only", action="store_true", help="Compute and check inventory/district stats without writing files.")
    args = parser.parse_args()

    target_years = ALL_YEARS if args.all else sorted(set(args.years))
    if args.download:
        download_missing_sources(target_years)

    province_crs, province_geom = load_province_geometry()
    if not args.verify_only:
        clipped_any = False
        for year in target_years:
            out_path = RICE_DIR / f"rice_mask_{year}.tif"
            if out_path.exists() and not args.overwrite:
                continue
            if clip_year(year, province_crs, province_geom) is not None:
                clipped_any = True
        if not clipped_any:
            missing_src = [
                year for year in target_years
                if not (RICE_DIR / f"rice_mask_{year}.tif").exists()
                and not (SOURCE_DIR / f"SEAM_Rice10_{year}_Thailand.tif").exists()
            ]
            if missing_src:
                print(
                    f"Source GeoTIFFs missing for years {missing_src} in {SOURCE_DIR}. "
                    f"Download from {SEAM_DOI} or re-run with --download."
                )

    available_years = [
        year for year in ALL_YEARS
        if (RICE_DIR / f"rice_mask_{year}.tif").exists()
    ]
    if not available_years:
        raise FileNotFoundError(f"No rice_mask_<year>.tif files found in {RICE_DIR}")

    zone_cache = {}
    inventory_rows = []
    district_rows = []
    for year in available_years:
        inv_row, dist_rows = summarize_mask(
            RICE_DIR / f"rice_mask_{year}.tif",
            year,
            province_crs,
            province_geom,
            zone_cache,
        )
        inventory_rows.append(inv_row)
        district_rows.extend(dist_rows)

    if args.verify_only:
        for row in inventory_rows:
            print(
                f"Verified {row['year']}: rice_pixels={row['rice_pixel_count']:,}, "
                f"rice_area_km2={row['rice_area_km2_geodesic']:.6f}"
            )
        return

    inv_fields = list(inventory_rows[0])
    with INVENTORY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=inv_fields)
        writer.writeheader()
        writer.writerows(inventory_rows)

    dist_fields = list(district_rows[0])
    with DISTRICT_AREA_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dist_fields)
        writer.writeheader()
        writer.writerows(district_rows)

    print(f"Updated {INVENTORY_PATH.name} ({len(inventory_rows)} years) and {DISTRICT_AREA_PATH.name} ({len(district_rows)} rows).")


if __name__ == "__main__":
    main()
