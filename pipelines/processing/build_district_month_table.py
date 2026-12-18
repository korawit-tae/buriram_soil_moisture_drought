import argparse
import csv
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Geod
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[2]
STACK_DIR = ROOT / "06_processed" / "monthly_stacks"
SMAP_STACK_DIR = ROOT / "06_processed" / "smap_monthly_stacks"
MASK_DIR = ROOT / "02_rice_mask"
BOUNDARY_DIR = ROOT / "01_boundaries"
OUTPUT = ROOT / "06_processed" / "district_month_rice_weighted.csv"
YEARS = range(2015, 2027)
UNALLOCATED_CODE = "BOUNDARY_UNALLOCATED"


def load_district_zones(reference):
    province = gpd.read_file(BOUNDARY_DIR / "buriram_province_boundary.geojson")
    districts = gpd.read_file(BOUNDARY_DIR / "buriram_district_boundaries.geojson")
    province_geom = province.loc[province["shapeISO"] == "TH-31", "geometry"]
    if len(province_geom) != 1:
        raise ValueError(f"Expected one Buri Ram province polygon, found {len(province_geom)}")
    province_geom = province_geom.iloc[0]
    if province.crs != reference.crs or districts.crs != reference.crs:
        raise ValueError("Province/district boundaries and monthly stack must use the same CRS")

    districts = districts.copy()
    districts["geometry"] = districts.geometry.intersection(province_geom)
    districts = districts[~districts.geometry.is_empty].reset_index(drop=True)
    if len(districts) != 23:
        raise ValueError(f"Expected 23 non-empty district polygons, found {len(districts)}")

    district_union = unary_union(districts.geometry.tolist())
    unallocated = province_geom.difference(district_union)
    geometries = districts.geometry.tolist() + [unallocated]
    zone_ids = rasterize(
        ((geometry, index + 1) for index, geometry in enumerate(geometries)),
        out_shape=(reference.height, reference.width),
        transform=reference.transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )

    zones = []
    for index, district in districts.iterrows():
        zones.append((
            index + 1,
            str(district["shapeID"]),
            str(district["shapeName"]),
        ))
    zones.append((24, UNALLOCATED_CODE, "Province pixels outside district polygon coverage"))
    return zone_ids, zones


def rice_fraction_on_stack_grid(year, reference):
    mask_year = year if year <= 2024 else 2024
    mask_path = MASK_DIR / f"rice_mask_{mask_year}.tif"
    with rasterio.open(mask_path) as source:
        if source.crs != reference.crs:
            raise ValueError(f"CRS mismatch in {mask_path.name}: {source.crs} vs {reference.crs}")
        classes = source.read(1)
        if not set(np.unique(classes).tolist()).issubset({0, 1, 255}):
            raise ValueError(f"Unexpected class values in {mask_path.name}")

        # NoData and non-rice pixels are both zero here, so the average is the
        # rice share of each monthly-stack cell, not a resampled binary label.
        rice = (classes == 1).astype("float32")
        rice_fraction = np.zeros((reference.height, reference.width), dtype="float32")
        reproject(
            source=rice,
            destination=rice_fraction,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=reference.transform,
            dst_crs=reference.crs,
            resampling=Resampling.average,
            init_dest_nodata=True,
            dst_nodata=0,
        )

    np.clip(rice_fraction, 0, 1, out=rice_fraction)
    return mask_year, rice_fraction


def geodesic_cell_areas(reference):
    geod = Geod(ellps="WGS84")
    areas = np.empty(reference.height, dtype="float64")
    x0 = reference.transform.c
    x1 = x0 + reference.transform.a
    for row in range(reference.height):
        y1 = reference.transform.f + row * reference.transform.e
        y0 = y1 + reference.transform.e
        areas[row] = abs(geod.polygon_area_perimeter(
            [x0, x1, x1, x0], [y1, y1, y0, y0]
        )[0])
    return areas[:, None]


def load_exact_rice_areas():
    path = MASK_DIR / "rice_area_by_district.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        records = list(csv.DictReader(source))
    areas = {}
    for record in records:
        key = (int(record["year"]), record["district_code"])
        areas[key] = float(record["rice_area_km2"])
    return areas


def discover_monthly_stacks(stack_dir, smap_dir, years):
    allowed_years = set(years)
    by_month = {}

    if smap_dir and smap_dir.exists():
        for path in sorted(smap_dir.glob("buriram_smap_*.tif")):
            ym = path.stem.rsplit("_", 1)[-1]
            if len(ym) == 6 and ym.isdigit() and int(ym[:4]) in allowed_years:
                by_month[ym] = path

    if stack_dir.exists():
        for path in sorted(stack_dir.glob("buriram_smap_*.tif")):
            ym = path.stem.rsplit("_", 1)[-1]
            if len(ym) == 6 and ym.isdigit() and int(ym[:4]) in allowed_years:
                by_month[ym] = path
        for path in sorted(stack_dir.glob("buriram_validated_*.tif")):
            ym = path.stem.rsplit("_", 1)[-1]
            if len(ym) == 6 and ym.isdigit() and int(ym[:4]) in allowed_years:
                # Full 35-band validated stack supersedes SMAP-only stack for the same month.
                by_month[ym] = path

    return [by_month[ym] for ym in sorted(by_month)]


def resolve_canonical_bands(stack_paths):
    full_bands = None
    fallback_bands = None
    for stack_path in stack_paths:
        with rasterio.open(stack_path) as stack:
            if stack.count not in (4, 35) or stack.crs is None or stack.nodata != -9999:
                raise ValueError(f"Unexpected monthly stack schema: {stack_path.name}")
            descriptions = list(stack.descriptions)
            if len(descriptions) != stack.count or any(not name for name in descriptions):
                raise ValueError(f"Monthly stack is missing band descriptions: {stack_path.name}")
            if stack.count == 35:
                if full_bands is None:
                    full_bands = descriptions
                elif descriptions != full_bands:
                    raise ValueError(f"Band descriptions differ in {stack_path.name}")
            elif fallback_bands is None:
                fallback_bands = descriptions
    return full_bands or fallback_bands


def main():
    parser = argparse.ArgumentParser(
        description="Build rice-area-weighted district-month table from monthly stacks."
    )
    parser.add_argument("--stack-dir", type=Path, default=STACK_DIR)
    parser.add_argument("--smap-dir", type=Path, default=SMAP_STACK_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--start-year", type=int, default=min(YEARS))
    parser.add_argument("--end-year", type=int, default=max(YEARS))
    args = parser.parse_args()

    years = range(args.start_year, args.end_year + 1)
    stack_paths = discover_monthly_stacks(args.stack_dir, args.smap_dir, years)
    if not stack_paths:
        raise FileNotFoundError(f"No monthly stacks found in {args.stack_dir} or {args.smap_dir}")

    band_names = resolve_canonical_bands(stack_paths)
    exact_areas = load_exact_rice_areas()
    output_rows = []
    reference_grid = None
    geodesic_areas = None
    zone_ids = None
    zones = None
    rice_cache = {}

    for month_index, stack_path in enumerate(stack_paths, start=1):
        month = stack_path.stem.rsplit("_", 1)[-1]
        year = int(month[:4])
        with rasterio.open(stack_path) as stack:
            grid_sig = (stack.crs, stack.width, stack.height, stack.transform)
            if reference_grid is None:
                reference_grid = grid_sig
                zone_ids, zones = load_district_zones(stack)
                geodesic_areas = geodesic_cell_areas(stack)
            elif grid_sig != reference_grid:
                raise ValueError(f"Grid mismatch in {stack_path.name}")

            stack_band_index = {name: idx for idx, name in enumerate(stack.descriptions)}
            mask_year = year if year <= 2024 else 2024
            if mask_year not in rice_cache:
                rice_cache[mask_year] = rice_fraction_on_stack_grid(mask_year, stack)[1]
            rice_fraction = rice_cache[mask_year]
            rice_weights = rice_fraction * geodesic_areas
            flat_zones = zone_ids.ravel()
            flat_weights = rice_weights.ravel()
            zone_area = np.bincount(
                flat_zones,
                weights=flat_weights,
                minlength=25,
            )
            mask_status = "annual_mask" if year <= 2024 else "fixed_reference_2024"

            values = stack.read(masked=True).astype("float64")
            for zone_id, district_code, district_name in zones:
                zone = flat_zones == zone_id
                row = {
                    "month": f"{month[:4]}-{month[4:]}",
                    "year": year,
                    "district_code": district_code,
                    "district_name": district_name,
                    "mask_year": mask_year,
                    "mask_status": mask_status,
                    "rice_area_seam10_km2": exact_areas.get((mask_year, district_code), 0.0),
                    "rice_area_stack_grid_km2": float(zone_area[zone_id] / 1e6),
                }
                total_rice_weight = zone_area[zone_id]

                for band_name in band_names:
                    band_idx = stack_band_index.get(band_name)
                    if band_idx is None:
                        weighted_mean = ""
                        valid_area = 0.0
                        valid_fraction = 0.0
                    else:
                        band = values[band_idx].filled(np.nan).ravel()
                        valid = zone & np.isfinite(band) & (flat_weights > 0)
                        valid_area = float(flat_weights[valid].sum())
                        if valid_area > 0:
                            weighted_mean = float(np.dot(band[valid], flat_weights[valid]) / valid_area)
                            valid_fraction = valid_area / total_rice_weight if total_rice_weight > 0 else 0.0
                        else:
                            weighted_mean = ""
                            valid_fraction = 0.0
                        valid_fraction = min(max(valid_fraction, 0.0), 1.0)
                    row[f"{band_name}_rice_weighted_mean"] = weighted_mean
                    row[f"{band_name}_valid_rice_area_km2"] = valid_area / 1e6
                    row[f"{band_name}_valid_rice_area_fraction"] = valid_fraction

                output_rows.append(row)

        if month_index % 12 == 0 or month_index == len(stack_paths):
            print(f"Aggregated {month_index}/{len(stack_paths)} months", flush=True)

    if not output_rows:
        raise RuntimeError("No district-month records were produced")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} rows and {len(output_rows[0])} columns to {args.output}")
    print("Years 2015-2024 use annual masks; 2025-2026 use the 2024 fixed reference.")
    print("Monthly predictors are rice-area-weighted district means; missing pixels remain missing and are reported by valid-area fractions.")


if __name__ == "__main__":
    main()
