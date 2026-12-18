import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

import ee
import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "09_results" / "tmd_station_validation"
TMD_STATION_URL = "https://data.tmd.go.th/api/Station/v1/"
TMD_MONTHLY_RAIN_URL = "https://data.tmd.go.th/api/ThailandMonthlyRainfall/v1/index.php"
CHIRPS_COLLECTION = "UCSB-CHC/CHIRPS/V3/DAILY_RNL"
STATIONS = {
    "48437": "BURIRUM",
    "48436": "NANG RONG",
}
MONTHS = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
]


def _get_xml(url, params=None):
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    status = root.findtext("header/status") or root.findtext("Header/status")
    if status and not status.startswith("200"):
        raise RuntimeError(f"TMD API returned status {status} for {response.url}")
    return root


def load_station_metadata():
    root = _get_xml(TMD_STATION_URL, params={"uid": "demo", "ukey": "demokey"})
    metadata = {}
    for node in root.findall("Station"):
        wmo = (node.findtext("WmoCode") or "").strip()
        if wmo not in STATIONS:
            continue
        latitude = float(node.findtext("Latitude"))
        longitude = float(node.findtext("Longitude"))
        if not (5 <= latitude <= 21 and 97 <= longitude <= 106):
            raise ValueError(f"TMD station registry coordinates look invalid for WMO {wmo}: {latitude}, {longitude}")
        name = (node.findtext("StationNameEnglish") or "").strip()
        if name.upper() != STATIONS[wmo]:
            raise ValueError(f"Unexpected station name for WMO {wmo}: {name!r}")
        metadata[wmo] = {
            "station_name": name,
            "province": (node.findtext("Province") or "").strip(),
            "latitude": latitude,
            "longitude": longitude,
            "station_type": (node.findtext("StationType") or "").strip(),
        }
    missing = set(STATIONS).difference(metadata)
    if missing:
        raise ValueError(f"TMD station registry did not return WMO station(s): {sorted(missing)}")
    return metadata


def load_tmd_monthly_rainfall(years, metadata):
    rows = []
    for year in years:
        root = _get_xml(
            TMD_MONTHLY_RAIN_URL,
            params={"uid": "api", "ukey": "api12345", "year": year},
        )
        found = set()
        for node in root.findall("StationMonthlyRainfall"):
            wmo = (node.findtext("WmoStationNumber") or "").strip()
            if wmo not in STATIONS:
                continue
            found.add(wmo)
            if int(node.findtext("Year")) != year:
                raise ValueError(f"TMD response year does not match request for WMO {wmo}, requested {year}")
            for month_number, month_name in enumerate(MONTHS, start=1):
                raw_rain = node.findtext(f"MonthlyRainfall/Rainfall{month_name}")
                raw_rain_days = node.findtext(f"MonthlyRainyDay/RainyDay{month_name}")
                rainfall = pd.to_numeric(raw_rain, errors="coerce")
                rainy_days = pd.to_numeric(raw_rain_days, errors="coerce")
                rows.append({
                    "wmo_station_number": wmo,
                    **metadata[wmo],
                    "month": f"{year:04d}-{month_number:02d}",
                    "tmd_rainfall_mm": rainfall,
                    "tmd_rainy_days": rainy_days,
                })
        if found != set(STATIONS):
            raise ValueError(f"TMD rainfall API missing station(s) in {year}: {sorted(set(STATIONS).difference(found))}")
    frame = pd.DataFrame(rows)
    if frame.duplicated(["wmo_station_number", "month"]).any():
        raise ValueError("TMD API returned duplicate station-month records")
    return frame


def fetch_chirps_monthly(project, months, metadata):
    ee.Initialize(project=project)
    chirps = ee.ImageCollection(CHIRPS_COLLECTION).select("precipitation")
    station_features = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([station["longitude"], station["latitude"]]),
            {"wmo_station_number": wmo},
        )
        for wmo, station in metadata.items()
    ])
    first_month = pd.Period(min(months), freq="M").start_time
    last_month = pd.Period(max(months), freq="M").start_time
    start = ee.Date(first_month.strftime("%Y-%m-%d"))
    month_count = (last_month.year - first_month.year) * 12 + last_month.month - first_month.month + 1
    offsets = ee.List.sequence(0, month_count - 1)

    def sample_month(offset):
        month_start = start.advance(ee.Number(offset), "month")
        month_end = month_start.advance(1, "month")
        month_collection = chirps.filterDate(month_start, month_end)
        monthly_total = month_collection.sum().rename("chirps_rainfall_mm")
        valid_days = month_collection.count().rename("chirps_valid_days")
        sample_image = monthly_total.addBands(valid_days)
        samples = sample_image.sampleRegions(
            collection=station_features,
            properties=["wmo_station_number"],
            scale=5566,
            geometries=False,
            tileScale=2,
        )
        return samples.map(lambda feature: ee.Feature(feature).set({
            "month": month_start.format("YYYY-MM"),
            "chirps_image_count": month_collection.size(),
        }))

    samples = ee.FeatureCollection(offsets.map(sample_month)).flatten()
    result = samples.getInfo()
    rows = []
    for feature in result["features"]:
        properties = feature["properties"]
        rows.append({
            "wmo_station_number": str(properties["wmo_station_number"]),
            "month": properties["month"],
            "chirps_monthly_mm": properties.get("chirps_rainfall_mm"),
            "chirps_valid_days": properties.get("chirps_valid_days"),
            "chirps_image_count": properties.get("chirps_image_count"),
        })
    frame = pd.DataFrame(rows)
    expected_rows = len(STATIONS) * month_count
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} GEE station-month samples, got {len(frame)}")
    if frame.duplicated(["wmo_station_number", "month"]).any():
        raise ValueError("GEE returned duplicate station-month samples")
    return frame


def add_three_month_totals(frame):
    result = frame.sort_values(["wmo_station_number", "month"]).copy()
    for column, output_column in (
        ("tmd_rainfall_mm", "tmd_rainfall_3m_mm"),
        ("chirps_monthly_mm", "chirps_3m_mm"),
    ):
        result[output_column] = result.groupby("wmo_station_number")[column].transform(
            lambda values: values.rolling(window=3, min_periods=3).sum()
        )
    result["expected_days"] = result["month"].map(
        lambda value: (pd.Period(value, freq="M").end_time.day)
    )
    result["chirps_day_coverage"] = result["chirps_valid_days"] / result["expected_days"]
    result["chirps_month_complete"] = (
        result["chirps_valid_days"].ge(result["expected_days"] * 0.9)
        & result["chirps_image_count"].ge(result["expected_days"] * 0.9)
    )
    result["chirps_3m_complete"] = result.groupby("wmo_station_number")["chirps_month_complete"].transform(
        lambda values: values.rolling(window=3, min_periods=3).sum().eq(3)
    )
    return result


def summarize_metrics(frame, variable, label):
    rows = []
    groups = [(name, group) for name, group in frame.groupby("station_name", sort=True)]
    groups.append(("POOLED_STATIONS_NOT_INDEPENDENT", frame))
    for station_name, group in groups:
        if label == "rolling_3_month_total":
            observed_column = "tmd_rainfall_3m_mm"
            predicted_column = "chirps_3m_mm"
            complete_column = "chirps_3m_complete"
        else:
            observed_column = "tmd_rainfall_mm"
            predicted_column = "chirps_monthly_mm"
            complete_column = "chirps_month_complete"
        comparable = group.loc[
            group[observed_column].notna()
            & group[predicted_column].notna()
            & group[complete_column]
        ].copy()
        observed = comparable[observed_column].astype(float)
        predicted = comparable[predicted_column].astype(float)
        errors = predicted - observed
        correlation = None
        if len(comparable) >= 2 and observed.nunique() > 1 and predicted.nunique() > 1:
            correlation = float(observed.corr(predicted))
        rows.append({
            "temporal_scale": label,
            "station": station_name,
            "n_months": int(len(comparable)),
            "period_start": str(comparable["month"].min()) if not comparable.empty else None,
            "period_end": str(comparable["month"].max()) if not comparable.empty else None,
            "mean_tmd_mm": float(observed.mean()) if not comparable.empty else None,
            "mean_chirps_mm": float(predicted.mean()) if not comparable.empty else None,
            "bias_chirps_minus_tmd_mm": float(errors.mean()) if not comparable.empty else None,
            "mae_mm": float(errors.abs().mean()) if not comparable.empty else None,
            "rmse_mm": float(math.sqrt(float(np.mean(np.square(errors))))) if not comparable.empty else None,
            "pearson_r": correlation,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Compare CHIRPS v3 DAILY_RNL rainfall to TMD monthly station observations at Buriram and Nang Rong."
    )
    parser.add_argument("--project", required=True, help="Registered Google Earth Engine Cloud project ID")
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--end-month", type=int, default=10, help="Last complete month to evaluate; default Oct 2026")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.start_year < 2001:
        raise ValueError("TMD monthly rainfall API covers 2001 onward")
    if args.end_year < args.start_year or not 1 <= args.end_month <= 12:
        raise ValueError("Invalid end year/month")

    metadata = load_station_metadata()
    tmd_start_year = args.start_year - 1
    tmd_monthly = load_tmd_monthly_rainfall(range(tmd_start_year, args.end_year + 1), metadata)
    evaluate_start = f"{args.start_year:04d}-01"
    evaluate_end = f"{args.end_year:04d}-{args.end_month:02d}"
    tmd_monthly = tmd_monthly.loc[tmd_monthly["month"].between(f"{tmd_start_year:04d}-11", evaluate_end)].copy()
    chirps_monthly = fetch_chirps_monthly(args.project, sorted(tmd_monthly["month"].unique()), metadata)
    joined = tmd_monthly.merge(
        chirps_monthly,
        on=["wmo_station_number", "month"],
        how="left",
        validate="one_to_one",
    )
    joined = add_three_month_totals(joined)
    evaluation = joined.loc[joined["month"].between(evaluate_start, evaluate_end)].copy()
    evaluation["tmd_monthly_present"] = evaluation["tmd_rainfall_mm"].notna()
    evaluation["chirps_monthly_present"] = evaluation["chirps_monthly_mm"].notna()
    monthly_metrics = summarize_metrics(evaluation, "tmd_rainfall_mm", "monthly_total")
    rolling_metrics = summarize_metrics(evaluation, "tmd_rainfall_3m_mm", "rolling_3_month_total")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = args.output_dir / "tmd_chirps_station_monthly_comparison.csv"
    metrics_path = args.output_dir / "tmd_chirps_station_validation_metrics.csv"
    summary_path = args.output_dir / "tmd_chirps_station_validation_summary.json"
    joined.to_csv(comparison_path, index=False)
    metric_rows = monthly_metrics + rolling_metrics
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    summary = {
        "purpose": "Independent station rainfall check for CHIRPS v3 DAILY_RNL and its 3-month precipitation totals; not validation of agricultural drought impact or of the SPI classifier.",
        "sources": {
            "tmd_monthly_rainfall_api": TMD_MONTHLY_RAIN_URL,
            "tmd_station_registry": TMD_STATION_URL,
            "chirps_collection": CHIRPS_COLLECTION,
            "chirps_catalog": "https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_DAILY_RNL",
        },
        "evaluation_period": {"start": evaluate_start, "end": evaluate_end},
        "stations": metadata,
        "station_registry_coordinate_note": "Station coordinates come from the TMD Station API. The monthly rainfall XML reverses its Latitude/Longitude values for the target stations, so those fields were deliberately ignored.",
        "methods": {
            "chirps_sampling": "Per-month sum of CHIRPS v3 DAILY_RNL precipitation sampled from the 0.05-degree grid cell containing each TMD station coordinate.",
            "rolling_3_month": "Sum of the target calendar month and previous two months, matching trailing SPI-3 accumulation.",
            "validity": "Require at least 90% of expected daily image samples for each CHIRPS month; a 3-month sum is retained only when all three monthly windows meet this threshold. TMD zero rainfall values are retained when the API reports zero rainy days.",
            "metrics": "Bias is CHIRPS minus TMD; MAE and RMSE are in mm. Pearson r is reported only when both compared series vary and at least two matched months are available.",
        },
        "coverage": {
            "tmd_station_month_rows": int(len(evaluation)),
            "tmd_rainfall_present_rows": int(evaluation["tmd_monthly_present"].sum()),
            "chirps_month_present_rows": int(evaluation["chirps_monthly_present"].sum()),
            "chirps_months_meeting_validity": int(evaluation["chirps_month_complete"].sum()),
            "matched_monthly_station_rows": int(monthly_metrics[-1]["n_months"]),
            "matched_3month_station_rows": int(rolling_metrics[-1]["n_months"]),
            "pooled_rows_are_not_independent": True,
        },
        "monthly_metrics": monthly_metrics,
        "rolling_3month_metrics": rolling_metrics,
        "limitations": [
            "Two stations are a sparse point sample and cannot establish district-wide or rice-field rainfall accuracy.",
            "TMD monthly totals and CHIRPS grid-cell values have different spatial support; these metrics characterize agreement, not instrument error alone.",
            "DAILY_RNL uses ERA5 daily precipitation to partition pentadal CHIRPS-v3 totals; it is not an independent pure satellite daily series.",
            "Data after October 2026 are excluded to match the verified CHIRPS v3 catalog coverage; later months in the TMD API may be incomplete or provisional.",
            "A successful rainfall comparison is not field validation of SPI drought classes, soil moisture, rice stress, or yield impact.",
        ],
        "outputs": {
            "comparison_csv": str(comparison_path),
            "metrics_csv": str(metrics_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TMD station-month records: {len(evaluation)}")
    print(f"Monthly matched station records: {monthly_metrics[-1]['n_months']}")
    print(f"Rolling 3-month matched station records: {rolling_metrics[-1]['n_months']}")
    print(f"Wrote comparison: {comparison_path}")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote summary: {summary_path}")
    print(pd.DataFrame(rolling_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
