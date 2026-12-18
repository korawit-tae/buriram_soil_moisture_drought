import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

import config


ROOT = Path(__file__).resolve().parents[2]
PREDICTION_PATH = (
    ROOT / "09_results" / "spi3_drought_classification" / "binary_drought_experiment"
    / "spi3_binary_drought_out_of_fold_predictions.csv"
)
BOUNDARY_PATH = ROOT / "01_boundaries" / "buriram_district_boundaries.geojson"
OUTPUT_DIR = ROOT / "09_results" / "spi3_drought_classification" / "binary_drought_experiment"


def create_maps(prediction_path, boundary_path, output_dir):
    predictions = pd.read_csv(prediction_path, dtype={"district_code": str})
    required = {"district_code", "district_name", "month", "year", "predicted_drought_binary"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Binary predictions are missing columns: {missing}")
    predictions["month"] = pd.to_datetime(predictions["month"], format="%Y-%m", errors="raise")
    predictions["year"] = predictions["month"].dt.year
    predictions["predicted_drought_binary"] = pd.to_numeric(
        predictions["predicted_drought_binary"], errors="raise"
    ).astype(int)
    if not predictions["predicted_drought_binary"].isin([0, 1]).all():
        raise ValueError("Binary drought predictions must be 0 or 1")
    if predictions.duplicated(["district_code", "month"]).any():
        raise ValueError("Duplicate district-month binary predictions found")

    boundaries = gpd.read_file(boundary_path)
    required_boundary = {"shapeID", "shapeName", "geometry"}
    missing_boundary = sorted(required_boundary.difference(boundaries.columns))
    if missing_boundary:
        raise ValueError(f"District boundaries are missing columns: {missing_boundary}")
    boundaries = boundaries.rename(columns={"shapeID": "district_code", "shapeName": "district_name"})
    if boundaries["district_code"].duplicated().any():
        raise ValueError("Duplicate district IDs in boundary data")
    if set(predictions["district_code"]) != set(boundaries["district_code"]):
        raise ValueError("Binary prediction district IDs do not match district boundary IDs")

    periods = [(str(year), year) for year in config.TEST_YEARS] + [(f"{min(config.TEST_YEARS)}-{max(config.TEST_YEARS)}", None)]
    rows = []
    for period, year in periods:
        subset = predictions if year is None else predictions.loc[predictions["year"].eq(year)]
        for district_code, group in subset.groupby("district_code", sort=True):
            positive = int(group["predicted_drought_binary"].sum())
            count = int(len(group))
            rows.append({
                "period": period,
                "district_code": district_code,
                "district_name": group["district_name"].iloc[0],
                "available_predictions": count,
                "predicted_drought_months": positive,
                "predicted_drought_frequency_pct": 100 * positive / count,
            })
    summary = pd.DataFrame(rows)
    for period, year in periods:
        period_rows = summary[summary["period"].eq(period)]
        if len(period_rows) != len(boundaries):
            raise ValueError(f"Expected predictions for all districts in period {period}")
        expected = 34 if year is None else (10 if year == 2026 else 12)
        if not period_rows["available_predictions"].eq(expected).all():
            raise ValueError(f"Unexpected prediction coverage for period {period}; expected {expected} months per district")

    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "spi3_binary_predicted_drought_frequency_by_district.csv"
    summary.to_csv(table_path, index=False, encoding="utf-8-sig")

    annual = predictions.groupby("year").agg(
        available_predictions=("predicted_drought_binary", "size"),
        predicted_drought_months=("predicted_drought_binary", "sum"),
    ).reset_index()
    annual["period_note"] = np.where(annual["year"].eq(2026), "January-October partial year", "Full calendar year")
    annual["predicted_drought_frequency_pct"] = 100 * annual["predicted_drought_months"] / annual["available_predictions"]
    annual_path = output_dir / "spi3_binary_predicted_drought_annual_summary.csv"
    annual.to_csv(annual_path, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(11, 12))
    axes = axes.ravel()
    for ax, (period, _) in zip(axes, periods):
        data = summary.loc[summary["period"].eq(period), ["district_code", "predicted_drought_frequency_pct"]]
        panel = boundaries.merge(data, on="district_code", validate="one_to_one")
        panel.plot(
            column="predicted_drought_frequency_pct", ax=ax, cmap="OrRd", vmin=0, vmax=100,
            edgecolor="#444444", linewidth=0.4
        )
        title = "2026 (Jan-Oct; partial)" if period == "2026" else period
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(
        "Experimental nested-CV model predictions: binary drought frequency\n"
        "Predicted SPI-3 <= -1; out-of-fold by district, not independently validated",
        fontsize=13, y=0.98
    )
    fig.subplots_adjust(left=0.03, right=0.87, top=0.90, bottom=0.04, wspace=0.08, hspace=0.08)
    scalar = ScalarMappable(norm=Normalize(vmin=0, vmax=100), cmap="OrRd")
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, ax=axes, fraction=0.035, pad=0.025)
    colorbar.set_label("Predicted drought months (% of available predictions)")
    map_path = output_dir / "spi3_binary_predicted_drought_frequency_maps.png"
    fig.savefig(map_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    latest_month = predictions["month"].max()
    latest = predictions.loc[predictions["month"].eq(latest_month)]
    if latest["district_code"].nunique() != len(boundaries):
        raise ValueError(f"Latest month {latest_month:%Y-%m} does not cover every district")
    latest_map = boundaries.merge(
        latest[["district_code", "predicted_drought_binary"]], on="district_code", validate="one_to_one"
    )
    fig, ax = plt.subplots(figsize=(8, 8))
    latest_map.plot(
        column="predicted_drought_binary", ax=ax,
        cmap=plt.matplotlib.colors.ListedColormap(["#4c956c", "#d62828"]),
        vmin=0, vmax=1, edgecolor="#444444", linewidth=0.45,
    )
    handles = [
        plt.matplotlib.patches.Patch(color="#4c956c", label="No predicted drought"),
        plt.matplotlib.patches.Patch(color="#d62828", label="Predicted drought"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True)
    ax.set_title(
        f"Experimental binary model prediction ({latest_month:%Y-%m})\n"
        "Predicted drought means SPI-3 <= -1; not a validated alert",
        fontsize=12
    )
    ax.set_axis_off()
    latest_path = output_dir / f"spi3_binary_predicted_class_map_{latest_month:%Y_%m}.png"
    fig.savefig(latest_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = {
        "prediction_source": str(prediction_path),
        "prediction_type": "Nested-group-CV out-of-fold binary drought model",
        "positive_definition": "predicted reference SPI-3 class >= 1 (SPI-3 <= -1)",
        "partial_year": "2026 has January-October only",
        "warning": "Experimental predictions. Model accuracy is below the majority baseline in each year; not independently validated or suitable for operational drought alerts.",
        "latest_prediction_month": latest_month.strftime("%Y-%m"),
        "latest_districts_predicted_drought": int(latest["predicted_drought_binary"].sum()),
        "district_summary": str(table_path),
        "annual_summary": str(annual_path),
        "frequency_maps": str(map_path),
        "latest_map": str(latest_path),
    }
    summary_path = output_dir / "spi3_binary_prediction_maps_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote district table: {table_path}")
    print(f"Wrote annual summary: {annual_path}")
    print(f"Wrote frequency maps: {map_path}")
    print(f"Wrote latest month map: {latest_path}")
    print(f"Wrote map summary: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Map experimental nested-CV binary SPI drought predictions.")
    parser.add_argument("--predictions", type=Path, default=PREDICTION_PATH)
    parser.add_argument("--boundaries", type=Path, default=BOUNDARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    create_maps(args.predictions, args.boundaries, args.output_dir)


if __name__ == "__main__":
    main()
