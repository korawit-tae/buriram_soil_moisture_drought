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
LABEL_PATH = ROOT / "09_results" / "spi3_drought_classification" / "spi3_district_month_labels.csv"
PREDICTION_PATH = ROOT / "09_results" / "spi3_drought_classification" / "spi3_classification_predictions.csv"
BOUNDARY_PATH = ROOT / "01_boundaries" / "buriram_district_boundaries.geojson"
OUTPUT_DIR = ROOT / "09_results" / "spi3_district_risk_figures"
CLASS_LABELS = {
    0: "No drought / near-normal or wetter",
    1: "Moderate drought",
    2: "Severe drought",
    3: "Extreme drought",
}
PERIODS = [
    *((str(year), year) for year in range(2021, 2027)),
    ("2021-2026", None),
]


def summarize_period(group, period):
    classes = group["spi3_class"].astype(int)
    counts = classes.value_counts().reindex(range(4), fill_value=0)
    valid_months = int(len(classes))
    drought_months = int(classes.ge(1).sum())
    record = {
        "period": period,
        "year_start": int(group["year"].min()),
        "year_end": int(group["year"].max()),
        "valid_months": valid_months,
        "drought_months_spi_le_minus_1": drought_months,
        "drought_frequency_pct": 100 * drought_months / valid_months,
    }
    for class_id, class_name in CLASS_LABELS.items():
        count = int(counts.loc[class_id])
        record[f"class_{class_id}_months"] = count
        record[f"class_{class_id}_frequency_pct"] = 100 * count / valid_months
        record[f"class_{class_id}_label"] = class_name
    return record


def build_prediction_outputs(prediction_path, boundaries, output_dir):
    if not prediction_path.is_file():
        raise FileNotFoundError(f"SPI prediction file not found: {prediction_path}")

    predictions = pd.read_csv(prediction_path, dtype={"district_code": str})
    required = {"district_code", "district_name", "month", "year", "predicted_class", "spi_baseline_period"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Prediction file is missing required columns: {missing}")
    predictions = predictions.loc[predictions["spi_baseline_period"].eq("1981-2020")].copy()
    if predictions.empty:
        raise ValueError("No predictions for the primary 1981-2020 SPI baseline were found")
    predictions["month"] = pd.to_datetime(predictions["month"], format="%Y-%m", errors="raise")
    predictions["year"] = predictions["month"].dt.year
    predictions["predicted_class"] = pd.to_numeric(predictions["predicted_class"], errors="coerce")
    predictions = predictions.loc[
        predictions["district_code"].ne("BOUNDARY_UNALLOCATED")
        & predictions["year"].between(2024, 2026)
        & predictions["predicted_class"].isin(CLASS_LABELS)
    ].copy()
    if predictions.duplicated(["district_code", "month"]).any():
        raise ValueError("Duplicate district-month model predictions found")
    boundary_districts = set(boundaries["district_code"])
    prediction_districts = set(predictions["district_code"])
    if prediction_districts != boundary_districts:
        raise ValueError(
            "Prediction and boundary districts do not match: "
            f"predictions_only={sorted(prediction_districts - boundary_districts)}, "
            f"boundaries_only={sorted(boundary_districts - prediction_districts)}"
        )
    expected_months = {2024: 12, 2025: 12}
    for district_code, group in predictions.groupby("district_code"):
        for year, expected_count in expected_months.items():
            count = int(group["year"].eq(year).sum())
            if count != expected_count:
                raise ValueError(
                    f"Expected {expected_count} out-of-fold predictions for district {district_code} in {year}; found {count}"
                )
        months_2026 = group.loc[group["year"].eq(2026), "month"].dt.month.sort_values().tolist()
        if not months_2026 or months_2026 != list(range(1, max(months_2026) + 1)):
            raise ValueError(f"2026 predictions are empty or have a month gap for district {district_code}: {months_2026}")

    periods = [(str(year), year) for year in (2024, 2025, 2026)] + [("2024-2026", None)]
    summary_rows = []
    for period, year in periods:
        subset = predictions if year is None else predictions.loc[predictions["year"].eq(year)]
        for district_code, group in subset.groupby("district_code", sort=True):
            classes = group["predicted_class"].astype(int)
            counts = classes.value_counts().reindex(range(4), fill_value=0)
            months = len(classes)
            row = {
                "period": period,
                "district_code": district_code,
                "district_name": group["district_name"].iloc[0],
                "valid_predictions": months,
                "predicted_drought_months": int(classes.ge(1).sum()),
                "predicted_drought_frequency_pct": 100 * float(classes.ge(1).mean()),
            }
            for class_id in CLASS_LABELS:
                row[f"predicted_class_{class_id}_months"] = int(counts.loc[class_id])
                row[f"predicted_class_{class_id}_frequency_pct"] = 100 * int(counts.loc[class_id]) / months
            summary_rows.append(row)
    district_summary = pd.DataFrame(summary_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    district_path = output_dir / "spi3_predicted_district_drought_frequency.csv"
    district_summary.to_csv(district_path, index=False, encoding="utf-8-sig")

    annual_rows = []
    for year, group in predictions.groupby("year", sort=True):
        classes = group["predicted_class"].astype(int)
        row = {
            "year": int(year),
            "valid_predictions": int(len(group)),
            "period_note": "January-October partial year" if year == 2026 else "Full calendar year",
            "predicted_drought_months": int(classes.ge(1).sum()),
            "predicted_drought_frequency_pct": 100 * float(classes.ge(1).mean()),
        }
        for class_id in CLASS_LABELS:
            count = int(classes.eq(class_id).sum())
            row[f"predicted_class_{class_id}_months"] = count
            row[f"predicted_class_{class_id}_frequency_pct"] = 100 * count / len(classes)
        annual_rows.append(row)
    annual = pd.DataFrame(annual_rows)
    annual_path = output_dir / "spi3_predicted_annual_class_prevalence.csv"
    annual.to_csv(annual_path, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(11, 12))
    axes = axes.ravel()
    map_periods = ["2024", "2025", "2026", "2024-2026"]
    for ax, period in zip(axes, map_periods):
        values = district_summary.loc[
            district_summary["period"].eq(period),
            ["district_code", "predicted_drought_frequency_pct"],
        ]
        panel = boundaries.merge(values, on="district_code", how="left", validate="one_to_one")
        if panel["predicted_drought_frequency_pct"].isna().any():
            raise ValueError(f"Missing predicted frequency for one or more districts in {period}")
        panel.plot(
            column="predicted_drought_frequency_pct", ax=ax, cmap="OrRd", vmin=0, vmax=100,
            edgecolor="#444444", linewidth=0.4
        )
        title = "2026 (Jan-Oct; partial)" if period == "2026" else period
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.suptitle(
        "Out-of-fold model-predicted SPI-3 drought frequency by district\n"
        "Predicted class >= 1; experimental, not validated for operational use",
        fontsize=13, y=0.98
    )
    fig.subplots_adjust(left=0.03, right=0.87, top=0.90, bottom=0.04, wspace=0.08, hspace=0.08)
    scalar = ScalarMappable(norm=Normalize(vmin=0, vmax=100), cmap="OrRd")
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, ax=axes, fraction=0.035, pad=0.025)
    colorbar.set_label("Predicted drought months (% of available predictions)")
    map_path = output_dir / "spi3_predicted_district_drought_frequency_maps.png"
    fig.savefig(map_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    class_colors = ["#4c956c", "#e9c46a", "#f4a261", "#d62828"]
    fig, ax = plt.subplots(figsize=(9, 6))
    bottom = np.zeros(len(annual), dtype=float)
    for class_id, color in zip(CLASS_LABELS, class_colors):
        values = annual[f"predicted_class_{class_id}_frequency_pct"].to_numpy(dtype=float)
        ax.bar(annual["year"].astype(str), values, bottom=bottom,
               label=CLASS_LABELS[class_id], color=color, edgecolor="white", linewidth=0.4)
        bottom += values
    ax.set_ylabel("Out-of-fold predictions (%)")
    ax.set_xlabel("Year (2026 is January-October only)")
    ax.set_ylim(0, 100)
    ax.set_title("Model-predicted SPI-3 class prevalence\nExperimental; class 3 absent from training labels")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    prevalence_path = output_dir / "spi3_predicted_annual_class_prevalence.png"
    fig.savefig(prevalence_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    latest_month = predictions["month"].max()
    latest = predictions.loc[predictions["month"].eq(latest_month)].copy()
    if latest["district_code"].nunique() != len(boundaries):
        raise ValueError(f"Latest prediction month {latest_month:%Y-%m} does not cover every district")
    latest_map = boundaries.merge(
        latest[["district_code", "predicted_class"]], on="district_code", how="left", validate="one_to_one"
    )
    if latest_map["predicted_class"].isna().any():
        raise ValueError("Latest prediction map has districts without a predicted class")
    cmap = plt.matplotlib.colors.ListedColormap(class_colors)
    norm = plt.matplotlib.colors.BoundaryNorm(np.arange(-0.5, 4.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=(8, 8))
    latest_map.plot(column="predicted_class", ax=ax, cmap=cmap, norm=norm,
                    edgecolor="#444444", linewidth=0.45)
    ax.set_title(
        f"Latest out-of-fold model-predicted SPI-3 class ({latest_month:%Y-%m})\n"
        "Experimental classification; not a validated drought-impact map",
        fontsize=12
    )
    ax.set_axis_off()
    handles = [plt.matplotlib.patches.Patch(color=class_colors[class_id], label=CLASS_LABELS[class_id])
               for class_id in CLASS_LABELS]
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    latest_path = output_dir / f"spi3_predicted_class_map_{latest_month:%Y_%m}.png"
    fig.savefig(latest_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    result = {
        "prediction_source": str(prediction_path),
        "baseline_period": f"{config.SPI_BASELINE_START}-{config.SPI_BASELINE_END}",
        "spatial_evaluation": (
            f"out-of-fold by district; trained on {config.TRAIN_START_YEAR}-{config.TRAIN_END_YEAR} "
            f"and evaluated in {min(config.TEST_YEARS)}-{max(config.TEST_YEARS)}"
        ),
        "prediction_unit": "district-month",
        "drought_definition": "predicted SPI-3 class >= 1 (SPI <= -1) based on the CHIRPS-derived reference scheme",
        "warning": "Experimental model outputs only. The classifier underperformed the majority-accuracy baseline and did not detect severe/extreme cases in 2026; do not interpret as validated risk or impact.",
        "latest_prediction_month": latest_month.strftime("%Y-%m"),
        "predictions_by_year": {
            str(int(year)): int(len(group)) for year, group in predictions.groupby("year", sort=True)
        },
        "outputs": {
            "district_summary": str(district_path),
            "annual_prevalence": str(annual_path),
            "prediction_frequency_maps": str(map_path),
            "annual_prevalence_plot": str(prevalence_path),
            "latest_predicted_class_map": str(latest_path),
        },
    }
    prediction_summary_path = output_dir / "spi3_prediction_maps_summary.json"
    prediction_summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_outputs(label_path, prediction_path, boundary_path, output_dir):
    if not label_path.is_file():
        raise FileNotFoundError(f"SPI label file not found: {label_path}")
    if not boundary_path.is_file():
        raise FileNotFoundError(f"District boundary file not found: {boundary_path}")

    labels = pd.read_csv(label_path, dtype={"district_code": str})
    required = {"district_code", "district_name", "month", "year", "spi3", "spi3_class"}
    missing = sorted(required.difference(labels.columns))
    if missing:
        raise ValueError(f"SPI label file is missing required columns: {missing}")
    labels["month"] = pd.to_datetime(labels["month"], errors="raise")
    labels["year"] = labels["month"].dt.year
    labels["spi3_class"] = pd.to_numeric(labels["spi3_class"], errors="coerce")
    labels = labels.loc[
        labels["district_code"].ne("BOUNDARY_UNALLOCATED")
        & labels["year"].between(2021, 2026)
        & labels["spi3_class"].isin(CLASS_LABELS)
    ].copy()
    if labels.duplicated(["district_code", "month"]).any():
        raise ValueError("Duplicate district-month SPI labels found")
    if labels.empty:
        raise ValueError("No valid 2021-2026 SPI labels found")

    boundaries = gpd.read_file(boundary_path)
    required_boundary = {"shapeID", "shapeName", "geometry"}
    missing_boundary = sorted(required_boundary.difference(boundaries.columns))
    if missing_boundary:
        raise ValueError(f"District boundaries are missing required fields: {missing_boundary}")
    boundaries = boundaries.rename(columns={"shapeID": "district_code", "shapeName": "district_name"})
    if boundaries["district_code"].duplicated().any():
        raise ValueError("Duplicate district identifiers in boundary file")
    prediction_outputs = build_prediction_outputs(prediction_path, boundaries, output_dir)

    label_districts = set(labels["district_code"])
    boundary_districts = set(boundaries["district_code"])
    if label_districts != boundary_districts:
        raise ValueError(
            "District mismatch between labels and boundaries: "
            f"labels_only={sorted(label_districts - boundary_districts)}, "
            f"boundaries_only={sorted(boundary_districts - label_districts)}"
        )

    summaries = []
    for period, year in PERIODS:
        subset = labels if year is None else labels.loc[labels["year"].eq(year)]
        for district_code, group in subset.groupby("district_code", sort=True):
            record = summarize_period(group, period)
            record["district_code"] = district_code
            record["district_name"] = group["district_name"].iloc[0]
            summaries.append(record)
    district_summary = pd.DataFrame(summaries)
    district_summary = district_summary[
        ["period", "district_code", "district_name", "year_start", "year_end", "valid_months",
         "drought_months_spi_le_minus_1", "drought_frequency_pct"]
        + [f"class_{class_id}_{suffix}" for class_id in CLASS_LABELS
           for suffix in ("months", "frequency_pct", "label")]
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "spi3_district_drought_frequency.csv"
    district_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    annual_summary = []
    for year, group in labels.groupby("year", sort=True):
        row = summarize_period(group, str(year))
        row["year"] = int(year)
        row["period_note"] = "January-October partial year" if year == 2026 else "Full calendar year"
        annual_summary.append(row)
    annual = pd.DataFrame(annual_summary)
    annual_path = output_dir / "spi3_annual_class_prevalence.csv"
    annual.to_csv(annual_path, index=False, encoding="utf-8-sig")

    plot_boundaries = boundaries.merge(
        district_summary.loc[district_summary["period"].eq("2021-2026"),
                             ["district_code", "drought_frequency_pct"]],
        on="district_code", how="left", validate="one_to_one"
    )
    if plot_boundaries["drought_frequency_pct"].isna().any():
        raise ValueError("Some district polygons have no overall SPI drought frequency")

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.ravel()
    yearly_periods = [str(year) for year in range(2021, 2027)]
    for ax, period in zip(axes, yearly_periods + ["2021-2026"]):
        period_values = district_summary.loc[
            district_summary["period"].eq(period), ["district_code", "drought_frequency_pct"]
        ]
        panel = boundaries.merge(period_values, on="district_code", how="left", validate="one_to_one")
        panel.plot(
            column="drought_frequency_pct", ax=ax, cmap="OrRd", vmin=0, vmax=100,
            edgecolor="#444444", linewidth=0.35, missing_kwds={"color": "#d9d9d9"}
        )
        ax.set_title("2026 (Jan-Oct; partial)" if period == "2026" else period, fontsize=11)
        ax.set_axis_off()
    for ax in axes[len(yearly_periods) + 1:]:
        ax.set_visible(False)
    fig.suptitle(
        "Observed monthly meteorological drought frequency by district\n"
        "CHIRPS-derived SPI-3 <= -1; district-mean rainfall, not impact or forecast",
        fontsize=14, y=0.985
    )
    fig.subplots_adjust(left=0.03, right=0.88, top=0.92, bottom=0.04, wspace=0.08, hspace=0.12)
    scalar = ScalarMappable(norm=Normalize(vmin=0, vmax=100), cmap="OrRd")
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, ax=axes[:7], fraction=0.025, pad=0.02)
    colorbar.set_label("Months with SPI-3 <= -1 (% of valid months)")
    map_path = output_dir / "spi3_district_drought_frequency_maps.png"
    fig.savefig(map_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    yearly = district_summary.loc[district_summary["period"].isin(yearly_periods)].copy()
    pivot = yearly.pivot(index="district_name", columns="period", values="drought_frequency_pct")
    overall = district_summary.loc[district_summary["period"].eq("2021-2026")].set_index("district_name")
    order = overall["drought_frequency_pct"].sort_values(ascending=False).index
    pivot = pivot.reindex(index=order, columns=yearly_periods)
    fig, ax = plt.subplots(figsize=(11, 10))
    image = ax.imshow(pivot.to_numpy(dtype=float), cmap="OrRd", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(yearly_periods)), ["2021", "2022", "2023", "2024", "2025", "2026*"])
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index, fontsize=8)
    ax.set_xlabel("Year (* January-October only)")
    ax.set_title("District SPI-3 drought frequency (% of valid months)\n"
                 "Drought month defined as SPI-3 <= -1")
    fig.colorbar(image, ax=ax, label="Drought months (%)")
    fig.tight_layout()
    heatmap_path = output_dir / "spi3_district_drought_frequency_heatmap.png"
    fig.savefig(heatmap_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    class_columns = [f"class_{class_id}_frequency_pct" for class_id in CLASS_LABELS]
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(annual), dtype=float)
    colors = ["#4c956c", "#e9c46a", "#f4a261", "#d62828"]
    for class_id, color in zip(CLASS_LABELS, colors):
        values = annual[f"class_{class_id}_frequency_pct"].to_numpy(dtype=float)
        ax.bar(annual["year"].astype(str), values, bottom=bottom,
               label=CLASS_LABELS[class_id], color=color, edgecolor="white", linewidth=0.4)
        bottom += values
    ax.set_ylabel("District-month labels (%)")
    ax.set_xlabel("Year (2026 is January-October only)")
    ax.set_ylim(0, 100)
    ax.set_title("Buriram district-mean CHIRPS-derived SPI-3 class prevalence")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    prevalence_path = output_dir / "spi3_annual_class_prevalence.png"
    fig.savefig(prevalence_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = {
        "target": "Observed district-mean CHIRPS-derived SPI-3 meteorological drought frequency",
        "drought_definition": "SPI-3 <= -1 (moderate, severe, or extreme drought)",
        "not_a_claim_of": ["agricultural impact", "field validation", "model-predicted risk", "advance forecast"],
        "baseline_period": [1981, 2020],
        "districts": int(boundaries.shape[0]),
        "valid_labels_by_year": {
            str(int(year)): int(len(group)) for year, group in labels.groupby("year", sort=True)
        },
        "partial_years": {"2026": "January-October; 10 months only"},
        "aggregation": "Each valid district-month label contributes equally; frequency denominator is valid labels per district and period.",
        "model_prediction_outputs": prediction_outputs,
        "outputs": {
            "district_summary": str(summary_path),
            "annual_prevalence": str(annual_path),
            "maps": str(map_path),
            "heatmap": str(heatmap_path),
            "annual_class_chart": str(prevalence_path),
        },
    }
    summary_path_json = output_dir / "spi3_district_risk_figures_summary.json"
    summary_path_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote district table: {summary_path}")
    print(f"Wrote annual prevalence table: {annual_path}")
    print(f"Wrote observed-label maps: {map_path}")
    print(f"Wrote observed-label heatmap: {heatmap_path}")
    print(f"Wrote observed-label annual class chart: {prevalence_path}")
    print(f"Wrote predicted frequency maps: {prediction_outputs['outputs']['prediction_frequency_maps']}")
    print(f"Wrote latest predicted class map: {prediction_outputs['outputs']['latest_predicted_class_map']}")
    print(f"Wrote prediction summary: {output_dir / 'spi3_prediction_maps_summary.json'}")
    print(f"Wrote summary: {summary_path_json}")


def main():
    parser = argparse.ArgumentParser(description="Create descriptive district SPI-3 drought maps and figures.")
    parser.add_argument("--labels", type=Path, default=LABEL_PATH)
    parser.add_argument("--predictions", type=Path, default=PREDICTION_PATH)
    parser.add_argument("--boundaries", type=Path, default=BOUNDARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    build_outputs(args.labels, args.predictions, args.boundaries, args.output_dir)


if __name__ == "__main__":
    main()
