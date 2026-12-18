"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid, ComposedChart, Bar, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import type { FeatureCollection } from "geojson";
import type { DistrictRisk } from "@/components/RiskMap";

const RiskMap = dynamic(() => import("@/components/RiskMap"), { ssr: false, loading: () => <div className="map-loading">Loading district map…</div> });
const API_ROOT = (process.env.NEXT_PUBLIC_BDI_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const RISK_NAMES: Record<number, string> = { 0: "Low", 1: "Moderate", 2: "High (severe / extreme)" };
const SOIL_SPATIAL_MODEL_NAMES: Record<string, string> = {
  NestedDirectSelected: "Direct ExtraTrees",
  NestedAnomalySelected: "Anomaly ExtraTrees",
  GlobalMonthClimatology: "Global-month climatology",
};
const SOIL_SPATIAL_EXPERIMENT_NAMES: Record<string, string> = {
  DirectExtraTrees: "Direct ExtraTrees",
  AnomalyExtraTrees: "Anomaly ExtraTrees",
  "AnomalyExtraTrees+Centroid": "Anomaly + centroid",
};

type District = { district_code: string; district_name: string };
type HistoricalRecord = {
  district_code: string; district_name: string; month: string;
  spi3: number | null; spi3_class: number | null; precip_3m_mm: number | null;
  data: Record<string, string | number | null>;
};
type HistoricalResponse = { total: number; records: HistoricalRecord[] };
type Prediction = { risk_class: number; risk_level: string; class_probabilities: { class_id: number; risk_level: string; description: string; probability: number }[] };
type SoilSeries = { month: string; predicted_surface_soil_moisture: number | null; smap_reference_surface_soil_moisture: number | null };
type SoilModelInfo = { model: string; training_years: number[]; warning: string };
type Performance = {
  risk_model: { model_name: string; selected_model: string; training_years?: number[]; metrics: { macro_f1: number; balanced_accuracy: number; accuracy: number; majority_accuracy_baseline: number; confusion_matrix: number[][]; class_f1: Record<string, number>; sample_count: number; grouping: string }; validation_note: string; temporal_holdout?: { metrics_by_year: { year: string; n: number; accuracy: number; macro_recall: number }[]; class_recall_by_year: { year: string; class_id: number; class_name: string; n: number; recall: number | null }[] } };
  soil_moisture_model: {
    model: string; serving_model: string; target: string; training_years?: number[];
    metrics_by_year: { year: number; weighting: string; n: number; mae: number; rmse: number; r2: number; month_climatology_rmse?: number; month_climatology_r2?: number; anomaly_pearson_r?: number | null }[];
    spatial_nested_by_year?: { year: number; model: string; weighting: string; n: number; mae: number; rmse: number; r2: number }[];
    anomaly_by_year?: { year: number; model: string; n: number; mae: number; rmse: number; climatology_rmse: number; anomaly_correlation: number }[];
    anomaly_spatial_metrics?: { model: string; n: number; rmse: number; climatology_rmse: number; anomaly_correlation: number | null }[];
    worst_temporal_districts?: { district_name: string; n: number; me: number; mae: number; rmse: number }[];
    worst_spatial_districts?: { district_name: string; n: number; me: number; mae: number; rmse: number }[];
    temporal_residual_findings?: { sample_count: number; weighted_mean_error: number; absolute_error_over_0_05_count: number; absolute_error_over_0_05_fraction: number };
    spatial_feature_metrics?: { model: string; n: number; mae: number; rmse: number; mean_error: number; anomaly_correlation: number | null }[];
    spatial_permutation_importance?: { feature_group: string; mean_delta_anomaly_rmse: number; mean_delta_anomaly_correlation: number; folds: number; permutation_runs: number }[];
    bias_correction_metrics?: { correction: string; n: number; mean_error: number; mae: number; rmse: number; r2: number }[];
    training_residual_by_district?: { district_name: string; n: number; mean_error: number; rmse: number }[];
    training_residual_by_month?: { month: number; n: number; mean_error: number; rmse: number }[];
    training_residual_by_moisture?: { moisture_level: string; n: number; mean_error: number; rmse: number }[];
  };
  classification_confusion_matrix_labels: string[];
};

async function postJson<T>(path: string, body: unknown, retries = 3): Promise<T> {
  for (let attempt = 0; attempt < retries; attempt++) {
    try {
      const response = await fetch(`${API_ROOT}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        cache: "no-store",
      });
      if (!response.ok) {
        let detail = `${response.status} ${response.statusText}`;
        try { const data = await response.json(); detail = data.detail ?? detail; } catch { /* use HTTP status */ }
        throw new Error(detail);
      }
      return response.json() as Promise<T>;
    } catch (error) {
      if (attempt === retries - 1) throw error;
      await new Promise(resolve => setTimeout(resolve, 1000 * (attempt + 1)));
    }
  }
  throw new Error("Max retries exceeded");
}

async function getJson<T>(path: string, retries = 3): Promise<T> {
  for (let attempt = 0; attempt < retries; attempt++) {
    try {
      const response = await fetch(`${API_ROOT}${path}`, { cache: "no-store" });
      if (!response.ok) {
        let detail = `${response.status} ${response.statusText}`;
        try { const body = await response.json(); detail = body.detail ?? detail; } catch { /* use HTTP status */ }
        throw new Error(detail);
      }
      return response.json() as Promise<T>;
    } catch (error) {
      if (attempt === retries - 1) throw error;
      await new Promise(resolve => setTimeout(resolve, 1000 * (attempt + 1)));
    }
  }
  throw new Error("Max retries exceeded");
}

async function loadResearchRows(): Promise<HistoricalRecord[]> {
  const collected: HistoricalRecord[] = [];
  const pageSize = 500;
  let offset = 0;
  let total = 0;
  do {
	const result = await getJson<HistoricalResponse>(`/api/v1/historical?from_month=2015-04&to_month=2026-10&limit=${pageSize}&offset=${offset}`, 3);
	collected.push(...result.records);
	total = result.total;
	offset += result.records.length;
	if (result.records.length === 0) break;
  } while (offset < total);
  return collected;
}

function metric(value: number | null | undefined, digits = 2): string {
  return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits);
}

function latestValue(row: HistoricalRecord | undefined, column: string): number | null {
  const value = row?.data[column];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function exportDistrictCsv(records: HistoricalRecord[], soil: SoilSeries[], districtName: string): void {
  const soilByMonth = new Map(soil.map((row) => [row.month, row]));
  const columns = [
    "district_name", "month", "precip_3m_mm", "spi3_reference", "spi3_class",
    "soil_moisture_model_estimate", "smap_surface_reference", "vv_db", "vh_db", "ndvi", "ndmi", "temperature_c",
  ];
  const quote = (value: string | number | null | undefined) => `"${String(value ?? "").replace(/"/g, '""')}"`;
  const lines = [columns.join(","), ...records.map((row) => {
    const soilRow = soilByMonth.get(row.month);
    return [
      districtName, row.month, row.precip_3m_mm, row.spi3, row.spi3_class,
      soilRow?.predicted_surface_soil_moisture, soilRow?.smap_reference_surface_soil_moisture,
      latestValue(row, "s1_vv_db_rice_weighted_mean"), latestValue(row, "s1_vh_db_rice_weighted_mean"),
      latestValue(row, "ndvi_rice_weighted_mean"), latestValue(row, "ndmi_rice_weighted_mean"),
      latestValue(row, "temperature_c_mean_rice_weighted_mean"),
    ].map(quote).join(",");
  })];
  const blob = new Blob(["\uFEFF", lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `bdi-${districtName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-historical.csv`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(link.href), 0);
}

export default function Dashboard() {
  const [districts, setDistricts] = useState<District[]>([]);
  const [records, setRecords] = useState<HistoricalRecord[]>([]);
  const [boundaries, setBoundaries] = useState<FeatureCollection | null>(null);
  const [performance, setPerformance] = useState<Performance | null>(null);
  const [soilSeries, setSoilSeries] = useState<SoilSeries[]>([]);
  const [soilModelInfo, setSoilModelInfo] = useState<SoilModelInfo | null>(null);
  const [selectedDistrict, setSelectedDistrict] = useState("");
  const [selectedMonth, setSelectedMonth] = useState("");
  const [mapMode, setMapMode] = useState<"reference" | "model">("reference");
  const [predictions, setPredictions] = useState<Record<string, Prediction>>({});
  const [loading, setLoading] = useState(true);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [soilLoading, setSoilLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
	let active = true;
	const loadData = async () => {
	  try {
		const [districtData, geojson, history, scores] = await Promise.all([
		  getJson<{ districts: District[] }>("/api/v1/districts", 5),
		  getJson<FeatureCollection>("/api/v1/districts/geojson", 5),
		  loadResearchRows(),
		  getJson<Performance>("/api/v1/performance", 5),
		]);
		if (!active) return;
		setDistricts(districtData.districts);
		setBoundaries(geojson);
		setRecords(history);
		setPerformance(scores);
		setSelectedDistrict(districtData.districts[0]?.district_code ?? "");
		const latest = history.map((row) => row.month).sort().at(-1) ?? "2026-10";
		setSelectedMonth(latest);
		setLoading(false);
	  } catch (error) {
		if (!active) return;
		setError(error instanceof Error ? error.message : "Unable to connect to the BDI API. The backend may be waking up - please wait a moment.");
		setLoading(false);
	  }
	};
	void loadData();
	return () => { active = false; };
  }, []);

  const monthOptions = useMemo(() => Array.from(new Set(records.map((row) => row.month))).sort(), [records]);
  const districtsByCode = useMemo(() => new Map(districts.map((district) => [district.district_code, district])), [districts]);
  const selectedDistrictRecords = useMemo(
	() => records.filter((row) => row.district_code === selectedDistrict).sort((a, b) => a.month.localeCompare(b.month)),
	[records, selectedDistrict],
  );
  const selectedRecord = selectedDistrictRecords.find((row) => row.month === selectedMonth);
  const monthRows = useMemo(() => records.filter((row) => row.month === selectedMonth), [records, selectedMonth]);
  const observedRiskMap = useMemo(() => {
	const result: Record<string, DistrictRisk> = {};
	for (const row of monthRows) {
	  result[row.district_code] = {
		riskClass: row.spi3_class == null ? null : Math.min(row.spi3_class, 2),
		riskLabel: row.spi3_class == null ? "No SPI-3 reference" : RISK_NAMES[Math.min(row.spi3_class, 2)],
		spi3: row.spi3,
		districtName: row.district_name,
	  };
	}
	return result;
  }, [monthRows]);
  const mapValues = useMemo(() => {
	if (mapMode === "reference") return observedRiskMap;
	const result: Record<string, DistrictRisk> = {};
	for (const [code, prediction] of Object.entries(predictions)) {
	  const top = prediction.class_probabilities.find((item) => item.class_id === prediction.risk_class);
	  result[code] = {
		riskClass: prediction.risk_class,
		riskLabel: `Model reconstruction — ${prediction.risk_level}`,
		score: top?.probability,
		districtName: districtsByCode.get(code)?.district_name,
	  };
	}
	return result;
  }, [mapMode, observedRiskMap, predictions, districtsByCode]);
  useEffect(() => {
	if (!selectedDistrict) return;
	let active = true;
	setSoilLoading(true);
	getJson<SoilModelInfo & { records: SoilSeries[] }>(`/api/v1/soil-moisture?district_code=${encodeURIComponent(selectedDistrict)}&from_month=2015-04&to_month=2026-10`, 3)
	  .then((result) => {
		if (!active) return;
		setSoilSeries(result.records);
		setSoilModelInfo({
		  model: result.model,
		  training_years: result.training_years,
		  warning: result.warning,
		});
	  })
	  .catch(() => {
		if (!active) return;
		setSoilSeries([]);
		setSoilModelInfo(null);
	  })
	  .finally(() => { if (active) setSoilLoading(false); });
	return () => { active = false; };
  }, [selectedDistrict]);

  const runMapPredictions = useCallback(async () => {
	if (!selectedMonth) return;
	setPredictionLoading(true);
	setPredictions({});
	setError("");
	try {
	  await getJson<{ status: string }>("/health", 2);
	} catch {
	  setError("Backend API is warming up. Please wait a moment and try again.");
	  setPredictionLoading(false);
	  return;
	}
	const outcomes = await Promise.allSettled(districts.map(async (district) => {
	  const prediction = await postJson<Prediction>("/api/v1/predictions", {
		district_code: district.district_code,
		month: selectedMonth,
	  });
	  return [district.district_code, prediction] as const;
	}));
	const next: Record<string, Prediction> = {};
	for (const outcome of outcomes) {
	  if (outcome.status === "fulfilled" && outcome.value) next[outcome.value[0]] = outcome.value[1];
	}
	setPredictions(next);
	setPredictionLoading(false);
	if (Object.keys(next).length === 0) setError("No districts have enough stored feature coverage for model reconstruction in this month.");
  }, [districts, selectedMonth]);

  useEffect(() => {
	if (mapMode === "model") void runMapPredictions();
  }, [mapMode, selectedMonth, runMapPredictions]);

  const setMapView = (mode: "reference" | "model") => setMapMode(mode);

  const chartRows = useMemo(() => selectedDistrictRecords.map((row) => ({
	month: row.month,
	rain: row.precip_3m_mm,
	spi: row.spi3,
	smap: latestValue(row, "sm_surface_mean_rice_weighted_mean"),
  })), [selectedDistrictRecords]);
  const annualRows = useMemo(() => {
	const grouped = new Map<string, { year: string; rainTotal: number; rainCount: number; spiTotal: number; spiCount: number; records: number }>();
	for (const row of selectedDistrictRecords) {
	  const year = row.month.slice(0, 4);
	  const value = grouped.get(year) ?? { year, rainTotal: 0, rainCount: 0, spiTotal: 0, spiCount: 0, records: 0 };
	  if (row.precip_3m_mm != null) { value.rainTotal += row.precip_3m_mm; value.rainCount += 1; }
	  if (row.spi3 != null) { value.spiTotal += row.spi3; value.spiCount += 1; }
	  value.records += 1;
	  grouped.set(year, value);
	}
	return Array.from(grouped.values()).map((value) => ({
	  year: value.year,
	  meanRain: value.rainCount ? value.rainTotal / value.rainCount : null,
	  meanSpi: value.spiCount ? value.spiTotal / value.spiCount : null,
	  months: value.records,
	}));
  }, [selectedDistrictRecords]);
  const classCounts = useMemo(() => [0, 1, 2].map((classId) => ({
	name: RISK_NAMES[classId],
	count: monthRows.filter((row) => row.spi3_class != null && Math.min(row.spi3_class, 2) === classId).length,
  })), [monthRows]);
  const soilWeightedRows = useMemo(
	() => (performance?.soil_moisture_model.metrics_by_year ?? []).filter((row) => row.weighting === "rice_area_weighted"),
	[performance],
  );
  const latestSoilMetric = soilWeightedRows.at(-1);
  const latestSoilLabel = latestSoilMetric ? `${latestSoilMetric.year}${latestSoilMetric.year === 2026 ? "*" : ""}` : "";
  const spatialNestedRows = performance?.soil_moisture_model.spatial_nested_by_year ?? [];
  const anomalyRows = performance?.soil_moisture_model.anomaly_by_year ?? [];
  const anomalySpatialRows = performance?.soil_moisture_model.anomaly_spatial_metrics ?? [];
  const worstTemporalDistricts = performance?.soil_moisture_model.worst_temporal_districts ?? [];
  const worstSpatialDistricts = performance?.soil_moisture_model.worst_spatial_districts ?? [];
  const residualFindings = performance?.soil_moisture_model.temporal_residual_findings;
  const spatialFeatureRows = performance?.soil_moisture_model.spatial_feature_metrics ?? [];
  const permutationImportanceRows = performance?.soil_moisture_model.spatial_permutation_importance ?? [];
  const biasCorrectionRows = performance?.soil_moisture_model.bias_correction_metrics ?? [];
  const trainingDistrictResidualRows = performance?.soil_moisture_model.training_residual_by_district ?? [];
  const trainingMonthResidualRows = performance?.soil_moisture_model.training_residual_by_month ?? [];
  const trainingMoistureResidualRows = performance?.soil_moisture_model.training_residual_by_moisture ?? [];
  const temporalRiskRecalls = performance?.risk_model.temporal_holdout?.class_recall_by_year ?? [];
  const temporalRiskMetrics = performance?.risk_model.temporal_holdout?.metrics_by_year ?? [];

  if (loading) return <main className="loading-screen"><div className="loader" /><p>Loading Buriram research data…</p></main>;

  return (
	<main className="app-shell">
	  <aside className="sidebar">
		<a className="brand" href="#overview"><span className="brand-mark">BDI</span><span><strong>Buriram</strong><small>Drought Intelligence</small></span></a>
		<div className="sidebar-label">RESEARCH WORKSPACE</div>
		<nav className="side-nav">
		  <a className="active" href="#overview"><span>▦</span> Overview</a>
		  <a href="#map-section"><span>⌖</span> Drought map</a>
		  <a href="#district-section"><span>⌂</span> District analysis</a>
		  <a href="#model-section"><span>⌁</span> Model performance</a>
		</nav>
		<div className="sidebar-bottom"><span className="status-dot" /> API connected <small>Experimental · ไม่ใช่ระบบเตือนภัย</small></div>
	  </aside>

	  <section className="main-area" id="overview">
		<header className="topbar">
		  <div className="breadcrumb">Research dashboard <span>/</span> Buriram, Thailand</div>
		  <div className="top-actions"><span className="live-indicator">● Data loaded</span><span className="avatar">R</span></div>
		</header>

		<div className="content-wrap">
		  <section className="welcome-row">
			<div><div className="eyebrow">DISTRICT MONITORING · 2015—2026</div><h1>Buriram Drought Intelligence</h1><p>Explore rainfall, SPI-3 reference records, and experimental satellite-based risk estimates.</p></div>
			<div className="selection-controls">
			  <label>District<select value={selectedDistrict} onChange={(event) => setSelectedDistrict(event.target.value)}>{districts.map((district) => <option key={district.district_code} value={district.district_code}>{district.district_name}</option>)}</select></label>
			  <label>Map month<select value={selectedMonth} onChange={(event) => setSelectedMonth(event.target.value)}>{monthOptions.map((month) => <option key={month} value={month}>{month}</option>)}</select></label>
			  <button className="export-button" onClick={() => exportDistrictCsv(selectedDistrictRecords, soilSeries, selectedDistrictRecords[0]?.district_name ?? "district")} disabled={!selectedDistrictRecords.length}>Export CSV ↓</button>
			</div>
		  </section>

		  {error && <div className="error-banner" role="alert">{error}<button onClick={() => setError("")}>Dismiss</button></div>}
		  <div className="research-notice"><span>ⓘ</span><div><strong>Experimental research only · ไม่ใช่ระบบเตือนภัย (Not an early warning system)</strong><p>Observed SPI-3 references and same-month model reconstructions are shown separately. Results estimate satellite/climate references without field validation; probability scores are uncalibrated and must not be used for operational drought alerts.</p></div></div>

		  <section className="kpi-grid" aria-label="Selected district summary">
			<article className="kpi-card"><div className="kpi-top"><span>SPI-3 REFERENCE</span><span className="kpi-icon blue">◉</span></div><strong>{metric(selectedRecord?.spi3, 2)}</strong><small>{selectedMonth || "No month"} · CHIRPS-derived</small></article>
			<article className="kpi-card"><div className="kpi-top"><span>3-MONTH RAINFALL</span><span className="kpi-icon teal">⌁</span></div><strong>{metric(selectedRecord?.precip_3m_mm, 1)} <em>mm</em></strong><small>{selectedRecord?.district_name ?? "Selected district"}</small></article>
			<article className="kpi-card"><div className="kpi-top"><span>SMAP REFERENCE</span><span className="kpi-icon violet">◌</span></div><strong>{metric(latestValue(selectedRecord, "sm_surface_mean_rice_weighted_mean"), 3)}</strong><small>Surface soil moisture · satellite reference</small></article>
			<article className="kpi-card"><div className="kpi-top"><span>RISK LABEL</span><span className="kpi-icon amber">◇</span></div><strong className="risk-value">{selectedRecord?.spi3_class == null ? "No label" : RISK_NAMES[Math.min(selectedRecord.spi3_class, 2)]}</strong><small>Observed SPI-3 class, not model output</small></article>
		  </section>

		  <section className="panel map-panel" id="map-section">
			<div className="panel-heading"><div><div className="eyebrow">SPATIAL VIEW · {selectedMonth}</div><h2>Drought risk by district</h2><p>{mapMode === "reference" ? "Historical SPI-3 reference class derived from CHIRPS rainfall." : "Experimental same-month model reconstruction from satellite/climate features."}</p></div>
			  <div className="map-switch"><button className={mapMode === "reference" ? "selected" : ""} onClick={() => setMapView("reference")}>Observed reference</button><button className={mapMode === "model" ? "selected" : ""} onClick={() => setMapView("model")}>Model estimate</button></div>
			</div>
			<div className="map-wrap">{boundaries && <RiskMap boundaries={boundaries} values={mapValues} onDistrictSelect={setSelectedDistrict} />}{predictionLoading && <div className="map-overlay"><div className="loader small" /> Calculating estimates…</div>}</div>
			<div className="map-footer"><div className="legend"><span><i className="legend-low" /> Low / no drought</span><span><i className="legend-moderate" /> Moderate</span><span><i className="legend-high" /> Severe / extreme</span><span><i className="legend-nodata" /> No data / coverage</span></div><span className="map-source">{mapMode === "reference" ? `${monthRows.length} district records · SPI-3 reference` : `${Object.keys(predictions).length} model results · not a forecast`}</span></div>
			{mapMode === "model" && predictions[selectedDistrict] && <div className="probability-panel"><div className="probability-heading"><strong>{selectedDistrictRecords[0]?.district_name} · model class scores</strong><span>Uncalibrated scores, not calibrated probabilities</span></div>{predictions[selectedDistrict].class_probabilities.map((item) => <div className="probability-row" key={item.class_id}><span>{item.risk_level}</span><div className="probability-track"><i className={`class-${item.class_id}`} style={{ width: `${item.probability * 100}%` }} /></div><strong>{(item.probability * 100).toFixed(1)}%</strong></div>)}</div>}
		  </section>

		  <section className="analysis-grid" id="district-section">
			<article className="panel chart-panel"><div className="panel-heading compact"><div><div className="eyebrow">DISTRICT ANALYSIS · {selectedDistrictRecords[0]?.district_name ?? "—"}</div><h2>Rainfall &amp; SPI-3 history</h2><p>Monthly 3-month rainfall and CHIRPS-derived SPI-3 reference</p></div><span className="range-chip">2015–2026</span></div>
			  <div className="chart-area">{chartRows.length ? <ResponsiveContainer width="100%" height="100%"><ComposedChart data={chartRows} margin={{ top: 8, right: 12, bottom: 4, left: -12 }}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9ede8" /><XAxis dataKey="month" tick={{ fontSize: 10 }} interval={Math.max(0, Math.floor(chartRows.length / 9))} /><YAxis yAxisId="rain" tick={{ fontSize: 10 }} /><YAxis yAxisId="spi" orientation="right" domain={[-3, 3]} tick={{ fontSize: 10 }} /><Tooltip /><Legend /><Bar yAxisId="rain" dataKey="rain" name="Rainfall (mm / 3 months)" fill="#91c8ba" radius={[3, 3, 0, 0]} maxBarSize={16} /><Line yAxisId="spi" dataKey="spi" name="SPI-3 reference" stroke="#d27449" strokeWidth={2} dot={false} connectNulls /></ComposedChart></ResponsiveContainer> : <div className="empty-chart">No district records available.</div>}</div>
			</article>
			<article className="panel chart-panel"><div className="panel-heading compact"><div><div className="eyebrow">SOIL MOISTURE · {selectedDistrictRecords[0]?.district_name ?? "—"}</div><h2>Model estimate vs SMAP</h2><p>Monthly surface soil moisture series</p></div><span className="range-chip">2015–2026</span></div>
			  <div className="chart-area">{soilLoading ? <div className="empty-chart">Calculating soil-moisture model estimates…</div> : soilSeries.length ? <ResponsiveContainer width="100%" height="100%"><LineChart data={soilSeries} margin={{ top: 8, right: 10, bottom: 4, left: -12 }}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9ede8" /><XAxis dataKey="month" tick={{ fontSize: 10 }} interval={Math.max(0, Math.floor(soilSeries.length / 8))} /><YAxis tick={{ fontSize: 10 }} /><Tooltip /><Legend /><Line dataKey="predicted_surface_soil_moisture" name="Model estimate" stroke="#5d78b5" strokeWidth={2} dot={false} connectNulls /><Line dataKey="smap_reference_surface_soil_moisture" name="SMAP reference" stroke="#d7a747" strokeWidth={1.7} dot={false} connectNulls /></LineChart></ResponsiveContainer> : <div className="empty-chart">Soil-moisture model estimates are unavailable for this district or date range.</div>}</div>
			  <div className="chart-caption">{soilModelInfo ? `Serving model: ${soilModelInfo.model.replace(/_/g, " ")} · training ${soilModelInfo.training_years[0]}–${soilModelInfo.training_years.at(-1)}. ` : ""}{soilModelInfo?.warning ?? "Experimental estimate of the SMAP satellite reference; not field-measured soil moisture."} Validation scores below are separate evaluation runs, not scores for this individual district series.</div>
			</article>
		  </section>

		  <section className="analysis-grid history-grid" id="history-section">
			<article className="panel chart-panel"><div className="panel-heading compact"><div><div className="eyebrow">HISTORICAL ANALYSIS</div><h2>Year-over-year comparison</h2><p>Annual mean 3-month rainfall and SPI-3 for selected district</p></div><span className="range-chip">{annualRows.length} years</span></div>
			  <div className="chart-area">{annualRows.length ? <ResponsiveContainer width="100%" height="100%"><ComposedChart data={annualRows} margin={{ top: 8, right: 12, bottom: 4, left: -12 }}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9ede8" /><XAxis dataKey="year" tick={{ fontSize: 11 }} /><YAxis yAxisId="rain" tick={{ fontSize: 10 }} /><YAxis yAxisId="spi" orientation="right" domain={[-3, 3]} tick={{ fontSize: 10 }} /><Tooltip /><Legend /><Bar yAxisId="rain" dataKey="meanRain" name="Mean rainfall (mm / 3 months)" fill="#91c8ba" radius={[3, 3, 0, 0]} /><Line yAxisId="spi" dataKey="meanSpi" name="Mean SPI-3" stroke="#d27449" strokeWidth={2} /></ComposedChart></ResponsiveContainer> : <div className="empty-chart">No annual history available.</div>}</div>
			</article>
			<article className="panel class-panel"><div className="panel-heading compact"><div><div className="eyebrow">REFERENCE CLASS MIX · {selectedMonth}</div><h2>District distribution</h2><p>Observed SPI-3 categories (high combines severe and extreme)</p></div></div>
			  <div className="class-list">{classCounts.map((item, index) => <div className="class-row" key={item.name}><div className="class-label"><i className={`class-dot class-${index}`} />{item.name}<strong>{item.count}</strong></div><div className="class-track"><span className={`class-fill class-${index}`} style={{ width: `${monthRows.length ? item.count / monthRows.length * 100 : 0}%` }} /></div></div>)}<p className="class-note">Only reference labels are counted here. The map can be switched to model estimates above.</p></div>
			</article>
		  </section>

		  <section className="panel performance-panel" id="model-section"><div className="panel-heading"><div><div className="eyebrow">VALIDATION · EXPERIMENTAL MODELS</div><h2>Model performance</h2><p>Held-out metrics and grouped spatial cross-validation; targets are satellite-derived references, not field observations.</p></div><span className="range-chip">Research only</span></div>
			{!performance ? <div className="empty-chart">Model evaluation metrics are unavailable.</div> : <div className="performance-grid">
			  <div className="performance-block"><h3>Soil moisture · {performance.soil_moisture_model.serving_model}</h3><p className="metric-context">Serving model estimates SMAP anomalies relative to train-only district × month climatology · training data {performance.soil_moisture_model.training_years?.length ? `${performance.soil_moisture_model.training_years[0]}–${performance.soil_moisture_model.training_years.at(-1)}` : "2015–2023"} · rice-area weighted</p>{anomalyRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>Year</th><th>MAE</th><th>RMSE</th><th>Clim. RMSE</th><th>Anom r</th><th>n</th></tr></thead><tbody>{anomalyRows.map((row) => <tr key={row.year}><td>{row.year}{row.year === 2026 ? "*" : ""}</td><td>{metric(row.mae, 3)}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.climatology_rmse, 3)}</td><td>{metric(row.anomaly_correlation, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div>}<p className="metric-context" style={{ marginTop: 12 }}>Direct baseline · HistGradientBoosting temporal holdout vs SMAP reference</p>{latestSoilMetric && <div className="score-strip"><span><small>MAE ({latestSoilLabel})</small><strong>{metric(latestSoilMetric.mae, 3)}</strong></span><span><small>RMSE ({latestSoilLabel})</small><strong>{metric(latestSoilMetric.rmse, 3)}</strong></span><span><small>R² ({latestSoilLabel})</small><strong>{metric(latestSoilMetric.r2, 3)}</strong></span></div>}<div className="table-scroll"><table><thead><tr><th>Year</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Clim. RMSE</th><th>Anom r</th><th>n</th></tr></thead><tbody>{soilWeightedRows.map((row) => <tr key={row.year}><td>{row.year}{row.year === 2026 ? "*" : ""}</td><td>{metric(row.mae, 3)}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.r2, 3)}</td><td>{metric(row.month_climatology_rmse, 3)}</td><td>{metric(row.anomaly_pearson_r, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div>{spatialNestedRows.length > 0 && <><p className="metric-context" style={{ marginTop: 12 }}>Nested model selection · 5-fold held-out districts · rice-area weighted</p><div className="table-scroll"><table><thead><tr><th>Year</th><th>MAE</th><th>RMSE</th><th>R²</th><th>n</th></tr></thead><tbody>{spatialNestedRows.map((row) => <tr key={row.year}><td>{row.year}{row.year === 2026 ? "*" : ""}</td><td>{metric(row.mae, 3)}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.r2, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div></>}{anomalySpatialRows.length > 0 && <><p className="metric-context" style={{ marginTop: 12 }}>Nested anomaly spatial holdout · 5-fold outer / 4-fold inner district GroupKFold · 2015–2023</p><div className="table-scroll"><table><thead><tr><th>Model</th><th>RMSE</th><th>Anom r</th><th>n</th></tr></thead><tbody>{anomalySpatialRows.map((row) => <tr key={row.model}><td>{SOIL_SPATIAL_MODEL_NAMES[row.model] ?? row.model}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.anomaly_correlation, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div><p className="table-footnote">Both model configurations are selected within each outer training fold. Held-out districts use training-fold global month climatology because their district climatology is unavailable; this is separate from the 2024–2026 same-district temporal test.</p></>}{residualFindings && <p className="metric-context">Temporal residual review: mean error {metric(residualFindings.weighted_mean_error, 3)} (positive means overestimate); {residualFindings.absolute_error_over_0_05_count}/{residualFindings.sample_count} estimates have |error| &gt; 0.05 m³/m³.</p>}{worstTemporalDistricts.length > 0 && <><p className="metric-context">Largest temporal errors by district</p><div className="table-scroll"><table><thead><tr><th>District</th><th>RMSE</th><th>Mean error</th><th>n</th></tr></thead><tbody>{worstTemporalDistricts.map((row) => <tr key={row.district_name}><td>{row.district_name}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.me, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div></>}{worstSpatialDistricts.length > 0 && <><p className="metric-context">Largest spatial holdout errors by district</p><div className="table-scroll"><table><thead><tr><th>District</th><th>RMSE</th><th>Mean error</th><th>n</th></tr></thead><tbody>{worstSpatialDistricts.map((row) => <tr key={row.district_name}><td>{row.district_name}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.me, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div></>}{anomalySpatialRows.length > 0 && <p className="table-footnote">* 2026 includes January–October only. Spatial results are nested; temporal and spatial anomaly scores answer different generalization questions. All targets are SMAP L4 references, not field soil moisture.</p>}</div>
			  <div className="performance-block"><h3>Drought risk · {performance.risk_model.selected_model}</h3><p className="metric-context">Three classes derived from CHIRPS SPI-3 · five-fold district-grouped cross-validation on training years {performance.risk_model.training_years?.length ? `${performance.risk_model.training_years[0]}–${performance.risk_model.training_years.at(-1)}` : "2015–2023"} only</p><div className="score-strip"><span><small>Macro F1</small><strong>{metric(performance.risk_model.metrics.macro_f1, 3)}</strong></span><span><small>Balanced acc.</small><strong>{metric(performance.risk_model.metrics.balanced_accuracy, 3)}</strong></span><span><small>Accuracy</small><strong>{metric(performance.risk_model.metrics.accuracy, 3)}</strong></span></div><p className="metric-context">Majority baseline accuracy: {metric(performance.risk_model.metrics.majority_accuracy_baseline, 3)} · {performance.risk_model.metrics.sample_count} training rows with grouped out-of-fold predictions</p>
				<div className="matrix-wrap"><div className="matrix-title">Confusion matrix <span>Rows: observed · Columns: predicted</span></div><table className="matrix-table"><thead><tr><th></th><th>Low</th><th>Moderate</th><th>High*</th></tr></thead><tbody>{performance.risk_model.metrics.confusion_matrix.map((row, rowIndex) => <tr key={rowIndex}><th>{["Low", "Mod.", "High*"][rowIndex]}</th>{row.map((count, colIndex) => <td className={rowIndex === colIndex ? "matrix-diagonal" : ""} key={colIndex}>{count}</td>)}</tr>)}</tbody></table><p className="table-footnote">* The API groups severe and extreme SPI-3 drought into one high-risk class; it does not return separate severe/extreme scores. Scores are uncalibrated and not operationally validated.</p></div>
			  </div>
			</div>}
		  </section>
		  <section className="panel performance-panel" id="experiment-details"><div className="panel-heading"><div><div className="eyebrow">FOLLOW-UP VALIDATION</div><h2>Generalization, bias and feature experiments</h2><p>All correction parameters come from 2015–2023 training-only out-of-fold residuals. Final temporal results use the same untouched 2024–2026 holdout.</p></div><span className="range-chip">Research only</span></div>
			<div className="performance-grid">
			  <div className="performance-block"><h3>Spatial generalization · contiguous district blocks</h3><p className="metric-context">Five geographic blocks, held out one block at a time; train-only global-month climatology · 2015–2023</p>{spatialFeatureRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>Model</th><th>RMSE</th><th>Anom r</th></tr></thead><tbody>{spatialFeatureRows.map((row) => <tr key={row.model}><td>{SOIL_SPATIAL_EXPERIMENT_NAMES[row.model] ?? row.model}</td><td>{metric(row.rmse, 3)}</td><td>{metric(row.anomaly_correlation, 3)}</td></tr>)}</tbody></table></div>}<p className="metric-context" style={{ marginTop: 12 }}>Permutation importance · mean increase in anomaly RMSE</p>{permutationImportanceRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>Feature group</th><th>Δ RMSE</th><th>Δ r</th></tr></thead><tbody>{permutationImportanceRows.map((row) => <tr key={row.feature_group}><td>{row.feature_group}</td><td>{metric(row.mean_delta_anomaly_rmse, 4)}</td><td>{metric(row.mean_delta_anomaly_correlation, 3)}</td></tr>)}</tbody></table></div>}<p className="table-footnote">Positive Δ RMSE means error increased when that feature group was permuted, indicating useful signal. Source data are district-month aggregates; these are spatial-block proxy folds, not SMAP cell-level validation.</p></div>
			  <div className="performance-block"><h3>Prediction bias · train-only corrections</h3><p className="metric-context">Correction lookups use 2015–2023 year-held-out residuals; scores below are on untouched 2024–2026 rows.</p>{biasCorrectionRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>Correction</th><th>Mean error</th><th>RMSE</th></tr></thead><tbody>{biasCorrectionRows.map((row) => <tr key={row.correction}><td>{row.correction}</td><td>{metric(row.mean_error, 4)}</td><td>{metric(row.rmse, 4)}</td></tr>)}</tbody></table></div>}<p className="metric-context" style={{ marginTop: 12 }}>Training OOF residuals · by observed moisture level</p>{trainingMoistureResidualRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>Level</th><th>Mean error</th><th>RMSE</th><th>n</th></tr></thead><tbody>{trainingMoistureResidualRows.map((row) => <tr key={row.moisture_level}><td>{row.moisture_level}</td><td>{metric(row.mean_error, 4)}</td><td>{metric(row.rmse, 4)}</td><td>{row.n}</td></tr>)}</tbody></table></div>}<p className="metric-context" style={{ marginTop: 12 }}>Largest training OOF district residuals</p>{trainingDistrictResidualRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>District</th><th>Mean error</th><th>RMSE</th></tr></thead><tbody>{trainingDistrictResidualRows.map((row) => <tr key={row.district_name}><td>{row.district_name}</td><td>{metric(row.mean_error, 4)}</td><td>{metric(row.rmse, 4)}</td></tr>)}</tbody></table></div>}<p className="metric-context" style={{ marginTop: 12 }}>Highest training OOF monthly RMSE</p>{trainingMonthResidualRows.length > 0 && <div className="table-scroll"><table><thead><tr><th>Month</th><th>Mean error</th><th>RMSE</th></tr></thead><tbody>{[...trainingMonthResidualRows].sort((a, b) => b.rmse - a.rmse).slice(0, 3).map((row) => <tr key={row.month}><td>{new Date(2020, row.month - 1).toLocaleString("en", { month: "short" })}</td><td>{metric(row.mean_error, 4)}</td><td>{metric(row.rmse, 4)}</td></tr>)}</tbody></table></div>}<p className="table-footnote">Bias corrections remain experimental and are not promoted to the serving model.</p></div>
			  <div className="performance-block"><h3>Drought risk · Random Forest temporal holdout</h3><p className="metric-context">Trained on 2015–2023; evaluated separately in 2024–2026 · class 2 combines severe/extreme SPI-3 drought</p>{temporalRiskMetrics.length > 0 && <div className="table-scroll"><table><thead><tr><th>Year</th><th>Accuracy</th><th>Macro recall</th><th>n</th></tr></thead><tbody>{temporalRiskMetrics.map((row) => <tr key={row.year}><td>{row.year}{row.year === "2026" ? "*" : ""}</td><td>{metric(row.accuracy, 3)}</td><td>{metric(row.macro_recall, 3)}</td><td>{row.n}</td></tr>)}</tbody></table></div>}{temporalRiskRecalls.length > 0 && <div className="table-scroll"><table><thead><tr><th>Year</th><th>Class</th><th>Support</th><th>Recall</th></tr></thead><tbody>{temporalRiskRecalls.map((row) => <tr key={`${row.year}-${row.class_id}`}><td>{row.year}{row.year === "2026" ? "*" : ""}</td><td>{row.class_name}</td><td>{row.n}</td><td>{metric(row.recall, 3)}</td></tr>)}</tbody></table></div>}<p className="table-footnote">High-risk recall is undefined in 2024–2025 because no high-risk samples occurred; in 2026 it is 0.000 on 12 cases. 2026 covers January–October only. CHIRPS-derived target; not field-verified drought impact.</p></div>
			</div>
		  </section>
		  <footer className="page-footer"><span>Buriram Drought Intelligence · Research dashboard</span><span>Data: GEE exports · CHIRPS SPI-3 · SMAP reference</span></footer>
		</div>
	  </section>
	</main>
  );
}
