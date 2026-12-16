"use client";

import { GeoJSON, MapContainer, TileLayer } from "react-leaflet";
import type { Feature, FeatureCollection } from "geojson";
import type { Layer, PathOptions } from "leaflet";

export type DistrictRisk = {
  riskClass: number | null;
  riskLabel?: string;
  score?: number;
  spi3?: number | null;
  districtName?: string;
};

type Props = {
  boundaries: FeatureCollection;
  values: Record<string, DistrictRisk>;
  onDistrictSelect: (code: string) => void;
};

const colors: Record<number, string> = { 0: "#3e8b62", 1: "#e4ad43", 2: "#d66e4b", 3: "#a83f3b" };

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (character) => ({
	"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
  })[character] ?? character);
}

export default function RiskMap({ boundaries, values, onDistrictSelect }: Props) {
  const style = (feature?: Feature): PathOptions => {
	const code = String(feature?.properties?.shapeID ?? "");
	const riskClass = values[code]?.riskClass;
	return {
	  color: "#f8f6ef",
	  weight: 1.4,
	  fillColor: riskClass === null || riskClass === undefined ? "#d8ded8" : colors[riskClass] ?? colors[2],
	  fillOpacity: 0.78,
	};
  };

  const onEachFeature = (feature: Feature, layer: Layer) => {
	const code = String(feature.properties?.shapeID ?? "");
	const name = String(feature.properties?.shapeName ?? values[code]?.districtName ?? "District");
	const value = values[code];
	const riskText = value?.riskLabel ?? (value?.riskClass === null || value?.riskClass === undefined ? "No data" : `Class ${value.riskClass}`);
	const scoreText = value?.score === undefined ? "" : `<br/>Highest class score: ${(value.score * 100).toFixed(1)}%`;
	const spiText = value?.spi3 == null ? "" : `<br/>Reference SPI-3: ${value.spi3.toFixed(2)}`;
	layer.bindPopup(`<strong>${escapeHtml(name)}</strong><br/>${escapeHtml(riskText)}${scoreText}${spiText}`);
	layer.on({ click: () => onDistrictSelect(code) });
  };

  return (
	<MapContainer center={[14.9, 103.0]} zoom={8} scrollWheelZoom={false} className="risk-map">
	  <TileLayer
		attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
		url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
	  />
	  <GeoJSON key={JSON.stringify(values)} data={boundaries} style={style} onEachFeature={onEachFeature} />
	</MapContainer>
  );
}
