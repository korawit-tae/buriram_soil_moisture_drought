import type { Metadata } from "next";
import "leaflet/dist/leaflet.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "Buriram Drought Intelligence | BDI",
  description: "Research dashboard for district-level drought risk, rainfall, SPI-3 and soil moisture in Buriram, Thailand.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
	<html lang="en">
	  <body>{children}</body>
	</html>
  );
}
