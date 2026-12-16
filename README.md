# Buriram Drought Intelligence (BDI)

ระบบงานวิจัยและ Dashboard เพื่อประมาณความชื้นดินเชิงพื้นที่และประเมินความเสี่ยงภัยแล้งในพื้นที่นาข้าวจังหวัดบุรีรัมย์ โดยใช้ข้อมูลดาวเทียมและการเรียนรู้ของเครื่อง

> ผลลัพธ์ในโครงการเป็นบททดลองช่วงเดียวกัน (same-month nowcasting/reconstruction) ไม่ใช่ระบบพยากรณ์ล่วงหน้า และไม่ได้รับการตรวจยืนยันจากภาคสนาม

## 1. Project Overview — BDI คืออะไร

**Buriram Drought Intelligence (BDI)** เป็นชุด pipeline วิจัยแบบ end-to-end ที่ครอบคลุมตั้งแต่การส่งออกข้อมูลผ่าน Google Earth Engine (GEE), การประมวลผล GeoTIFF, การสร้างตารางรายอำเภอ-รายเดือน, การฝึกและทดสอบโมเดล, ไปจนถึง API และหน้า Dashboard

- พื้นที่หลัก: จังหวัดบุรีรัมย์ ประเทศไทย
- หน่วยพื้นที่: 23 อำเภอ และ `BOUNDARY_UNALLOCATED` สำหรับพื้นที่นอกขอบเขตอำเภอ
- หน่วยเวลา: รายเดือน ระหว่าง 2021–2026
- โมเดลความชื้นดิน: `HistGradientBoostingRegressor`
- โมเดลความเสี่ยงแล้ง: Random Forest / HistGradientBoosting สำหรับการจัดกลุ่ม CHIRPS-derived SPI-3 และแบบทดสอบ binary drought
- กรอบโครงงาน: ข้อมูล GeoTIFF → ตาราง district-month → ML evaluation → FastAPI → Next.js Dashboard

## 2. Research Objectives — วัตถุประสงค์งานวิจัย

1. ประมาณความชื้นดินผิวรายอำเภอในพื้นที่นาข้าวด้วยตัวแปรดาวเทียมและภูมิอากาศ
2. เปรียบเทียบผลอนุกรมเวลากับข้อมูลอ้างอิง SMAP และประเมินผลด้วย temporal, spatial holdout และ spatial cross-validation
3. คำนวณ SPI-3 จาก CHIRPS v3 และสร้างฉลาก meteorological drought รายอำเภอ
4. ฝึกโมเดลจัดระดับความเสี่ยงแล้งโดยไม่ใช้ตัวแปรที่เกิดจาก CHIRPS/SPI เพื่อป้องกัน target leakage
5. สร้าง Dashboard สำหรับสำรวจแผนที่ ความชื้นดิน ประวัติฝน/SPI-3 และผลตรวจสอบโมเดล

## 3. Study Area — แผนที่และ 23 อำเภอ

![Buriram province district risk map](09_results/spi3_district_risk_figures/spi3_district_drought_frequency_maps.png)

ขอบเขตจังหวัดและอำเภอใช้ geoBoundaries Thailand ADM1/ADM2 และติดรหัสจังหวัด `TH-31` ตำแหน่งโครงการตั้งกริดส่งออก 500 เมตรตามข้อมูลใน `01_boundaries/buriram_district_boundaries.geojson`

| ลำดับ | อำเภอ | ลำดับ | อำเภอ |
|---:|---|---:|---|
| 1 | Ban Dan | 13 | Na Pho |
| 2 | Ban Kruat | 14 | Nang Rong |
| 3 | Ban Mai Chaiyaphot | 15 | Non Din Daeng |
| 4 | Chaloem Phra Kiat | 16 | Non Suwan |
| 5 | Chamni | 17 | Nong Hong |
| 6 | Huai Rat | 18 | Nong Ki |
| 7 | Khaen Dong | 19 | Pakham |
| 8 | Khu Mueang | 20 | Phlapphla Chai |
| 9 | Krasang | 21 | Phutthaisong |
| 10 | Lahan Sai | 22 | Prakhon Chai |
| 11 | Lam Plai Mat | 23 | Satuek |
| 12 | Mueang Buri Ram | | |

## 4. Data Sources — แหล่งข้อมูล

| แหล่งข้อมูล | GEE collection | ตัวแปรหลัก | ความละเอียด/ความถี่ |
|---|---|---|---|
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | VV, VH, linear VV/VH ratio, VV-VH | Radar, รายวัน; monthly composite |
| Sentinel-2 SR | `COPERNICUS/S2_SR_HARMONIZED` | B2, B3, B4, B8, B11, B12, SCL, NDVI, NDMI, EVI, LSWI | 10–60 m, masked และ monthly composite |
| SMAP L4 | `NASA/SMAP/SPL4SMGP/008` | Surface soil moisture, root-zone soil moisture | ประมาณ 11 km; 3-hourly images |
| CHIRPS v3 | `UCSB-CHC/CHIRPS/V3/DAILY_SAT` และ `DAILY_RNL` | ฝนรายวัน, rainfall 30/60/90 วัน | ประมาณ 5.566 km; รายวัน |
| ERA5-Land | `ECMWF/ERA5_LAND/DAILY_AGGR` | อุณหภูมิ, soil temperature, evaporation | ประมาณ 11 km; รายวัน |
| SRTM | `USGS/SRTMGL1_003` | Elevation, slope | 30 m; ข้อมูลคงที่ |
| SEAM-Rice10 | Science Data Bank | ปีนาข้าว 2021–2024, DOI `10.57760/sciencedb.015nt` | 10 m |
| ขอบเขตการปกครอง | geoBoundaries | จังหวัดและ 23 อำเภอ | Polygon vector |

รายละเอียดรุ่นข้อมูลและช่วงเวลาสรุปไว้ใน `00_metadata/dataset_catalog.csv`

## 5. Methodology — Data Processing และ ML Pipeline

### 5.1 Data processing

1. Clip และ mask ขอบเขตจังหวัดบุรีรัมย์ใน EPSG:4326
2. เลือกและ composite Sentinel-1, Sentinel-2, SMAP, CHIRPS และ ERA5-Land รายเดือน
3. Sentinel-1: คำนวณ linear VV/VH ratio และผลต่าง dB
4. Sentinel-2: mask cloud/shadow ด้วย SCL class 4, 5 และ 6 จากนั้นคำนวณ NDVI, NDMI, EVI และ LSWI
5. ERA5-Land: แปลงอุณหภูมิเป็น Celsius และ evaporation เป็น mm
6. Average-resample Rice Mask ไปยังกริดและคำนวณ rice-area-weighted mean รายอำเภอ-รายเดือน
7. ใช้ mask ปี 2021–2024 สำหรับแต่ละปี และ mask ปี 2024 เป็น fixed reference ในปี 2025–2026
8. ใส่ NoData `-9999` และเก็บ coverage/count ของทุกแหล่งข้อมูลไว้ในตาราง

### 5.2 Soil-moisture ML pipeline

- Target: `sm_surface_mean_rice_weighted_mean` จาก SMAP
- Features: Sentinel-1/2, rainfall windows, temperature, evaporation และ cyclic month
- Temporal split: train 2021–2023; holdout 2024, 2025 และ 2026
- Spatial cross-validation: 5-fold `GroupKFold` ตามอำเภอ
- Missing Sentinel-2: เก็บเป็น NaN และให้ `HistGradientBoostingRegressor` จัดการ
- Baseline: training mean

### 5.3 Drought-risk ML pipeline

- Target: SPI-3 ที่คำนวณด้วย gamma distribution จาก CHIRPS-3month rainfall บนช่วงอ้างอิง 1981–2020
- Binary drought: SPI-3 <= -1.0
- Three-level target: low/moderate/high พร้อมรวม severe/extreme ตามปริมาณข้อมูล training
- Training: 2021–2023 และ 5-fold district `GroupKFold`
- Holdout: 2024–2026
- Predictors ต้องไม่รวม CHIRPS, rainfall windows, SPI หรือ SMAP เพื่อป้องกัน target leakage
- Model probabilities จาก classifier ไม่ได้รับการ calibrate

## 6. Experimental Results — ตารางผล Regression และ Classification

### 6.1 Soil-moisture regression — temporal holdout

คะแนนรายเดือนเฉลี่ยแบบถ่วงน้ำหนักพื้นที่นาข้าว (volume fraction m³/m³)

| ปี | ตัวอย่าง | ME | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| 2024 | 276 | +0.0443 | 0.0538 | 0.0631 | 0.455 |
| 2025 | 276 | +0.0089 | 0.0416 | 0.0526 | 0.739 |
| 2026 | 230 | +0.0342 | 0.0479 | 0.0577 | 0.504 |

ผลจาก nested spatially-selected model มีรายละเอียดเพิ่มเติมที่:

- `09_results/soil_moisture_regression/nested_model_benchmark/outer_spatial_pooled_metrics.csv`
- `09_results/soil_moisture_regression/spatial_cross_validation/spatial_cross_validation_metrics.csv`
- `09_results/soil_moisture_regression/spatial_holdout/spatial_holdout_metrics.csv`

> ME เป็น pred minus SMAP; ค่าบวกหมายถึงการประมาณสูงกว่าข้อมูลอ้างอิงเฉลี่ย และ 2026 เป็นข้อมูลช่วงยังไม่ครบทั้งปี

### 6.2 Binary SPI-3 drought classification

โครงแบบ nested district-grouped validation: ประเมิน drought เมื่อ SPI-3 <= -1 โดย held-out district-year

| ปี | ตัวอย่าง | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 276 | 0.659 | 0.455 | 0.063 | 0.208 | 0.096 | 0.632 |
| 2025 | 276 | 0.866 | 0.662 | 0.344 | 0.407 | 0.373 | 0.854 |
| 2026 | 230 | 0.752 | 0.536 | 0.308 | 0.170 | 0.219 | 0.540 |

ผลสำคัญ:

- 2025 มีผล balanced accuracy และ drought F1 สูงสุดในสามปีนี้
- Accuracy สูงมีผลประโยชน์จำกัดเนื่องจาก prevalence ของ drought ต่ำกว่าคลาสปกติ
- ตัวเลขอ้างอิง CHIRPS-derived SPI-3 ไม่ใช่ผลกระทบการเกษตรหรือ ground truth จากภาคสนาม

รายละเอียด: `09_results/spi3_drought_classification/binary_drought_experiment/`

### 6.3 ผลภาพ Drought-risk

![SPI-3 predicted drought frequency](09_results/spi3_district_risk_figures/spi3_predicted_district_drought_frequency_maps.png)

![Predicted class map 2026-10](09_results/spi3_district_risk_figures/spi3_predicted_class_map_2026_10.png)

## 7. Dashboard Screenshots — ภาพหน้าจอระบบ

![BDI dashboard](docs/screenshots/dashboard.png)

หน้าจอหลักประกอบด้วยแผนที่อำเภอ ประวัติฝน/SPI-3 การประเมินความชื้นดิน และผลประสิทธิภาพโมเดล รายละเอียด API และหน้า Dashboard อยู่ใน:

- `bdi-backend/README.md`
- `bdi-frontend/README.md`

## 8. Installation — วิธีติดตั้งและใช้งาน

### Requirements

- Python 3.11 หรือใหม่กว่า
- Node.js 20 หรือใหม่กว่า
- Google Earth Engine project สำหรับสร้าง/ส่งออกข้อมูลใหม่
- Windows PowerShell

### 8.1 Backend

```powershell
Set-Location .\bdi-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m scripts.import_data
python -m scripts.train_risk_model
uvicorn app.main:app --reload
```

Swagger UI: <http://127.0.0.1:8000/docs>  
Health: <http://127.0.0.1:8000/health>

### 8.2 Frontend

```powershell
Set-Location ..\bdi-frontend
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

เปิด Dashboard ที่ <http://localhost:3000>

Environment variables สำคัญ:

- `NEXT_PUBLIC_BDI_API_URL`: URL ของ FastAPI
- `BDI_DATABASE_PATH`: ที่อยู่ SQLite
- `BDI_MODEL_PATH`: ที่อยู่ drought classifier
- `BDI_DISTRICT_GEOJSON`: ที่อยู่ district GeoJSON
- `BDI_CORS_ORIGINS`: origin ที่อนุญาตสำหรับ frontend

### 8.3 Reproduce research outputs

```powershell
python gee_full_export.py --project YOUR_GEE_PROJECT
python build_district_month_table.py
python train_soil_moisture_regression.py
python run_spatial_cross_validation.py
python run_spi3_drought_classification.py
python run_spi3_binary_drought_experiment.py
```

## 9. Limitations — ข้อจำกัด

- SMAP เป็น satellite-model soil-moisture reference ไม่ใช่การวัดความชื้นในดินภาคสนาม
- CHIRPS-derived SPI-3 ไม่ได้พิสูจน์อันตรายต่อพืชผล องค์กรหรือขนาดความเสียหายทางเกษตร
- การทำนายใช้ feature รายเดือนเดียวกันกับเดือนเป้าหมาย จึงเป็น nowcast/reconstruction ไม่ใช่ forecast
- ปี 2025–2026 ใช้ rice mask ปี 2024 คงที่ และ 2026 ยังเป็นข้อมูลไม่ครบทั้งปี
- Sentinel-2 อาจไม่มี observation ในบางเดือนและมีการเก็บ missing ไม่เติมด้วยศูนย์
- ตาราง district-month ไม่ใช่พิกเซลอิสระ สมุดรูปสังเกตแต่ละอำเภอเชื่อมโยงทางพื้นที่และเวลา
- 1981–2020 baseline ของ SPI มี 40 ปี ซึ่งสั้นกว่า 50 ปีที่เอกสารมาตรฐานแนะนำ จึงมี baseline sensitivity 1991–2020
- Class probabilities ยังไม่ถูก calibrate และไม่ควรใช้สำหรับคำเตือนภัยแล้งเชิงปฏิบัติการ
- ข้อจำกัดและข้อกังวลเกี่ยวกับข้อมูลตรวจสอบเชิงอิสระรวบรวมไว้ใน `DATA_VALIDATION_REPORT.md` และเอกสารวิเคราะห์ผล

## 10. References — แหล่งข้อมูลและเอกสารอ้างอิง

1. Google Earth Engine Datasets: `https://developers.google.com/earth-engine/datasets`
2. SMAP L4: `https://developers.google.com/earth-engine/datasets/catalog/NASA_SMAP_SPL4SMGP_008`
3. Sentinel-1: `https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD`
4. Sentinel-2: `https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED`
5. CHIRPS v3 Daily Reanalysis: `https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_DAILY_RNL`
6. ERA5-Land Daily Aggregated: `https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR`
7. World Meteorological Organization (2012), *Standardized Precipitation Index User Guide*, WMO-No. 1090.
8. Climate Data Guide: Standardized Precipitation Index, `https://climatedataguide.ucar.edu/climate-data/standardized-precipitation-index-spi`
9. SEAM-Rice10, Science Data Bank, DOI: `10.57760/sciencedb.015nt`
10. geoBoundaries Thailand ADM1/ADM2 boundary datasets
11. `DATA_VALIDATION_REPORT.md`
12. `Buriram_Research_Full_Data_Extraction_2021-2026.md`
13. `RESULTS_DISCUSSION_LIMITATIONS_DRAFT_TH.md`
