# คู่มือดึงข้อมูลวิจัยทั้งหมด (2021–2026)

## หัวข้อวิจัย
**การประมาณความชื้นในดินและการประเมินความเสี่ยงภัยแล้งเชิงพื้นที่ในพื้นที่นาข้าวรายอำเภอ จังหวัดบุรีรัมย์ โดยใช้ข้อมูลดาวเทียมและการเรียนรู้ของเครื่อง**

*Soil Moisture Estimation and Spatial Drought Risk Assessment in Rice-Growing Areas at the District Level in Buriram Province Using Satellite Data and Machine Learning*

- พื้นที่ศึกษา: จังหวัดบุรีรัมย์ ประเทศไทย
- หน่วยรายงานผล: พื้นที่นาข้าวรายอำเภอ
- ช่วงเวลาเป้าหมาย: 1 มกราคม 2021 – 31 ธันวาคม 2026
- เครื่องมือ: Google Earth Engine (GEE) และ Python
- หน่วยเวลาหลัก: รายเดือน (Monthly Composite)

> **หลักการ:** เก็บข้อมูลภาพเชิงพื้นที่เป็น GeoTIFF เป็นหลัก แล้วสร้าง CSV สำหรับตารางพิกเซล/เดือนและสรุปรายอำเภอ ไม่ควรแปลงภาพทุกพิกเซลทุกวันเป็น CSV ตั้งแต่ต้น

---

# 1. ข้อมูลทั้งหมดที่ต้องดึง

## 1.1 ขอบเขตจังหวัดและอำเภอ

| ข้อมูล | รายละเอียด | รูปแบบ |
|---|---|---|
| ขอบเขตจังหวัดบุรีรัมย์ | Polygon จังหวัด | GPKG / SHP |
| ขอบเขตอำเภอ | Polygon ทุกอำเภอ | GPKG / SHP |
| รหัสอำเภอ | `district_code`, `district_name` | CSV |

แหล่งข้อมูลที่พิจารณา: GADM, FAO GAUL หรือขอบเขตทางการของหน่วยงานไทย เลือกแหล่งหลักเพียงแหล่งเดียวและบันทึกเวอร์ชัน

ไฟล์ผลลัพธ์:
- `buriram_province_boundary.gpkg`
- `buriram_district_boundaries.gpkg`
- `district_codes.csv`

## 1.2 พื้นที่นาข้าว (Rice Mask)

| ข้อมูล | รายละเอียด | รูปแบบ |
|---|---|---|
| Rice Mask | พิกเซลนาข้าว/ไม่ใช่นาข้าว | GeoTIFF |
| Rice area by district | พื้นที่นาข้าวรวมรายอำเภอ พร้อมแถวพื้นที่ที่จัดสรรไม่ได้จากความไม่ตรงกันของขอบเขต | CSV |

**แหล่งข้อมูลที่ใช้:** SEAM-Rice10, Science Data Bank, DOI [10.57760/sciencedb.015nt](https://doi.org/10.57760/sciencedb.015nt), CC BY 4.0. แผนที่ประเทศไทยมีรายปีถึง 2024; ค่า 1 = นาข้าว, 0 = ไม่ใช่นาข้าว. ความถูกต้องรวม 87.09% เป็นค่าระดับ dataset ไม่ใช่การตรวจภาคสนามเฉพาะบุรีรัมย์

ไฟล์ผลลัพธ์:
- `rice_mask_2021.tif`–`rice_mask_2024.tif` เป็นแผนที่รายปีที่ clip จากแผนที่ประเทศไทยตาม polygon จังหวัดบุรีรัมย์; NoData 255 อยู่นอกจังหวัด
- `rice_mask_reference_year_2024.tif` เป็นข้อมูลอ้างอิงคงที่ของปี 2024 เท่านั้น ไม่ใช่พื้นที่ปลูกจริงปี 2025 หรือ 2026
- `rice_area_by_district.csv` มีสรุปปี 2021–2024 พร้อมแถว `BOUNDARY_UNALLOCATED`; รายละเอียดแหล่งและ file IDs อยู่ใน `02_rice_mask/seam_rice10_download_manifest.csv`

## 1.3 SMAP L4 — Target / Reference Soil Moisture

**GEE Collection:** `NASA/SMAP/SPL4SMGP/008`

| Band / ตัวแปร | รายละเอียด | บทบาท |
|---|---|---|
| `sm_surface` | ความชื้นดินชั้นผิว | Target หลักที่แนะนำ |
| `sm_rootzone` | ความชื้นดินบริเวณเขตราก | Target แยกหรือข้อมูลประกอบ |
| Quality / uncertainty fields | ธงคุณภาพหรือความไม่แน่นอนที่มีใน collection | คัดกรองคุณภาพ |

SMAP L4 เป็นผลิตภัณฑ์กริดความละเอียดค่อนข้างหยาบ (ประมาณ 9 km) และมีข้อมูลย่อยราย 3 ชั่วโมง ต้องตรวจ Band name, unit, scale, quality flag และช่วงเวลาจริงใน Catalog ก่อน Export

ไฟล์ผลลัพธ์:
- `smap_surface_monthly_YYYY_MM.tif`
- `smap_rootzone_monthly_YYYY_MM.tif`
- `smap_pixel_monthly.csv`

CSV columns:
`date, pixel_id, latitude, longitude, sm_surface_mean, sm_surface_median, sm_rootzone_mean, valid_obs_count, quality_flag`

**ข้อจำกัด:** SMAP ไม่ใช่ค่าตรวจวัดภาคสนามระดับแปลงนา หากใช้เป็น Target โมเดลจะประมาณค่าที่สอดคล้องกับ SMAP ไม่ได้พิสูจน์ความแม่นยำระดับแปลงนาโดยอัตโนมัติ

## 1.4 Sentinel-1 GRD — Radar Predictors

**GEE Collection:** `COPERNICUS/S1_GRD`

| ตัวแปร | รายละเอียด |
|---|---|
| VV | Backscatter co-polarization |
| VH | Backscatter cross-polarization |
| VV/VH | อัตราส่วนที่คำนวณจาก VV และ VH |
| VV − VH | ผลต่างที่คำนวณได้ |
| acquisition date | วันที่รับภาพ |
| orbit / pass | ข้อมูลวงโคจร/ทิศทางการผ่าน (ใช้ควบคุมความสม่ำเสมอเมื่อเหมาะสม) |

การประมวลผล:
1. เลือก IW mode และ polarization VV/VH
2. ควบคุม orbit/pass ให้สม่ำเสมอเท่าที่ทำได้
3. สร้าง monthly composite (เช่น median)
4. บันทึกจำนวนภาพที่ใช้ในแต่ละเดือน

ไฟล์ผลลัพธ์:
- `sentinel1_vv_monthly_YYYY_MM.tif`
- `sentinel1_vh_monthly_YYYY_MM.tif`
- `sentinel1_features_monthly.csv`

CSV columns:
`date, pixel_id, latitude, longitude, vv_db, vh_db, vv_vh_ratio, vv_minus_vh, image_count`

## 1.5 Sentinel-2 Surface Reflectance — Optical Predictors

**GEE Collection:** `COPERNICUS/S2_SR_HARMONIZED`

Bands ที่ต้องเก็บ:

| Band | ความหมาย | ใช้ทำอะไร |
|---|---|---|
| B2 | Blue | Spectral predictor / EVI |
| B3 | Green | Spectral predictor / water index |
| B4 | Red | NDVI |
| B8 | Near Infrared | NDVI, NDMI |
| B11 | SWIR 1 | NDMI / LSWI |
| B12 | SWIR 2 | Spectral predictor |

ข้อมูลประกอบ: SCL หรือ Cloud Probability สำหรับ Cloud/Shadow Mask, วันที่รับภาพ และจำนวนพิกเซลที่ valid

ดัชนีที่คำนวณ:
- `NDVI = (B8 - B4) / (B8 + B4)`
- `NDMI = (B8 - B11) / (B8 + B11)`
- `EVI = 2.5 * (B8 - B4) / (B8 + 6*B4 - 7.5*B2 + 1)` (ตรวจ scale ของ reflectance ก่อนคำนวณ)
- `LSWI = (NIR - SWIR) / (NIR + SWIR)` (ระบุให้ชัดว่าใช้ B8 และ B11)
- หากใช้ NDWI ให้ระบุสูตรและอย่าเรียกสลับกับ LSWI

ไฟล์ผลลัพธ์:
- `sentinel2_bands_monthly_YYYY_MM.tif`
- `sentinel2_indices_monthly_YYYY_MM.tif`
- `sentinel2_features_monthly.csv`

CSV columns:
`date, pixel_id, latitude, longitude, b2, b3, b4, b8, b11, b12, ndvi, ndmi, evi, lswi, valid_obs_count`

**ข้อควรระวัง:** ต้องเก็บ valid observation count และห้ามเติมค่าที่ไม่มีโดยไม่บันทึกวิธีเติม

## 1.6 CHIRPS v3 — Rainfall

**GEE Collection:** `UCSB-CHC/CHIRPS/V3/DAILY_SAT`

ตัวแปรที่ต้องเก็บ:
- Daily precipitation (mm/day)
- Monthly precipitation total (mm/month)
- Rolling 30-day rainfall
- Rolling 60-day rainfall
- Rolling 90-day rainfall
- Rainfall anomaly / standardized anomaly (คำนวณภายหลังโดยกำหนด baseline)

ไฟล์ผลลัพธ์:
- `chirps_daily_YYYY.tif` หรือ export แบ่งเดือน
- `chirps_monthly_YYYY.tif`
- `chirps_rainfall_monthly.csv`

CSV columns:
`date, pixel_id, latitude, longitude, rainfall_mm, rainfall_30d_mm, rainfall_60d_mm, rainfall_90d_mm`

ใช้ CHIRPS v3 satellite product ให้สม่ำเสมอทั้งช่วงเวลา และตรวจวันเริ่ม/สิ้นสุดกับ Band ใน Catalog ก่อนดึงจริง

## 1.7 ERA5-Land — Climate / Evaporative Demand

**GEE Collection:** `ECMWF/ERA5_LAND/DAILY_AGGR`

ตัวแปรที่ควรตรวจสอบและเก็บ:
- 2 m air temperature
- Soil temperature (เลือกชั้นความลึกที่มีและอธิบาย)
- Potential evaporation
- Total evaporation
- ตัวแปรอื่นเฉพาะเมื่อมีเหตุผลทางวิชาการและข้อมูลสม่ำเสมอ

การสรุป:
- Temperature: ค่าเฉลี่ยรายเดือน และอาจเก็บค่าสูงสุดรายเดือน
- Evaporation: รวมรายเดือนหรือสรุปตามนิยามของ Band
- สร้าง anomaly หลังตรวจหน่วยและกำหนด baseline

ไฟล์ผลลัพธ์:
- `era5land_monthly_YYYY_MM.tif`
- `era5land_climate_monthly.csv`

CSV columns:
`date, pixel_id, latitude, longitude, temperature_c_mean, temperature_c_max, soil_temperature, potential_evaporation, total_evaporation`

**ข้อควรระวัง:** ตรวจ Band name, unit, scale และ sign convention จาก Catalog; Temperature อาจเป็น Kelvin ต้องแปลงเป็น °C ส่วน evaporation อาจมีเครื่องหมาย/นิยามเฉพาะ ห้ามตีความโดยไม่ตรวจสอบ

## 1.8 SRTM DEM — Terrain

**GEE Collection:** `USGS/SRTMGL1_003`

ตัวแปร:
- Elevation (m)
- Slope (degree) คำนวณจาก DEM

เป็นข้อมูลคงที่ ไม่ต้องดึงซ้ำทุกเดือนหรือทุกปี

ไฟล์ผลลัพธ์:
- `srtm_elevation.tif`
- `srtm_slope.tif`
- `terrain_by_pixel.csv`

CSV columns:
`pixel_id, latitude, longitude, elevation_m, slope_deg`

## 1.9 ข้อมูลตรวจสอบอิสระ (Independent Validation)

ค้นหาข้อมูลจากสถานีตรวจวัดดินหรือชุดข้อมูลภาคสนาม:
- Soil moisture (volumetric water content)
- วันที่และเวลา
- ความลึกของการวัด (cm)
- พิกัดสถานี
- เครื่องมือ/วิธีตรวจวัด
- Quality flag

อาจค้นหาข้อมูลจากหน่วยงานด้านทรัพยากรน้ำ อุตุนิยมวิทยา เกษตร และงานวิจัยที่เผยแพร่ข้อมูลเปิด รวมถึงข้อมูลฝนจากสถานีเพื่อใช้ตรวจสอบ CHIRPS

ไฟล์ผลลัพธ์ (ถ้าพบ):
- `ground_soil_moisture_validation.csv`
- `rain_gauge_validation.csv`

หากไม่มีข้อมูลภาคสนาม ต้องระบุข้อจำกัดและประเมินกับ SMAP/ผลิตภัณฑ์อ้างอิงอย่างตรงไปตรงมา ห้ามเรียกการเปรียบเทียบกับ SMAP ว่าเป็น independent field validation

---

# 2. รายการ CSV ทั้งหมด

| ลำดับ | ชื่อไฟล์ | สถานะ | เนื้อหา |
|---|---|---|---|
| 01 | `district_codes.csv` | ต้องมี | รหัสและชื่ออำเภอ |
| 02 | `rice_area_by_district.csv` | ต้องมี | พื้นที่นาข้าวรายอำเภอ |
| 03 | `smap_pixel_monthly.csv` | ต้องมี | SMAP target/reference |
| 04 | `sentinel1_features_monthly.csv` | ต้องมี | VV, VH, ratio, image count |
| 05 | `sentinel2_features_monthly.csv` | ต้องมี | Bands, indices, valid count |
| 06 | `chirps_rainfall_monthly.csv` | ต้องมี | ฝนและ rolling rainfall |
| 07 | `era5land_climate_monthly.csv` | ต้องมี | อุณหภูมิและ evaporation |
| 08 | `terrain_by_pixel.csv` | ต้องมี | Elevation และ slope |
| 09 | `ground_soil_moisture_validation.csv` | ถ้าพบ | ค่าความชื้นดินภาคสนาม |
| 10 | `rain_gauge_validation.csv` | ถ้าพบ | ฝนจากสถานีตรวจวัด |
| 11 | `pixel_month_dataset.csv` | สร้างภายหลัง | รวม predictors + target |
| 12 | `district_month_summary.csv` | สร้างภายหลัง | สรุปสถิติรายอำเภอ/เดือน |
| 13 | `model_evaluation.csv` | สร้างภายหลัง | MAE, RMSE, R² และรายละเอียด validation |
| 14 | `district_drought_summary.csv` | สร้างภายหลัง | ดัชนี/ระดับความเสี่ยงภัยแล้งรายอำเภอ |

CSV เป็นตารางสรุปหรือ sample table ไม่ใช่ที่เก็บ raster ทั้งหมด ให้เก็บ GeoTIFF ต้นฉบับแยกตาม dataset, band, ปี และเดือน

---

# 3. โครงสร้างโฟลเดอร์

```text
buriram_soil_moisture_drought/
├── 00_metadata/
│   ├── dataset_inventory.csv
│   ├── band_units_dictionary.csv
│   ├── export_log.csv
│   └── district_codes.csv
├── 01_boundaries/
│   ├── buriram_province_boundary.gpkg
│   └── buriram_district_boundaries.gpkg
├── 02_rice_mask/
│   ├── rice_mask_reference_year.tif
│   └── rice_area_by_district.csv
├── 03_smap/
│   ├── raw/
│   ├── monthly/
│   └── smap_pixel_monthly.csv
├── 04_sentinel1/
│   ├── raw/
│   ├── monthly/
│   └── sentinel1_features_monthly.csv
├── 05_sentinel2/
│   ├── raw/
│   ├── monthly_bands/
│   ├── monthly_indices/
│   └── sentinel2_features_monthly.csv
├── 06_chirps/
│   ├── daily/
│   ├── monthly/
│   └── chirps_rainfall_monthly.csv
├── 07_era5_land/
│   ├── daily/
│   ├── monthly/
│   └── era5land_climate_monthly.csv
├── 08_terrain/
│   ├── srtm_elevation.tif
│   ├── srtm_slope.tif
│   └── terrain_by_pixel.csv
├── 09_validation/
│   ├── ground_soil_moisture_validation.csv
│   └── rain_gauge_validation.csv
├── 10_ml_dataset/
│   ├── pixel_month_dataset.csv
│   └── district_month_summary.csv
├── 11_models/
│   ├── model_config.json
│   ├── model_evaluation.csv
│   └── fitted_models/
└── 12_results/
    ├── soil_moisture_maps/
    ├── drought_indicator_maps/
    ├── drought_risk_maps/
    ├── district_drought_summary.csv
    └── figures/
```

---

# 4. โครงสร้าง Dataset สำหรับ Machine Learning

ไฟล์หลักหลังรวมข้อมูลคือ `pixel_month_dataset.csv`

หนึ่งแถว = หนึ่งพิกเซลตัวอย่างในหนึ่งเดือน (หรือหนึ่ง spatial sample ในหนึ่งเดือน)

| Column | ความหมาย | ประเภท |
|---|---|---|
| `date` | เดือนที่สังเกต | ID |
| `pixel_id` | รหัสพิกเซล/กริดวิเคราะห์ | ID |
| `district_code` | รหัสอำเภอ | ID |
| `district_name` | ชื่ออำเภอ | ID |
| `latitude`, `longitude` | พิกัด | Spatial |
| `sm_surface` | SMAP surface soil moisture | Target |
| `sm_rootzone` | SMAP root-zone soil moisture | Target/Reference |
| `vv_db`, `vh_db` | Sentinel-1 | Feature |
| `ndvi`, `ndmi`, `evi`, `lswi` | Sentinel-2 | Feature |
| `rainfall_mm` | ฝนรายเดือน | Feature |
| `rainfall_30d_mm`, `rainfall_90d_mm` | ฝนสะสม | Feature |
| `temperature_c_mean` | อุณหภูมิเฉลี่ย | Feature |
| `potential_evaporation` | การระเหยศักย์ | Feature |
| `elevation_m`, `slope_deg` | ภูมิประเทศ | Feature |
| `rice_mask` | พิกเซลนาข้าว | Filter |
| `valid_obs_count` | จำนวน observation ที่ใช้ | Quality |

**ป้องกัน Data Leakage:**
- ห้ามนำ `sm_surface` หรือค่าที่คำนวณโดยตรงจาก SMAP มาเป็น Feature หากกำลังทำนาย `sm_surface`
- แยก Train/Test ตามเวลาและ/หรือ spatial block
- พิกเซล SMAP หนึ่งเซลล์ครอบคลุม sample ย่อยหลายจุด จึงต้องป้องกันไม่ให้ sample จากเซลล์เดียวกันกระจายไปทั้ง Train และ Test โดยไม่ควบคุม
- ระบุว่าโมเดลทำนาย SMAP-equivalent soil moisture ไม่ใช่ค่าตรวจวัดภาคสนามโดยอัตโนมัติ

---

# 5. ขั้นตอนการดึงข้อมูล

## Phase 1 — พื้นที่ศึกษา
1. ดึงขอบเขตจังหวัดบุรีรัมย์
2. ดึงขอบเขตอำเภอทุกอำเภอ
3. ตรวจชื่อและรหัสอำเภอ
4. ดึง/เตรียม Rice Mask
5. คำนวณพื้นที่นาข้าวรายอำเภอ
6. สร้างกริดวิเคราะห์และ `pixel_id`

## Phase 2 — ตรวจสอบ SMAP
1. ตรวจ Band names
2. ตรวจหน่วยและ quality flags
3. ตรวจช่วงวันที่ 2021–2026
4. ตรวจ coverage เหนือพื้นที่ศึกษา
5. ทดลอง Export ช่วงเวลาสั้น ๆ
6. สรุปจำนวน observation และ missing data

## Phase 3 — Satellite Predictors
1. Sentinel-1 VV/VH
2. Sentinel-2 bands
3. Cloud/shadow masking
4. คำนวณ NDVI, NDMI, EVI, LSWI
5. สร้าง monthly composites
6. บันทึกจำนวนภาพ/จำนวนพิกเซล valid

## Phase 4 — Climate Predictors
1. CHIRPS daily precipitation
2. สรุปฝนรายเดือน
3. คำนวณฝนสะสม 30/60/90 วัน
4. ERA5-Land temperature
5. ERA5-Land evaporation
6. ตรวจหน่วยและ sign convention

## Phase 5 — Terrain และ Validation
1. SRTM elevation
2. คำนวณ slope
3. ค้นหาสถานีวัดความชื้นดิน
4. ค้นหาสถานีวัดฝน
5. บันทึกแหล่งที่มาและข้อจำกัด

## Phase 6 — รวม Dataset
1. กำหนด common grid และ spatial reference
2. จัดข้อมูลทุกชุดให้อยู่ในช่วงเวลาเดียวกัน
3. ใช้ resampling ที่เหมาะกับชนิดข้อมูล
4. รวมตาม `pixel_id` และ `date`
5. ตรวจ Missing Values, duplicates และ outliers
6. สร้าง `pixel_month_dataset.csv`

## Phase 7 — Model และ Drought Assessment
1. สร้าง baseline model
2. ทดลอง Random Forest / XGBoost
3. ประเมินด้วย spatial/temporal holdout
4. สร้าง soil-moisture estimate maps
5. คำนวณ soil-moisture anomaly
6. คำนวณ rainfall anomaly และ evaporative-demand indicators
7. กำหนดวิธีรวมตัวชี้วัดและเกณฑ์ระดับความเสี่ยง
8. สร้าง drought-risk maps
9. สรุปพื้นที่และความเสี่ยงรายอำเภอ

---

# 6. ช่วงเวลา 2021–2026 และข้อมูลปี 2026

ใน GEE ใช้ช่วงวันที่แบบ start-inclusive และ end-exclusive:
- Start: `2021-01-01`
- End: `2027-01-01` (ตั้งใจให้รวมถึง 31 ธันวาคม 2026 เฉพาะข้อมูลที่มีอยู่จริง)

แต่ละ collection อาจมีวันสิ้นสุดไม่เท่ากันและบางเดือนอาจไม่มีข้อมูลครบ:
- อย่าสมมติว่าทุกชุดมีครบถึง 31 ธันวาคม 2026
- Export เฉพาะ observation ที่มีจริง
- บันทึก `actual_start_date`, `actual_end_date`, `image_count`, `valid_pixel_count`
- เดือนที่ไม่มีข้อมูลให้เป็น missing และรายงาน ไม่สร้างข้อมูลเทียม
- บันทึกวันที่ตรวจสอบ Catalog และเวอร์ชัน collection

---

# 7. กฎการ Export

1. ทดลอง Export พื้นที่เล็กและช่วงเวลา 1 เดือนก่อน
2. แบ่ง Export ตามปีหรือเดือนเพื่อลด memory errors
3. Export Raster เป็น GeoTIFF; ใช้ CSV เฉพาะตารางตัวอย่าง/สถิติ
4. ใช้ CRS และ grid เดียวกันสำหรับการวิเคราะห์ขั้นสุดท้าย
5. Continuous data ใช้ resampling เช่น bilinear เมื่อเหมาะสม; categorical mask ใช้ nearest neighbour
6. อย่าขยาย SMAP จากประมาณ 9 km เป็นพิกเซลเล็กแล้วอ้างว่าได้ข้อมูลสังเกตละเอียดขึ้น
7. เก็บ metadata, units, scale factor, projection, resolution และ processing notes
8. บันทึก export task ID, วันที่ Export, filter และจำนวนภาพใน `export_log.csv`

---

# 8. Checklist

## พื้นที่
- [ ] Province boundary
- [ ] District boundaries
- [ ] District code/name table
- [ ] Rice mask พร้อมปีอ้างอิง
- [ ] Rice area by district
- [ ] Analysis grid / pixel ID

## Target / Reference
- [ ] SMAP surface soil moisture
- [ ] SMAP root-zone soil moisture
- [ ] SMAP quality / uncertainty fields
- [ ] SMAP coverage และ valid observation counts

## Satellite predictors
- [ ] Sentinel-1 VV
- [ ] Sentinel-1 VH
- [ ] Sentinel-1 ratio / derived features
- [ ] Sentinel-2 B2, B3, B4, B8, B11, B12
- [ ] Cloud/shadow mask
- [ ] NDVI
- [ ] NDMI
- [ ] EVI
- [ ] LSWI

## Climate predictors
- [ ] CHIRPS daily rainfall
- [ ] CHIRPS monthly rainfall
- [ ] Rolling 30-day rainfall
- [ ] Rolling 60-day rainfall
- [ ] Rolling 90-day rainfall
- [ ] ERA5-Land temperature
- [ ] ERA5-Land soil temperature (ถ้าใช้)
- [ ] ERA5-Land potential evaporation
- [ ] ERA5-Land total evaporation

## Static / Validation
- [ ] SRTM elevation
- [ ] Slope
- [ ] ค้นหาข้อมูลความชื้นดินภาคสนาม
- [ ] ค้นหาข้อมูลฝนจากสถานี

## Derived outputs
- [ ] pixel_month_dataset.csv
- [ ] district_month_summary.csv
- [ ] model_evaluation.csv
- [ ] soil moisture estimate maps
- [ ] drought indicator maps
- [ ] drought risk maps
- [ ] district drought summary

---

# 9. GEE Data Catalog

ตรวจ Band, unit, scale, projection, temporal coverage และข้อกำหนดการอ้างอิงจาก Catalog ก่อน Export ทุกครั้ง

| Dataset | GEE Collection ID | Catalog |
|---|---|---|
| SMAP L4 | `NASA/SMAP/SPL4SMGP/008` | https://developers.google.com/earth-engine/datasets/catalog/NASA_SMAP_SPL4SMGP_008 |
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD |
| Sentinel-2 SR Harmonized | `COPERNICUS/S2_SR_HARMONIZED` | https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED |
| CHIRPS v3 Daily Satellite | `UCSB-CHC/CHIRPS/V3/DAILY_SAT` | https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_DAILY_SAT |
| ERA5-Land Daily Aggregated | `ECMWF/ERA5_LAND/DAILY_AGGR` | https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR |
| SRTM | `USGS/SRTMGL1_003` | https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003 |
| ESA WorldCover 2021 (optional) | `ESA/WorldCover/v200` | https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200 |

---

# 10. ลำดับที่ควรเริ่มทำทันที

**อย่าเพิ่ง Export ทุกชุดพร้อมกัน**

1. ตรวจขอบเขตอำเภอและ Rice Mask
2. ตรวจ SMAP L4 ว่ามีข้อมูลครอบคลุมช่วง 2021–2026 แค่ไหน
3. ทดลอง Export SMAP เพียง 1 เดือนและพื้นที่เล็ก
4. ตรวจค่าที่ Export ว่าหน่วยและ Band ถูกต้อง
5. ทดลอง Sentinel-1, Sentinel-2 และ Climate data
6. เมื่อ pipeline ทดลองผ่านแล้ว จึง Export ทั้งพื้นที่และช่วงปี 2021–2026 แบบแบ่ง batch

**เกณฑ์ผ่านก่อนดึงชุดใหญ่:** ขอบเขตถูกต้อง, Rice Mask เหมาะสม, Band/หน่วยถูกต้อง, วันข้อมูลตรง, ไม่มีการใช้ข้อมูลอนาคต และไฟล์ทดลองเปิดอ่านได้จริง
