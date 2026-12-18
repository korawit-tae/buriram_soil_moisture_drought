# Buriram Drought Intelligence (BDI)

ระบบงานวิจัยและ Dashboard เพื่อประมาณความชื้นดินเชิงพื้นที่และประเมินความเสี่ยงภัยแล้งในพื้นที่นาข้าวจังหวัดบุรีรัมย์ โดยใช้ข้อมูลดาวเทียมและการเรียนรู้ของเครื่อง

> ผลลัพธ์ในโครงการเป็นบททดลองช่วงเดียวกัน (same-month nowcasting/reconstruction) ไม่ใช่ระบบพยากรณ์ล่วงหน้า และไม่ได้รับการตรวจยืนยันจากภาคสนาม

## 1. Project Overview — BDI คืออะไร

**Buriram Drought Intelligence (BDI)** เป็นชุด pipeline วิจัยแบบ end-to-end ที่ครอบคลุมตั้งแต่การส่งออกข้อมูลผ่าน Google Earth Engine (GEE), การประมวลผล GeoTIFF, การสร้างตารางรายอำเภอ-รายเดือน, การฝึกและทดสอบโมเดล, ไปจนถึง API และหน้า Dashboard

- พื้นที่หลัก: จังหวัดบุรีรัมย์ ประเทศไทย
- หน่วยพื้นที่: 23 อำเภอ และ `BOUNDARY_UNALLOCATED` สำหรับพื้นที่นอกขอบเขตอำเภอ
- ช่วงข้อมูล district-month ที่ใช้ฝึก/ประเมิน: 2015–2026 (ปี 2026 มีข้อมูลถึงเดือนตุลาคม)
- โมเดลความชื้นดิน: API ใช้ Extra Trees ทำนาย SMAP anomaly จาก climatology รายอำเภอ×เดือน; direct regression, HistGradientBoosting และ nested spatial benchmarks แสดงแยกกัน
- โมเดลความเสี่ยงแล้ง: Random Forest สำหรับ API risk 3 ระดับ, HistGradientBoosting สำหรับการประเมิน SPI-3 4 ระดับและ binary drought
- กรอบโครงงาน: ข้อมูล GeoTIFF → ตาราง district-month → ML evaluation → FastAPI → Next.js Dashboard

## Project Structure — โครงสร้างโครงการ

- `bdi-backend/` และ `bdi-frontend/`: ระบบ production API และ Dashboard
- `research/soil_moisture/` และ `research/drought/`: โมเดล การทดลอง และผลวิเคราะห์วิจัย
- `pipelines/gee/`, `pipelines/processing/`, `pipelines/validation/`: export, ประมวลผล และตรวจสอบข้อมูล
- `deployment/`: เครื่องมือจัดเตรียม deployment
- `00_metadata/`–`09_results/`, `validation/`: ข้อมูลและผลทดลอง เก็บไว้ที่เดิมเพื่อรักษา data path
- `config.py`: ค่ากลางของปี train/test และ baseline

เรียก Python workflow จาก repository root ด้วย `python -m <package>.<module>` เพื่อให้ path ภายในโครงการคงที่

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
7. ใช้ rice mask รายปีที่มีสำหรับ 2015–2024 และใช้ mask ปี 2024 เป็น fixed reference ในปี 2025–2026
8. ใส่ NoData `-9999` และเก็บ coverage/count ของทุกแหล่งข้อมูลไว้ในตาราง

### 5.2 Soil-moisture ML pipeline

- Target: `sm_surface_mean_rice_weighted_mean` จาก SMAP
- Features: Sentinel-1/2, rainfall windows, temperature, evaporation และ cyclic month
- Temporal split: train 2015–2023; holdout 2024, 2025 และ 2026
- Spatial cross-validation: 5-fold `GroupKFold` ตามอำเภอ; nested benchmark เลือกโมเดลด้วย inner spatial CV ภายในชุดฝึกเท่านั้น
- โมเดลที่ให้บริการผ่าน API: `AnomalyExtraTrees` ฝึกด้วย anomaly ของ SMAP และ feature anomalies เทียบ climatology รายอำเภอ×เดือนจากปี 2015–2023
- Anomaly ของแถวฝึกสร้างด้วย leave-one-year-out climatology; evaluation years 2024–2026 ไม่ร่วมคำนวณ climatology หรือฝึกโมเดล
- ผล temporal evaluation ใช้ district เดิมในปีที่กันไว้ จึงเป็นการสร้างค่ารายเดือนย้อนหลัง ไม่ใช่การทดสอบ spatial transfer หรือพยากรณ์ล่วงหน้า

### 5.3 Drought-risk ML pipeline

- Target: SPI-3 ที่คำนวณด้วย gamma distribution จาก CHIRPS-3month rainfall บนช่วงอ้างอิง 1981–2020
- Binary drought: SPI-3 <= -1.0
- Three-level API target: low/moderate/high โดยกำหนด high ให้รวม severe และ extreme; SPI-3 research classifier ยังคงประเมิน 4 ระดับแยกต่างหาก
- Training: 2015–2023 และ 5-fold district `GroupKFold`; ใช้ปี 2024–2026 เฉพาะการประเมิน out-of-fold แบบ spatial-temporal ใน pipeline research
- Holdout: 2024–2026
- Predictors ต้องไม่รวม CHIRPS, rainfall windows, SPI หรือ SMAP เพื่อป้องกัน target leakage
- Model probabilities จาก classifier ไม่ได้รับการ calibrate

## 6. Experimental Results — ตารางผล Regression และ Classification

### 6.1 Soil-moisture regression — held-out evaluations

ทุกคะแนนเป็นการเทียบกับ SMAP surface-soil-moisture (หน่วย m³/m³) ไม่ใช่ข้อมูลวัดภาคสนาม คะแนน MAE/RMSE/R² ถ่วงน้ำหนักตามพื้นที่นาข้าว

**Temporal holdout — HistGradientBoosting**, ฝึก 2015–2023 และประเมินปีถัดมา

| ปี | ตัวอย่าง | ME | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| 2024 | 276 | +0.0274 | 0.0413 | 0.0509 | 0.645 |
| 2025 | 276 | +0.0056 | 0.0353 | 0.0440 | 0.817 |
| 2026* | 230 | +0.0185 | 0.0380 | 0.0486 | 0.648 |

**Anomaly regression — Extra Trees**, train-only climatology และ rice-area-weighted metrics

| ปี | ตัวอย่าง | MAE | RMSE | Climatology RMSE | Anomaly correlation |
|---|---:|---:|---:|---:|---:|
| 2024 | 276 | 0.0169 | 0.0218 | 0.0475 | 0.745 |
| 2025 | 276 | 0.0188 | 0.0238 | 0.0329 | 0.780 |
| 2026* | 230 | 0.0228 | 0.0288 | 0.0435 | 0.731 |

เมื่อรวมปี 2024–2026 (782 district-months) anomaly Extra Trees มี RMSE 0.0247 เทียบกับ district×month climatology 0.0417 และ weighted anomaly correlation 0.810; direct HistGradientBoosting ได้ RMSE 0.0479 และ correlation 0.425 บน split เดียวกัน ผลนี้สนับสนุนการเลือก anomaly model สำหรับ soil-moisture endpoint แต่ยังเป็นการประมาณ SMAP reference ไม่ใช่ ground truth ภาคสนาม

**Nested spatial holdout สำหรับ anomaly model — 5-fold outer และ 4-fold inner GroupKFold แยกอำเภอ** ใช้ปีฝึก 2015–2023 เท่านั้น (2,415 out-of-fold predictions); ทุก outer fold เลือก Extra Trees `min_samples_leaf=2` แยกกันทั้ง direct และ anomaly regression เพราะอำเภอ holdout ไม่มี district climatology ให้ใช้ จึงคำนวณ global calendar-month climatology จากอำเภอฝึกใน fold นั้น

| โมเดล | RMSE | Anomaly correlation |
|---|---:|---:|
| Nested direct ExtraTrees | **0.0317** | **0.871** |
| Nested anomaly ExtraTrees | 0.0345 | 0.843 |
| Global-month climatology | 0.0641 | — |

Anomaly ExtraTrees ยังดีกว่า climatology ใน spatial holdout แต่ **แพ้ Direct ExtraTrees ประมาณ 8.7% ใน RMSE**; จึงไม่ควรอ้างว่า anomaly model ถ่ายโอนไปยังอำเภอที่ไม่เคยเห็นได้ดีกว่า โมเดลยังคงใช้กับ 23 อำเภอเดิมโดยอาศัยผล temporal holdout และยังไม่ควรขยายไปพื้นที่ใหม่โดยไม่มีการทดสอบเพิ่ม

**Residual audit ของ temporal holdout:** residual = prediction − SMAP; ค่าเฉลี่ยถ่วงพื้นที่นาข้าวเป็น +0.0129 (โมเดลมีแนวโน้มทำนายสูง) และ 54/782 ตัวอย่างมี absolute error > 0.05 m³/m³ เดือนที่ RMSE สูงสุดคือมกราคม (0.0380), ธันวาคม (0.0356) และกันยายน (0.0324) อำเภอที่ RMSE สูงสุดคือ Non Din Daeng (0.0376), Lahan Sai (0.0343), Pakham (0.0323), Non Suwan (0.0310) และ Nang Rong (0.0284) ตัวอย่างคลาดเคลื่อนสูงสุดคือ Non Din Daeng เดือน 2026-09 ซึ่งทำนายสูงกว่า SMAP 0.0831 m³/m³

**Spatial generalization รอบใหม่ — contiguous district blocks:** ข้อมูลต้นทางเป็นค่าเฉลี่ยรายอำเภอ×เดือน ไม่มี SMAP cell IDs จึงทดสอบด้วย 5 กลุ่มอำเภอที่ติดกันจาก centroid ของ polygon (GroupKFold; 2,415 out-of-fold rows; train 2015–2023) ไม่ใช่ cell-level validation เพิ่ม centroid UTM EPSG:32648 เป็น spatial features ให้ anomaly ExtraTrees:

| โมเดล | RMSE | Anomaly correlation |
|---|---:|---:|
| Direct ExtraTrees | 0.0453 | 0.783 |
| Anomaly ExtraTrees | 0.0466 | 0.760 |
| Anomaly ExtraTrees + centroid | **0.0354** | **0.872** |

Centroid features ลด RMSE ใน blocked folds แต่ยังต้องยืนยันกับ spatial blocks/พื้นที่อื่นก่อนใช้กับอำเภอใหม่ ผล permutation importance แบบแบ่งกลุ่มและ permute ภายในเดือน (5 folds × 10 repeats) พบ Rainfall windows สำคัญที่สุด (Δ anomaly RMSE +0.0207), ตามด้วย Temperature (+0.0050), Sentinel-1 (+0.0039) และ spatial coordinates (+0.0026); NDMI (+0.00007) และ NDVI (+0.00005) มีสัญญาณเพิ่มต่ำมากเมื่อคำนึงถึง predictors อื่น ทั้งนี้ correlated features อาจแบ่งความสำคัญกัน

**Prediction bias — residual OOF ของชุดฝึก:** คำนวณจาก year-held-out predictions ปี 2015–2023 และใช้เฉพาะข้อมูลฝึกสร้าง bias correction; tercile ของ SMAP ต่ำ/กลางมี mean error +0.0095/+0.0092 ส่วน tercile สูงเป็น −0.0081 m³/m³ เดือนที่ OOF RMSE สูงสุดคือกรกฎาคม 0.0413, สิงหาคม 0.0405 และมิถุนายน 0.0386

| การแก้ bias (พารามิเตอร์ฝึกจาก OOF เท่านั้น) | Holdout RMSE | Mean error |
|---|---:|---:|
| ไม่แก้ | 0.02472 | +0.01287 |
| Global bias | 0.02322 | +0.00968 |
| District bias | 0.02312 | +0.00970 |
| Month bias | 0.02330 | +0.00982 |
| District-month bias | 0.02321 | +0.00977 |
| Predicted-moisture tercile bias | **0.02302** | +0.00971 |

ค่าทดสอบใช้ temporal holdout 2024–2026 ชุดเดิม 782 แถว; ทุก correction ลด RMSE เล็กน้อย แต่ยังไม่ promote ไป serving model และต้องยืนยันกับข้อมูลอิสระ

**Nested spatial CV — เลือกโมเดลจาก inner CV ภายในแต่ละ fold** (ทุก outer fold เลือก Extra Trees `min_samples_leaf=2`)

| ปี | ตัวอย่าง | ME | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| 2024 | 276 | +0.0234 | 0.0427 | 0.0542 | 0.598 |
| 2025 | 276 | +0.0025 | 0.0383 | 0.0477 | 0.785 |
| 2026* | 230 | +0.0176 | 0.0409 | 0.0518 | 0.600 |

**Spatial holdout — 5 อำเภอที่กันออกจากชุดฝึก** (ผลขึ้นกับอำเภอที่สุ่มกันไว้)

| ปี | ตัวอย่าง | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| 2024 | 60 | 0.0509 | 0.0597 | 0.373 |
| 2025 | 60 | 0.0306 | 0.0373 | 0.864 |
| 2026* | 50 | 0.0376 | 0.0522 | 0.533 |

ME คือ prediction minus SMAP; ค่าเป็นบวกหมายถึงประเมินสูงกว่า SMAP อ้างอิง `*` ปี 2026 ครอบคลุมเดือนมกราคม–ตุลาคมเท่านั้น ผลและไฟล์ prediction แยกตาม validation อยู่ใน `09_results/soil_moisture_regression/`

### 6.2 SPI-3 drought classification

SPI-3 4-class classifier ใช้ HistGradientBoosting และ 5-fold `GroupKFold` แยกอำเภอ ฝึกด้วยปี 2015–2023 แล้วประเมินอำเภอที่กันไว้ในปี 2024–2026; คะแนนด้านล่างเป็น rice-area-weighted pooled out-of-fold ของ baseline SPI 1981–2020

| ปี | ตัวอย่าง | Accuracy | Majority baseline | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 2024 | 276 | 0.719 | 0.922 | 0.481 | 0.248 |
| 2025 | 276 | 0.863 | 0.892 | 0.703 | 0.342 |
| 2026* | 230 | 0.679 | 0.802 | 0.260 | 0.266 |

**Binary drought nested CV** ใช้ SPI-3 ≤ -1 เป็นคลาสแล้ง ปรับ model config และ threshold ด้วย inner grouped CV ก่อนประเมิน held-out districts:

| ปี | ตัวอย่าง | Accuracy | Majority baseline | Balanced accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 276 | 0.793 | 0.913 | 0.585 | 0.163 | 0.333 | 0.219 | 0.717 |
| 2025 | 276 | 0.888 | 0.902 | 0.707 | 0.433 | 0.481 | 0.456 | 0.883 |
| 2026* | 230 | 0.748 | 0.796 | 0.589 | 0.366 | 0.319 | 0.341 | 0.688 |

การเปลี่ยนช่วงอ้างอิง SPI จาก 1981–2020 เป็น 1991–2020 ให้ class agreement 0.957 ใน 782 district-month ที่เปรียบเทียบได้; agreement รายปี 2024/2025/2026 เท่ากับ 0.957/0.975/0.935 ตามลำดับ

**โมเดล 3 ระดับที่ Dashboard/API ใช้:** Random Forest ได้จาก 5-fold district-grouped CV บนชุดฝึก 2015–2023 (2,415 แถว, 23 อำเภอ), Macro F1 = 0.711, balanced accuracy = 0.688, accuracy = 0.906; majority-class accuracy baseline = 0.852 คะแนนนี้เป็น training-period out-of-fold CV ไม่ใช่คะแนน holdout ปี 2024–2026 คลาส high รวม severe/extreme

**Random Forest temporal holdout เพิ่มเติม:** ฝึก 2015–2023 และทดสอบบนปี 2024–2026 (782 district-months; คลาส high รวม severe/extreme)

| ปี | n | Accuracy | Recall Low | Recall Moderate | Recall High (support) |
|---|---:|---:|---:|---:|---:|
| 2024 | 276 | 0.797 | 0.857 | 0.167 | — (0) |
| 2025 | 276 | 0.928 | 0.956 | 0.667 | — (0) |
| 2026* | 230 | 0.726 | 0.880 | 0.171 | 0.000 (12) |
| pooled | 782 | 0.822 | 0.899 | 0.326 | 0.000 (12) |

Recall ของคลาส high ในปี 2024–2025 นิยามไม่ได้เพราะไม่มีตัวอย่างคลาสนี้ ส่วนปี 2026 พลาดทั้ง 12 ตัวอย่าง; accuracy จึงไม่ควรอ่านเดี่ยว ๆ โดยไม่ดู class recall และ class support

**Drought Classification V3 (lag 1/3 เดือน) ยังไม่ผ่านเกณฑ์ Promote:** คง precision floors เดิม Moderate ≥ 0.40 และ High ≥ 0.25; ยังไม่ประเมิน temporal holdout 2024–2026 การวิเคราะห์ rolling OOF ปี 2016–2023 ใช้ argmax โดยไม่ปรับ threshold พบว่า Moderate ถูกทำนายเป็น Low 95.4–100% และ High ถูกทำนายเป็น Low 93.4–100% ในทั้ง 5 model variants จาก High 162 labels ใน training period มี 107 รายการ (66%) อยู่ในปี 2015 และ 2018; ทุกอำเภอมี High 4–9 รายการรวมตลอดปี 2015–2023 การเปลี่ยน SPI baseline เป็น 1991–2020 ให้ label agreement รวม 96.4% แต่ Moderate agreement เพียง 76.5% และ High 92.0%; นี่เป็น sensitivity check ไม่ใช่ความน่าจะเป็นของ label error หรือการยืนยันจากภาคสนาม รายละเอียดและไฟล์ OOF ระดับแถวอยู่ที่ `09_results/spi3_drought_classification/moderate_high_recall_temporal_error_analysis_v3/`; ทำซ้ำด้วย `python -m research.drought.analyze_temporal_recall_errors`

ผล SPI-3 มีที่มาเป็นฉลาก CHIRPS-derived; ไม่ใช่การยืนยันภัยแล้งทางการเกษตรหรือ ground truth ภาคสนาม ความแม่นยำรวมต้องอ่านประกอบ class imbalance และ baseline ผลทั้งหมดอยู่ใน `09_results/spi3_drought_classification/`

### 6.3 Relative soil-moisture dryness

โมเดล exploratory 3 ระดับแยกความชื้น SMAP ตาม quantile รายเดือนของชุดฝึก (ไม่ใช่คลาสภัยแล้งทางการหรือผลกระทบพืช):

| ปี | ตัวอย่าง | Accuracy | Macro F1 |
|---|---:|---:|---:|
| 2024 | 276 | 0.343 | 0.261 |
| 2025 | 276 | 0.605 | 0.284 |
| 2026* | 230 | 0.422 | 0.311 |

รายละเอียด: `09_results/soil_moisture_regression/relative_dryness_classification/`

### 6.4 ผลภาพ Drought-risk

![SPI-3 predicted drought frequency](09_results/spi3_district_risk_figures/spi3_predicted_district_drought_frequency_maps.png)

![Predicted class map 2026-10](09_results/spi3_district_risk_figures/spi3_predicted_class_map_2026_10.png)

## 7. Dashboard Screenshots — ภาพหน้าจอระบบ

![BDI dashboard](docs/screenshots/dashboard.png)

หน้าจอหลักประกอบด้วยแผนที่อำเภอ ประวัติฝน/SPI-3 การประเมินความชื้นดิน และผลประสิทธิภาพโมเดล โดยแสดงแยกโมเดลที่ให้บริการ (`AnomalyExtraTrees` สำหรับ soil-moisture estimate, `Random Forest` สำหรับ risk 3 ระดับ) กับผล benchmark direct temporal/spatial validation ตัวเลขใน Dashboard โหลดจากไฟล์ผล evaluation และ metadata ของ model bundle รายละเอียด API และหน้า Dashboard อยู่ใน:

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
python -m pipelines.gee.gee_full_export --project YOUR_GEE_PROJECT
python -m pipelines.processing.build_district_month_table
python -m research.soil_moisture.train_soil_moisture_regression
python -m research.soil_moisture.run_spatial_cross_validation
python -m research.soil_moisture.run_spatial_holdout
python -m research.soil_moisture.benchmark_soil_moisture_models_spatial
python -m research.soil_moisture.run_smap_relative_dryness_classification
python -m research.drought.spi3_classification
python -m research.drought.run_spi3_binary_drought_experiment
Set-Location .\bdi-backend
python -m scripts.train_risk_model
Set-Location ..
python -m research.soil_moisture.run_spatial_generalization_experiments
python -m research.soil_moisture.run_soil_moisture_bias_experiments
python -m research.drought.evaluate_random_forest_temporal_holdout
python -m research.drought.temporal_recall_experiment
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
- คะแนนของ API risk model เป็น spatial CV บนช่วงฝึก 2015–2023; ไม่ใช่การประเมินแบบ temporal holdout ของปี 2024–2026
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
