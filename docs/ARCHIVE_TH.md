# คลังข้อมูลรายวัน (Daily archive) สำหรับเว็บไซต์ ทช.

ระบบนี้คำนวณข้อมูลเชิงพื้นที่ทุกวัน ได้แก่ SST ที่ปรับด้วยทุ่น (SST′), HSS 0–6 / ระดับความเสี่ยง และชั้นข้อมูล NOAA
แล้วเก็บเป็นคลังสะสมรายวัน เว็บไซต์ดึงข้อมูลผ่าน URL ได้โดยตรง
วิธีคำนวณเหมือนรายงานประจำเดือนพฤศจิกายน 2569 (ใช้ `bleaching/web_bleaching_daily.py` เป็นแหล่งสูตรเดียว)

## 1. ขั้นตอนรายวัน (GitHub Actions `daily-archive`, 07:30 น.)
1. ดาวน์โหลด NOAA CRW 5 กม. ย้อนหลัง 150 วัน ครอบคลุมน่านน้ำไทย (5.5–14°N, 95.5–103.5°E) จาก ERDDAP
2. อ่านข้อมูลทุ่นรายวัน (`BUOY_CSV_URL` หรือ `data/buoy/buoy_daily.csv`) ถ้าไม่มีจะใช้ CRW อย่างเดียว
3. คำนวณวันล่าสุด และเติมวันที่ขาดในช่วง 14 วันล่าสุด วันที่อยู่ในคลังแล้วจะไม่คำนวณซ้ำ
4. บันทึกลง branch `gh-pages` ซึ่ง GitHub Pages เปิดให้เข้าถึงพร้อม CORS ได้เลย และไม่ทำให้ branch main ใหญ่ขึ้น

ขนาดข้อมูลประมาณ 0.35 MB ต่อวัน หรือราว 130 MB ต่อปี

## 2. URL สำหรับทีมเว็บไซต์ (static API)
ฐาน URL: `https://plernida.github.io/dhw-monitor/archive/`

| ข้อมูล | URL |
|---|---|
| วันล่าสุดและไฟล์ทั้งหมดของวันนั้น | `latest.json` |
| รายการวันที่ทั้งหมด ชั้นข้อมูล ขอบเขต และ legend | `index.json` |
| Raster (COG) | `cog/<layer>/<layer>_YYYYMMDD.tif` |
| ภาพซ้อนแผนที่ (PNG โปร่งใส) | `png/<layer>/<layer>_YYYYMMDD.png` (ขอบเขตอยู่ที่ `leaflet_bounds`) |
| ตารางสถานีรายวัน | `stations/daily/station_daily_YYYYMMDD.json` |
| พยากรณ์สถานี 1–30, 31–60, 61–90 วัน (ทดสอบ) | `stations/forecast/station_forecast_YYYYMMDD.json` |
| อนุกรมเวลาสถานีทุกวัน | `stations/station_timeseries.csv` |
| **สถานีทุ่น: ระดับ 0–6 ปัจจุบัน + พยากรณ์ 30/60/90 วัน** | `stations/buoy/buoy_stations_YYYYMMDD.json` |
| อนุกรมเวลาสถานีทุ่น | `stations/buoy_timeseries.csv` |
| **มาตรวัด (scale แบบภาพที่ 18 ในรายงาน) ของทุ่นและสถานี** | `gauge/YYYYMMDD/<ID>.svg`, ล่าสุด `gauge/latest/<ID>.svg` (ID = BUOY-1…10, EGTDL1…15) |
| ข้อมูลรายวัน (ไฟล์และสถานะทุ่น) | `days/YYYYMMDD.json` |

ชั้นข้อมูล (`<layer>`), EPSG:4326, กริด 0.05° (north-up)

| layer | ความหมาย | ชนิด / nodata |
|---|---|---|
| `risk` | ระดับความเสี่ยงฟอกขาว 0–6 (= HSS, สี NOAA) | uint8 / 255 |
| `hss` | Heat Stress Score 0–6 | uint8 / 255 |
| `hotspot_proj` | HotSpot โครงการ = ค่าเฉลี่ย 5 วันล่าสุดของ SST′ − เกณฑ์ (MMM′ + δ), ค่าติดลบ = 0 (°C) | float32 / −999 |
| `dhw_proj` | DHW โครงการ = รวมส่วนที่ค่าเฉลี่ยแต่ละช่วง 5 วันเกินเกณฑ์ ของ 6 ช่วง (30 วัน) × 5 ÷ 7 (°C-สัปดาห์) | float32 / −999 |
| `baa` | NOAA Bleaching Alert Area 0–7 | uint8 / 255 |
| `sst` | SST NOAA CRW (°C) | float32 / −999 |
| `sst_adj` | SST′ = CRW + Δ ทุ่น ของวันนั้น (°C) | float32 / −999 |
| `sst5d_adj` | ค่าเฉลี่ย SST′ 5 วันล่าสุด | float32 / −999 |
| `sst_delta` | ค่าปรับจากทุ่น Δ (0 = ไม่มีทุ่น) | float32 / −999 |
| `mmm_adj` | ค่าปรับ MMM จากทุ่น | float32 / −999 |
| `threshold` | เกณฑ์ฟอกขาว MMM′ + δ (°C) | float32 / −999 |
| `dhw`, `hotspot` | **NOAA CRW ดั้งเดิม**: DHW (12 สัปดาห์, °C-weeks), HotSpot = SST รายวัน − MMM (°C) | float32 / −999 |
| `ssta` | SST Anomaly = CRW SST − climatology รายวัน (นิยามเดียวกับ NOAA) | float32 / −999 |
| `ssta_adj` | SST Anomaly ปรับด้วยทุ่น = SST′ − (climatology + ΔMMM) เท่ากับ `ssta` เมื่อไม่มีทุ่น | float32 / −999 |
| `sst_pred_m1` … `m3` | SST พยากรณ์เฉลี่ย 1–30, 31–60, 61–90 วัน จาก CRW (ทดสอบ) | float32 / −999 |
| `ssta_pred_m1` … `m3` | SST Anomaly พยากรณ์เฉลี่ยช่วงเดียวกัน (ทดสอบ) | float32 / −999 |

ตัวอย่างหน้าเว็บ (Leaflet): `https://plernida.github.io/dhw-monitor/` (`web/index.html`)
- เลือกวันที่และชั้นข้อมูลได้
- คลิกแผนที่เพื่ออ่านค่าจาก COG ด้วย geotiff.js (HTTP range request ไม่ต้องมีเซิร์ฟเวอร์)

## 2.1 สถานีทุ่น (ระดับ 0–6 ต่อทุ่น)
ทุกวันคำนวณสำหรับทุ่นทุกตัวใน `bleaching/static/buoy_sites.csv` ที่มีพิกัด
- **อุณหภูมิ 30 วัน:** ใช้ค่าจากทุ่น (QC รายวัน) ในวันที่มีข้อมูล วันที่ไม่มีใช้ SST′ ของกริด (CRW + Δ, รายงาน 9.3)
- **เกณฑ์:** θ = MMM(กริด) + m_j + δ
  - m_j = ค่าต่าง MMM ของทุ่น
  - δ = 1.0 หรือ 0.75 ที่เกาะมัน
- **HSS:** นับช่วง 5 วันที่ค่าเฉลี่ย > θ ได้ระดับ 0–6
- **พยากรณ์:** สมการของรายงาน 9.3 ใช้ climatology และ bias ของ Data Logger ที่ใกล้ที่สุด
- **คอลัมน์ `source`:**
  - `buoy` = มีข้อมูลทุ่น ≥ 24 วันใน 30 วัน
  - `buoy + CRW reanalysis`
  - `CRW reanalysed by nearby buoy`
  - `CRW (waiting for buoy data)`

ขณะยังไม่มีข้อมูลทุ่น
- พิกัด BUOY-1…10 ใช้จุดติดตั้งหลัก 10 จุดจาก `buoy_candidate_sites.csv` ไปก่อน
  - สีชัง 1–2, ล้าน 1–2, แสมสาร 1–2, มัน 1–4
- ระดับ 0–6 คำนวณจาก CRW เมื่อทุ่นส่งข้อมูลจะเปลี่ยนเป็นค่าจากทุ่นอัตโนมัติ
- **แก้พิกัดเป็นตำแหน่งจริงเมื่อติดตั้ง** และตรวจว่าเลข BUOY ตรงกับจุดจริง

### ฟิลด์เพิ่มในตารางทุ่นและสถานี
- `hss_blocks`: คะแนนของ 6 ช่วง เรียงจากเก่าไปใหม่ เช่น `001111` (`-` = ข้อมูลไม่พอ)
- `hotspot_proj`, `dhw_proj`: HotSpot และ DHW ของโครงการ (`hotspot`, `dhw` ในตารางสถานี = ค่าของ NOAA)
- ทุ่น: `latest_date`, `latest_hss`, `latest_blocks`, `latest_hotspot_proj`, `latest_dhw_proj`, `latest_temp`, `latest_days_ahead`
  - คิดถึงวันล่าสุดที่ทุ่นมีข้อมูล ซึ่งอาจใหม่กว่าดาวเทียม (ดาวเทียมช้ากว่าวันจริงราว 2 วัน)
  - วันที่ไม่มีข้อมูลทุ่นใช้ SST′
  - มาตรวัด "ปัจจุบัน" ใช้ค่านี้ เมื่อมีวันที่ใหม่กว่า
- ไฟล์ URL คงที่ของทุ่นวันล่าสุด: `stations/buoy/buoy_latest.csv` และ `.json`

## 2.2 SST Anomaly และ SST พยากรณ์
- **Climatology รายวัน:** ค่าเฉลี่ยรายเดือน NOAA CRW 1985–2012 (ไฟล์เดียวกับ MMM) วางที่วันกลางเดือน
  แล้วประมาณค่าเชิงเส้นเป็นรายวัน (วิธีเดียวกับ NOAA)
- **SST Anomaly ปรับด้วยทุ่น:** SSTA′ = SST′ − (climatology + ΔMMM)
  - ΔMMM คือค่าต่างเครื่องวัดกับ CRW ช่วงเดือนร้อนที่สุด ใช้ปรับให้ climatology อยู่บนสเกลเดียวกับทุ่น
  - ก่อนมีข้อมูลทุ่น SSTA′ = SSTA ของ CRW
- **SST พยากรณ์ (ทุกกริด, สเกล CRW):** ใช้สมการของรายงาน 9.3 กับ anomaly ของ CRW ในแต่ละกริด
  - A = CRW − climatology; A30, A7 = ค่าเฉลี่ย 30 และ 7 วันล่าสุด; S60 = แนวโน้ม 60 วัน × 30
  - Â(k) = a_k + b_k·A30 + c_k·A7 + d_k·S60, k = 1–90 วัน; SST̂(k) = climatology(วันที่ k) + Â(k)
  - ใช้สัมประสิทธิ์ของภาคตะวันออก (`FORECAST_GRID_REGION = "east"`) กับทุกกริด รวมถึงอันดามัน
    จนกว่าจะมีสัมประสิทธิ์ของภูมิภาคอื่น จึงถือเป็น **ทดสอบ**
  - กริดต้องมีข้อมูล ≥ 45 ใน 60 วัน และ ≥ 5 ใน 7 วันล่าสุด
  - ต่างจากพยากรณ์รายสถานีตรงที่ใช้ climatology 1985–2012 (สถานีใช้ 1991–2020 และสเกล logger)
    ช่วง 61–90 วันอาจต่ำกว่าพยากรณ์สถานีราว 0.3 °C

## 3. WMS / API บนเซิร์ฟเวอร์ ทช. (ระยะต่อไป)
- **WMS/WCS:** sync โฟลเดอร์ `archive/` ไปเซิร์ฟเวอร์ แล้วใช้ GeoServer ImageMosaic แบบมี TIME ได้ทันที ดู `docs/geoserver/`
- **API แบบ dynamic** (ค่ารายจุด หรืออนุกรมเวลาของกริด): ทำ FastAPI + rasterio อ่าน COG ชุดเดียวกัน
  - โครงสร้าง URL ใน `index.json` ใช้ต่อได้ โดยเปลี่ยนแค่ฐาน URL (`ARCHIVE_BASE_URL`)

## 4. การตั้งค่าครั้งแรก
1. merge branch `archive-cog` เข้า main
2. Actions > `daily-archive` > Run workflow ครั้งแรก ระบบจะสร้าง branch `gh-pages` และเติมย้อนหลัง 14 วัน
3. Settings > Pages > Deploy from a branch > `gh-pages` / root
4. (ไม่บังคับ) Settings > Secrets > Actions > `BUOY_CSV_URL`
5. เติมย้อนหลังไกลกว่า 14 วัน: รันในเครื่อง `python daily_archive.py --files "<ERDDAP .nc>"` โดยใช้ไฟล์ CRW ช่วงที่ต้องการ
   - ใส่ `ARCHIVE_DIR` ชี้ไปที่ gh-pages worktree แล้ว push

## 5. แก้เกณฑ์ / เพิ่มสถานี
- เกณฑ์ δ (+1.0 / +0.75): `bleaching/web_bleaching_daily.py` (THRESHOLD_ADD) และ `bleaching/static/threshold_areas.csv`
- เกณฑ์ของสถานี: `bleaching/static/station_thresholds.csv`
- เพิ่มสถานีใหม่: `python bleaching/make_new_station.py ...`
- รายละเอียดเพิ่มเติมอยู่ในเอกสาร Word ของชุดไฟล์เว็บไซต์ (ธ.ค. 2569)

## 6. ระบบเดิม
`daily_dhw.py` / `daily-dhw.yml` ยังทำงานตามเดิม (แก้บั๊กประวัติพื้นที่ฟอกขาวแล้ว)
เมื่อเว็บไซต์เปลี่ยนมาใช้คลังนี้แล้ว ควรปิด workflow เดิม เพราะ commit ไฟล์ภาพลง main ทุกวันจน repo ใหญ่ขึ้นเรื่อย ๆ
