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
| ข้อมูลรายวัน (ไฟล์และสถานะทุ่น) | `days/YYYYMMDD.json` |

ชั้นข้อมูล (`<layer>`), EPSG:4326, กริด 0.05° (north-up)

| layer | ความหมาย | ชนิด / nodata |
|---|---|---|
| `risk` | ระดับความเสี่ยงฟอกขาว 0–6 (= HSS, สี NOAA) | uint8 / 255 |
| `hss` | Heat Stress Score 0–6 | uint8 / 255 |
| `baa` | NOAA Bleaching Alert Area 0–7 | uint8 / 255 |
| `sst` | SST NOAA CRW (°C) | float32 / −999 |
| `sst_adj` | SST′ = CRW + Δ ทุ่น ของวันนั้น (°C) | float32 / −999 |
| `sst5d_adj` | ค่าเฉลี่ย SST′ 5 วันล่าสุด | float32 / −999 |
| `sst_delta` | ค่าปรับจากทุ่น Δ (0 = ไม่มีทุ่น) | float32 / −999 |
| `mmm_adj` | ค่าปรับ MMM จากทุ่น | float32 / −999 |
| `threshold` | เกณฑ์ฟอกขาว MMM′ + δ (°C) | float32 / −999 |
| `dhw`, `hotspot` | NOAA DHW (°C-weeks), HotSpot (°C) | float32 / −999 |

ตัวอย่างหน้าเว็บ (Leaflet): `https://plernida.github.io/dhw-monitor/` (`web/index.html`)
- เลือกวันที่และชั้นข้อมูลได้
- คลิกแผนที่เพื่ออ่านค่าจาก COG ด้วย geotiff.js (HTTP range request ไม่ต้องมีเซิร์ฟเวอร์)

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
