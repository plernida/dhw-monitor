# ข้อมูลทุ่นรายวัน (ไม่บังคับ)

วิธีส่งข้อมูลทุ่นให้ระบบมี 2 ทาง ระบบจะใช้ทางที่ 1 ก่อน

1. **URL** (แนะนำ ถ้า ทช. มี endpoint): ตั้ง GitHub secret ชื่อ `BUOY_CSV_URL` เป็นลิงก์ไฟล์ CSV ที่อัปเดตทุกวัน
2. **ไฟล์ใน repo**: วาง `data/buoy/buoy_daily.csv` แล้ว commit (เช่น จากสคริปต์ dec_buoy_qc.py)

รูปแบบ CSV (ผ่าน QC แล้ว ค่าเฉลี่ยรายวัน):

| buoy_id | date | ctd_temp |
|---|---|---|
| BUOY-1 | 2026-12-20 | 30.42 |

พิกัดทุ่นอยู่ใน `bleaching/static/buoy_sites.csv` (คอลัมน์ latitude, longitude, active)
ถ้าต้องการแยกไว้ที่นี่ ให้วาง `data/buoy/buoy_sites.csv` แทน
หากไม่มีข้อมูลทุ่น ระบบใช้ CRW อย่างเดียว (SST′ = CRW, ค่า sst_delta = 0)
