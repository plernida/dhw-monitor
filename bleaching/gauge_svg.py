# -*- coding: utf-8 -*-
"""SVG gauges of the project bleaching level 0-6 (report Fig 18 style): now, in 30, 60 and 90 days.
gauge_svg(row) -> SVG text for one station (a buoy_stations / station row with hss, hss_d1-30, ...).
Text is rendered by the browser (Thai fonts), so the SVG can be used directly in <img> or inline."""
import math
from html import escape

COLORS = ["#C8FAFA", "#FFF000", "#FAAA0A", "#F00000", "#960000", "#A05024", "#F000F0"]
NAMES = ["No Stress", "Watch", "Warning", "Alert 1", "Alert 2", "Alert 3", "Alert 4"]
NAMES_TH = ["ไม่มีภาวะความร้อน", "เฝ้าระวัง", "เตือนภัย", "ภัยระดับ 1", "ภัยระดับ 2", "ภัยระดับ 3", "ภัยระดับ 4"]
FONT = "Sarabun, 'Noto Sans Thai', 'Leelawadee UI', Tahoma, sans-serif"
INK, BLUE, MUTED = "#1d2433", "#1f4e9c", "#5b6475"


def _pt(cx, cy, r, deg):
    a = math.radians(deg)
    return cx + r * math.cos(a), cy - r * math.sin(a)


def _segment(cx, cy, r0, r1, a0, a1, color):
    p = [_pt(cx, cy, r1, a0), _pt(cx, cy, r1, a1), _pt(cx, cy, r0, a1), _pt(cx, cy, r0, a0)]
    return (f'<path d="M{p[0][0]:.1f},{p[0][1]:.1f} A{r1},{r1} 0 0 1 {p[1][0]:.1f},{p[1][1]:.1f} '
            f'L{p[2][0]:.1f},{p[2][1]:.1f} A{r0},{r0} 0 0 0 {p[3][0]:.1f},{p[3][1]:.1f} Z" '
            f'fill="{color}" stroke="#fff" stroke-width="3"/>')


def one_gauge(x, y, label, level, note=None, w=210):
    """One gauge with its top-left corner at (x, y); level 0-6 or None."""
    cx, cy, r1, r0 = x + w / 2, y + 120, 88, 52
    s = [f'<text x="{cx}" y="{y + 22}" text-anchor="middle" font-size="19" font-weight="700" fill="{BLUE}">{escape(label)}</text>']
    for k in range(7):
        a0, a1 = 180 - k * 180 / 7, 180 - (k + 1) * 180 / 7
        s.append(_segment(cx, cy, r0, r1, a0, a1, COLORS[k] if level is not None else "#e3e6eb"))
    if level is not None:
        ang = 180 - (level + 0.5) * 180 / 7
        tx, ty = _pt(cx, cy, r1 - 12, ang)
        s.append(f'<line x1="{cx}" y1="{cy}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#222" stroke-width="7" stroke-linecap="round"/>')
    s.append(f'<circle cx="{cx}" cy="{cy}" r="11" fill="#222"/>')
    s.append(f'<text x="{cx}" y="{cy + 46}" text-anchor="middle" font-size="34" font-weight="700" fill="{INK}">'
             f'{"–" if level is None else level}</text>')
    fill = COLORS[level] if level is not None else "#eef0f3"
    txt = f"{NAMES[level]} : {NAMES_TH[level]}" if level is not None else "ไม่มีข้อมูล"
    s.append(f'<rect x="{x + 4}" y="{cy + 58}" width="{w - 8}" height="32" fill="{fill}"/>')
    fs = 15 if len(txt) <= 20 else 13
    s.append(f'<text x="{cx}" y="{cy + 80}" text-anchor="middle" font-size="{fs}" fill="#000">{escape(txt)}</text>')
    if note:
        s.append(f'<text x="{cx}" y="{cy + 108}" text-anchor="middle" font-size="13" fill="{MUTED}">{escape(note)}</text>')
    return "\n".join(s)


def legend(x, y, w):
    cw = w / 7
    s = []
    for k in range(7):
        tc = "#fff" if k >= 3 else "#000"
        s.append(f'<rect x="{x + k * cw + 2:.1f}" y="{y}" width="{cw - 4:.1f}" height="44" fill="{COLORS[k]}"/>')
        s.append(f'<text x="{x + k * cw + cw / 2:.1f}" y="{y + 18}" text-anchor="middle" font-size="13" fill="{tc}">{k}  {NAMES[k]}</text>')
        s.append(f'<text x="{x + k * cw + cw / 2:.1f}" y="{y + 36}" text-anchor="middle" font-size="13" fill="{tc}">{NAMES_TH[k]}</text>')
    return "\n".join(s)


def gauge_svg(row, title=None):
    W, H = 900, 380
    title = title or f'{row.get("buoy_id", row.get("station", ""))}  {row.get("site_name", "")}  {row.get("area", "")}'.strip()
    src = row.get("source")
    if src == "logger":
        sub = (f'วันที่ {row.get("date", "")} · สถานี Data Logger (NOAA CRW) · เกณฑ์ฟอกขาว {row.get("threshold", "–")} °C'
               f' · SST เฉลี่ย 5 วัน {row.get("temp_5d", "–")} °C')
    else:
        lab = {"buoy": "ทุ่น", "buoy + CRW reanalysis": "ทุ่น + CRW reanalysis",
               "CRW reanalysed by nearby buoy": "CRW ปรับด้วยทุ่นข้างเคียง"}.get(src, "NOAA CRW (รอข้อมูลทุ่น)")
        dd = row.get("latest_date") if row.get("latest_days_ahead") else row.get("date", "")
        sub = (f'วันที่ {dd} (ดาวเทียมถึง {row.get("date", "")}) · แหล่งข้อมูล: {lab} · ข้อมูลทุ่น {row.get("buoy_days_30", 0)}/30 วัน'
               f' · เกณฑ์ฟอกขาว {row.get("threshold", "–")} °C · อุณหภูมิเฉลี่ย 5 วัน {row.get("temp_5d", "–")} °C')
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#fff"/>',
         f'<text x="16" y="30" font-size="21" font-weight="700" fill="{INK}">{escape(title)}</text>',
         f'<text x="16" y="54" font-size="13" fill="{MUTED}">{escape(sub)}</text>']
    now_key, now_lab = "hss", "ปัจจุบัน"
    if row.get("latest_hss") is not None and row.get("latest_days_ahead"):
        d = str(row.get("latest_date", ""))
        now_key, now_lab = "latest_hss", f"ปัจจุบัน ({d[8:10]}/{d[5:7]})"
    for k, (lab, key) in enumerate([(now_lab, now_key), ("ในอีก 30 วัน", "hss_d1-30"),
                                    ("ในอีก 60 วัน", "hss_d31-60"), ("ในอีก 90 วัน", "hss_d61-90")]):
        v = row.get(key)
        s.append(one_gauge(12 + k * 222, 66, lab, None if v is None else int(v), None if k == 0 else "พยากรณ์ (ทดสอบ)"))
        if k == 0:                                  # the six 5-day blocks behind the score (oldest -> newest)
            bl = str(row.get("latest_blocks" if key == "latest_hss" else "hss_blocks") or "")
            if len(bl) == 6:
                x0 = 12 + 105 - 3 * 26 + 2
                for j, ch in enumerate(bl):
                    col = {"1": "#F00000", "0": "#d9dde3"}.get(ch, "#ffffff")
                    s.append(f'<rect x="{x0 + j * 26}" y="{66 + 120 + 96}" width="22" height="14" rx="3" fill="{col}" stroke="#8a94a6" stroke-width="1"/>')
                s.append(f'<text x="{12 + 105}" y="{66 + 120 + 126}" text-anchor="middle" font-size="12" fill="{MUTED}">6 ช่วง × 5 วัน · แดง = เกินเกณฑ์</text>')
    s.append(legend(16, H - 52, W - 32))
    s.append("</svg>")
    return "\n".join(s)
