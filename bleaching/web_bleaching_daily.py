# -*- coding: utf-8 -*-
"""
web_bleaching_daily.py  --  daily coral bleaching products for the DMCR website (test version, Dec 2569)
Methods = monthly report November 2569 (sections 5, 8, 9.2, 9.3).

One run makes, for one day (DAY):
  GRID (5 km, Thai waters: Andaman Sea and Gulf of Thailand; REGION below)
    1. CRW_SST      sea surface temperature (deg C)                       NOAA CRW CoralTemp
    2. MMM          maximum monthly mean 1985-2012 (deg C)                static/crw_mmm_sst_thailand_1985-2012.nc
    3. HOTSPOT      SST - MMM, negative values set to 0 (deg C)           NOAA method
    4. DHW          sum of HotSpot >= 1 over the last 84 days / 7 (deg C-weeks)
    5. BAA          NOAA Bleaching Alert Area, 8 levels 0-7 (Dec 2023 version)
    6. HSS          project 30-day Heat Stress Score 0-6 (6 blocks of 5-day mean SST > MMM + 1.0)
    7. RISK_LEVEL   project Bleaching Risk Level 0-6 (= HSS, 7 levels, colours of NOAA levels 0-6)
    Buoy reanalysis (report 9.3 method A): when QC'd buoy data exist (input_buoy/buoy_daily.csv), SST and MMM of
    the cells around each buoy are corrected (SST' = CRW + Delta, MMM' = MMM + Delta_MMM, L = 10 km) before
    HSS is computed.  NOAA layers (HOTSPOT, DHW, BAA) always use the original CRW SST.
  STATIONS (static/station_thresholds.csv, any region; nearest CRW cell)
    station_daily    : SST, 5-day SST, MMM, threshold, HotSpot, DHW, BAA, HSS, risk level
    station_forecast : SST and HSS forecast for days 1-30, 31-60, 61-90 (regression fitted on Data Logger
                       temperature, report 9.3; forecast criterion lowered by 0.5 deg C)
  BUOY STATIONS (static/buoy_sites.csv rows with coordinates)
    buoy_stations    : project level 0-6 from the buoy's own QC'd daily temperature (CRW SST' on days without
                       buoy data) + forecast, and gauge/<buoy_id>.svg (report Fig 18 style)

Outputs (OUT/YYYYMMDD/):
    grid_YYYYMMDD.nc, grid_YYYYMMDD.csv, png/<layer>_YYYYMMDD.png (+ png/bounds.json)
    station_daily_YYYYMMDD.csv / .json, station_forecast_YYYYMMDD.csv / .json
    and OUT/latest.json

Input SST: NOAA CRW daily 5 km (ERDDAP dataset dhw_5km).  Minimum 30 days (HSS); DHW needs 84 days unless the
files carry CRW_DHW (then NOAA's DHW/HotSpot are used); the forecast needs 60 days; 150 days recommended.
    DOWNLOAD = True  -> downloads from ERDDAP (needs internet)
    DOWNLOAD = False -> reads CRW_FILES (ERDDAP .nc files with CRW_SST, time x latitude x longitude)

Requires only: numpy, pandas, scipy, matplotlib  (Python 3.9+).  Spyder: press F5.  Command line:
    python web_bleaching_daily.py                 (latest day in the data)
    python web_bleaching_daily.py 2024-05-10      (a given day)
"""
import os
import sys
import json
import glob
import urllib.request
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
from scipy.io import netcdf_file

# ======================================================================
# SETTINGS
# ======================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
OUT = os.path.join(HERE, "web_output")
DAY = None                          # None = latest day in the SST data, or "2024-05-10"
DOWNLOAD = False                    # True = download the last DAYS_NEEDED days from ERDDAP
CRW_FILES = sorted(glob.glob(os.path.join(HERE, "input_crw", "*.nc")))
# also works with the daily raw files of download_crw_products.py (October report), e.g.
# CRW_FILES = sorted(glob.glob(r"C:\...\Data\plots\noaa_crw\raw\*\crw5km_*_raw.nc"))[-150:]
# (raw ERDDAP files are NetCDF3; the compressed "clipped" NetCDF4 files need xarray and are not read here)
REGIONS = {"thailand": dict(lat_min=5.50, lat_max=14.00, lon_min=95.50, lon_max=103.50),   # Andaman Sea + Gulf of Thailand
           "east": dict(lat_min=11.40, lat_max=13.90, lon_min=99.80, lon_max=102.90),       # eastern Gulf of Thailand
           "gulf": dict(lat_min=5.50, lat_max=14.00, lon_min=99.00, lon_max=103.50),
           "andaman": dict(lat_min=5.50, lat_max=10.50, lon_min=95.50, lon_max=99.00)}
REGION = REGIONS["thailand"]
ERDDAP = "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km"
DAYS_NEEDED = 150                   # 84 for DHW, 60 for forecast predictors, plus spare days
# ---- BLEACHING CRITERIA (edit here) ---------------------------------
# Bleaching threshold = MMM + delta.  delta is set in three places:
#   THRESHOLD_ADD                 default delta for every map cell (1.0 deg C, report section 5)
#   static/threshold_areas.csv    delta for map cells within radius_km of a buoy area (rows with active = 1)
#   static/station_thresholds.csv column "delta" for each Data Logger station (station table and forecast)
THRESHOLD_ADD = 1.0
USE_THRESHOLD_AREAS = True          # False = use THRESHOLD_ADD everywhere on the map
# ---- BUOY REANALYSIS OF NEIGHBOURING CELLS (report 9.3, method A) -------
USE_BUOYS = True                    # False = CRW SST only
BUOY_DAILY = os.path.join(HERE, "input_buoy", "buoy_daily.csv")   # dec_buoy_qc.py output: buoy_id, date, ctd_temp
BUOY_SITES = os.path.join(STATIC, "buoy_sites.csv")              # buoy_id, latitude, longitude, active, ...
BUOY_TEMP_COLUMN = "ctd_temp"
BUOY_L_KM = 10.0                    # influence radius L: weight = exp[-(r/L)^2]
FORECAST_GRID_REGION = "east"      # coefficients (forecast_coefficients_daily.csv) used for the gridded SST prediction
BUOY_MIN_DAYS = 10                  # a buoy is used when it has >= 10 QC days in the last 30 days
MAKE_PNG = True
# ======================================================================

BAA_NAMES = ["No Stress", "Bleaching Watch", "Bleaching Warning", "Alert Level 1", "Alert Level 2",
             "Alert Level 3", "Alert Level 4", "Alert Level 5"]
BAA_COLORS = ["#C8FAFA", "#FFF000", "#FAAA0A", "#F00000", "#960000", "#A05024", "#F000F0", "#7800B4"]
RISK_NAMES = ["No Stress", "Watch", "Warning", "Alert 1", "Alert 2", "Alert 3", "Alert 4"]
RISK_NAMES_TH = ["ไม่มีภาวะความร้อน", "เฝ้าระวัง", "เตือนภัย", "ภัยระดับ 1", "ภัยระดับ 2", "ภัยระดับ 3", "ภัยระดับ 4"]
RISK_COLORS = BAA_COLORS[:7]


# ----------------------------------------------------------------------
# 1. SST input
# ----------------------------------------------------------------------
def download_crw(day_end, n_days, path):
    """Download CRW_SST for REGION and the n_days ending day_end from ERDDAP (netCDF3)."""
    t0 = (day_end - pd.Timedelta(days=n_days - 1)).strftime("%Y-%m-%dT12:00:00Z")
    t1 = day_end.strftime("%Y-%m-%dT12:00:00Z")
    r = REGION
    for la in [(r["lat_max"], r["lat_min"]), (r["lat_min"], r["lat_max"])]:   # latitude may be stored N->S
        url = (f"{ERDDAP}.nc?CRW_SST[({t0}):1:({t1})][({la[0]}):1:({la[1]})]"
               f"[({r['lon_min']}):1:({r['lon_max']})]")
        try:
            print("download", url)
            with urllib.request.urlopen(url, timeout=900) as f:
                data = f.read()
            if data[:3] == b"CDF":
                open(path, "wb").write(data)
                return [path]
        except Exception as e:  # wrong latitude order -> try the other one
            print("   failed:", e)
    raise SystemExit("ERDDAP download failed; download manually and set DOWNLOAD = False")


def read_crw(files):
    """Read one or more ERDDAP CRW files (one day or many days; time x latitude x longitude), keep REGION,
    and put them on one regular 0.05 deg grid.  Returns dates, lat (ascending), lon (ascending),
    sst [time, lat, lon] and extra = {"CRW_DHW": [...], "CRW_HOTSPOT": [...]} when the files contain them
    (NOAA's own values are then used for DHW and HotSpot)."""
    r = REGION
    parts = []
    for f in files:
        d = netcdf_file(f, "r", mmap=False, maskandscale=True)
        t = pd.to_datetime(d.variables["time"][:].astype("int64"), unit="s").normalize()
        la = d.variables["latitude"][:].astype(float)
        lo = d.variables["longitude"][:].astype(float)
        iy = np.where((la >= r["lat_min"] - 1e-6) & (la <= r["lat_max"] + 1e-6))[0]
        ix = np.where((lo >= r["lon_min"] - 1e-6) & (lo <= r["lon_max"] + 1e-6))[0]
        if len(iy) == 0 or len(ix) == 0:
            d.close(); continue
        vals = {}
        for name in ("CRW_SST", "CRW_DHW", "CRW_HOTSPOT"):
            if name in d.variables:
                v = np.ma.filled(d.variables[name][:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1].astype("float32"), np.nan)
                v[(v < -50) | (v > 100)] = np.nan
                vals[name] = v
        d.close()
        vals["CRW_SST"][(vals["CRW_SST"] < -5) | (vals["CRW_SST"] > 45)] = np.nan
        parts.append((t, la[iy[0]:iy[-1] + 1], lo[ix[0]:ix[-1] + 1], vals))
    if not parts:
        raise SystemExit("the CRW files do not cover REGION")
    dates = pd.DatetimeIndex(sorted(set().union(*[set(p[0]) for p in parts])))
    lat = np.round(np.arange(min(p[1].min() for p in parts), max(p[1].max() for p in parts) + 0.001, 0.05), 3)
    lon = np.round(np.arange(min(p[2].min() for p in parts), max(p[2].max() for p in parts) + 0.001, 0.05), 3)
    full = pd.date_range(dates[0], dates[-1])          # missing days -> NaN rows
    out = {}
    for t, la, lo, vals in parts:
        it = full.get_indexer(t)
        iy = np.rint((la - lat[0]) / 0.05).astype(int)
        ix = np.rint((lo - lon[0]) / 0.05).astype(int)
        for name, v in vals.items():
            if name not in out:
                out[name] = np.full((len(full), len(lat), len(lon)), np.nan, "float32")
            blk = out[name][np.ix_(it, iy, ix)]
            out[name][np.ix_(it, iy, ix)] = np.where(np.isnan(v), blk, v)
    sst = out.pop("CRW_SST")
    return full, lat, lon, sst, out


def read_mmm(lat, lon):
    d = netcdf_file(os.path.join(STATIC, "crw_mmm_sst_thailand_1985-2012.nc"), "r", mmap=False)
    mla = d.variables["lat"][:].astype(float)
    mlo = d.variables["lon"][:].astype(float)
    m = d.variables["sst"][:].astype("float32")
    d.close()
    iy = np.abs(mla[:, None] - lat[None, :]).argmin(0)
    ix = np.abs(mlo[:, None] - lon[None, :]).argmin(0)
    m = m[np.ix_(iy, ix)]
    return np.where((m > 0) & (m < 50), m, np.nan)


def read_clim_month(lat, lon):
    """NOAA CRW monthly mean SST climatology 1985-2012 (12, ny, nx) on the SST grid (same file as the MMM)."""
    d = netcdf_file(os.path.join(STATIC, "crw_mmm_sst_thailand_1985-2012.nc"), "r", mmap=False)
    mla = d.variables["lat"][:].astype(float)
    mlo = d.variables["lon"][:].astype(float)
    m = d.variables["clim_month"][:].astype("float32")
    d.close()
    iy = np.abs(mla[:, None] - lat[None, :]).argmin(0)
    ix = np.abs(mlo[:, None] - lon[None, :]).argmin(0)
    m = m[:, iy][:, :, ix]
    return np.where((m > 0) & (m < 50), m, np.nan)


def clim_daily(clim_month, days):
    """Daily climatology for each date in `days` (n, ny, nx): linear interpolation between the monthly means,
    each placed on the middle day of its month (cyclic Dec-Jan), as NOAA CRW does for its SST anomaly."""
    mid = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])
    out = []
    for d in pd.DatetimeIndex(days):
        x = min(d.dayofyear, 365) - 0.5
        k1 = np.searchsorted(mid, x)                   # first mid-month day >= x
        k0 = (k1 - 1) % 12
        k1 = k1 % 12
        x0, x1 = mid[k0], mid[k1]
        if x1 <= x0:
            x1 += 365
        xx = x + 365 if x < x0 else x
        w = (xx - x0) / (x1 - x0)
        out.append((1 - w) * clim_month[k0] + w * clim_month[k1])
    return np.array(out, dtype="float32")


def grid_forecast(sst60, dates60, clim_month, coef):
    """Gridded SST prediction from NOAA CRW (report 9.3 regression, applied to every cell; CRW scale).
    sst60 : CRW SST (60, ny, nx) for the 60 days ending on the issue day
    A = CRW - C (C = daily climatology, clim_daily); A30, A7 = means of the last 30 / 7 days,
    S60 = linear trend of A over 60 days x 30;  A_hat(k) = a_k + b_k A30 + c_k A7 + d_k S60, k = 1-90;
    SST_hat(k) = C(day k) + A_hat(k).  Cells need >= 45 of 60 and >= 5 of the last 7 days.
    Returns dict m -> (mean SST_hat, mean A_hat) for days 1-30, 31-60, 61-90."""
    n, ny, nx = sst60.shape
    C = clim_daily(clim_month, dates60)
    A = (sst60 - C).reshape(n, -1)
    ok = (np.sum(~np.isnan(A), 0) >= 45) & (np.sum(~np.isnan(A[-7:]), 0) >= 5)
    Af = pd.DataFrame(A[:, ok]).interpolate(limit_direction="both").values
    A30, A7 = Af[-30:].mean(0), Af[-7:].mean(0)
    x = np.arange(n) - (n - 1) / 2
    S60 = (x[:, None] * (Af - Af.mean(0))).sum(0) / (x ** 2).sum() * 30
    fut = pd.date_range(pd.Timestamp(dates60[-1]) + pd.Timedelta(days=1), periods=90)
    Cf = clim_daily(clim_month, fut).reshape(90, -1)[:, ok]
    Ah = coef.a.values[:, None] + coef.b_A30.values[:, None] * A30 + coef.c_A7.values[:, None] * A7 \
        + coef.d_S60.values[:, None] * S60
    out = {}
    for m in (1, 2, 3):
        s = slice((m - 1) * 30, m * 30)
        t, a = np.full(ny * nx, np.nan, "float32"), np.full(ny * nx, np.nan, "float32")
        t[ok] = (Ah[s] + Cf[s]).mean(0)
        a[ok] = Ah[s].mean(0)
        out[m] = (t.reshape(ny, nx), a.reshape(ny, nx))
    return out, fut


# ----------------------------------------------------------------------
# 2. Equations
# ----------------------------------------------------------------------
def hotspot(sst, mmm):
    """NOAA HotSpot = SST - MMM; negative values are shown as 0."""
    return np.where(np.isnan(sst) | np.isnan(mmm), np.nan, np.maximum(sst - mmm, 0.0))


def dhw(sst84, mmm):
    """NOAA Degree Heating Week: sum over the last 84 days of HotSpot values >= 1 deg C, divided by 7."""
    hs = sst84 - mmm
    with np.errstate(invalid="ignore"):
        v = np.nansum(np.where(hs >= 1.0, hs, 0.0), axis=0) / 7.0
    return np.where(np.isnan(mmm) | np.all(np.isnan(sst84), axis=0), np.nan, v)


def baa(hs, dh):
    """NOAA Bleaching Alert Area, 8 levels (Dec 2023):
    0 No Stress: HotSpot <= 0 | 1 Watch: 0 < HotSpot < 1 | 2 Warning: HotSpot >= 1 and 0 < DHW < 4
    3-7 Alert Level 1-5: HotSpot >= 1 and DHW >= 4, 8, 12, 16, 20."""
    lev = np.zeros(hs.shape, "int8")
    with np.errstate(invalid="ignore"):
        lev[hs > 0] = 1
        hot = hs >= 1.0
        lev[hot & (dh > 0)] = 2
        for k, lo in enumerate([4, 8, 12, 16, 20]):
            lev[hot & (dh >= lo)] = 3 + k
    lev[np.isnan(hs)] = -1
    return lev


def hss30(sst30, thr, block=5, min_days=3):
    """SCORE 0-6 IS CALCULATED HERE.  Project Heat Stress Score 0-6: the last 30 days are split into 6 blocks of 5 days;
    a block scores 1 when its mean SST is above the threshold (a block needs >= 3 valid days)."""
    x = sst30[-30:].reshape((6, block) + sst30.shape[1:])
    good = np.sum(~np.isnan(x), axis=1) >= min_days
    with np.errstate(all="ignore"):
        m = np.nanmean(x, axis=1)
        s = np.sum(good & (m > thr), axis=0).astype("float32")
    s[np.all(np.isnan(sst30[-30:]), axis=0) | np.isnan(thr)] = np.nan
    return s


def blocks30(sst30, thr, block=5, min_days=3):
    """The six 5-day blocks of the last 30 days (oldest first): block mean - threshold, NaN when < min_days.
    Returns (excess (6, ...), score string per cell is built by the callers)."""
    x = sst30[-30:].reshape((6, block) + sst30.shape[1:])
    good = np.sum(~np.isnan(x), axis=1) >= min_days
    with np.errstate(all="ignore"):
        m = np.nanmean(x, axis=1)
    return np.where(good, m - thr, np.nan)


def hsa30(sst30, thr, block=5, min_days=3):
    """Project DHW = 30-day heat accumulation (degC-weeks): for each of the six 5-day blocks, the part of the block mean
    above the threshold (0 when not above), times 5 days, summed over the 6 blocks and divided by 7.
    Same blocks as hss30; HSS counts the blocks above the threshold, HSA adds up how far above they are."""
    ex = blocks30(sst30, thr, block, min_days)
    with np.errstate(all="ignore"):
        s = np.nansum(np.where(ex > 0, ex, 0.0), axis=0) * block / 7.0
    s = np.asarray(s, "float32")
    s[np.all(np.isnan(ex), axis=0)] = np.nan
    return s


def hotspot_proj30(sst30, thr, block=5, min_days=3):
    """Project HotSpot (degC): mean of the latest 5-day block minus the project threshold (MMM' + delta);
    negative values are set to 0. NOAA's HotSpot (daily SST - MMM) is kept separately."""
    ex = blocks30(sst30, thr, block, min_days)[-1]
    return np.where(np.isnan(ex), np.nan, np.maximum(ex, 0.0)).astype("float32")


def block_flags(sst30, thr):
    """'011001' = score of each 5-day block, oldest first ('-' = not enough data). For one station series."""
    ex = blocks30(np.asarray(sst30, float)[:, None], np.array([thr]))[:, 0]
    return "".join("-" if np.isnan(e) else ("1" if e > 0 else "0") for e in ex)


def map_delta(lat, lon):
    """delta (deg C) for every map cell: THRESHOLD_ADD, or the delta of the nearest active buoy area
    in static/threshold_areas.csv when the cell is within that area's radius_km."""
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    delta = np.full(LA.shape, THRESHOLD_ADD, "float32")
    f = os.path.join(STATIC, "threshold_areas.csv")
    if not (USE_THRESHOLD_AREAS and os.path.exists(f)):
        return delta
    A = pd.read_csv(f, encoding="utf-8-sig")
    A = A[A.active == 1]
    best = np.full(LA.shape, np.inf)
    for a in A.itertuples():
        km = np.hypot((LA - a.lat) * 111.0, (LO - a.lon) * 111.0 * np.cos(np.radians(a.lat)))
        use = (km <= a.radius_km) & (km < best)
        delta[use] = a.delta
        best[use] = km[use]
    return delta


def buoy_adjustment(dates, lat, lon, sst, mmm, i0, i1):
    """Report 9.3 method A.  For days i0..i1 returns
         dsst [t, y, x]  Delta(x,d) = sum_j w_j b_j(d) / max(1, sum_j w_j)   (added to CRW SST)
         dmmm [y, x]     Delta_MMM(x) = sum_j w_j m_j / max(1, sum_j w_j)     (added to MMM)
         wsum [y, x]     sum of weights on the last day (0 = no buoy influence)
         status          one row per buoy
       b_j(d) = median(buoy - CRW at the buoy cell) over d-29..d, needs >= BUOY_MIN_DAYS days
                (earlier days of the window take the first valid b_j, so SST' and MMM' stay on one scale)
       m_j    = buoy - CRW bias of the MMM month: column mmm_bias in buoy_sites.csv, else the bias of the
                nearest Data Logger (station_monthly_bias.csv, nearest_logger column), else b_j of the last day
       w_j(x) = exp[-(r_xj / L)^2], r = distance from cell x to buoy j (km)."""
    nt = i1 - i0 + 1
    dsst = np.zeros((nt, len(lat), len(lon)), "float32")
    dmmm = np.zeros((len(lat), len(lon)), "float32")
    wsum = np.zeros((len(lat), len(lon)), "float32")
    if not (USE_BUOYS and os.path.exists(BUOY_DAILY) and os.path.exists(BUOY_SITES)):
        return dsst, dmmm, wsum, []
    S = pd.read_csv(BUOY_SITES, encoding="utf-8-sig")
    S = S[S.latitude.notna() & S.longitude.notna() & (S.get("active", 1) != 0)]
    D = pd.read_csv(BUOY_DAILY, parse_dates=["date"], encoding="utf-8-sig")
    BI = pd.read_csv(os.path.join(STATIC, "station_monthly_bias.csv"))
    STT = pd.read_csv(os.path.join(STATIC, "station_thresholds.csv")).set_index("station")
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    num = np.zeros((nt, len(lat), len(lon))); den = np.zeros((nt, len(lat), len(lon)))
    mnum = np.zeros((len(lat), len(lon))); mden = np.zeros((len(lat), len(lon)))
    s0 = max(0, i0 - 29)
    span = dates[s0:i1 + 1]
    status = []
    for s in S.itertuples():
        g = D[D.buoy_id == s.buoy_id].set_index("date")[BUOY_TEMP_COLUMN]
        if g.empty:
            status.append(dict(buoy_id=s.buoy_id, used=False, reason="no data")); continue
        d2 = (LA - s.latitude) ** 2 + (LO - s.longitude) ** 2
        d2[np.all(np.isnan(sst[i0:i1 + 1]), axis=0)] = np.inf
        iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
        diff = pd.Series(g.reindex(span).values - sst[s0:i1 + 1, iy, ix], index=span)
        b = diff.rolling(30, min_periods=BUOY_MIN_DAYS).median().iloc[-nt:]           # b_j(d), d = i0..i1
        if not np.isnan(b.iloc[-1]):
            b = b.bfill()          # days before the buoy had 10 QC days use its first valid b_j (same scale as MMM')
        b = b.values
        km = np.hypot((LA - s.latitude) * 111.0, (LO - s.longitude) * 111.0 * np.cos(np.radians(s.latitude)))
        w = np.exp(-(km / BUOY_L_KM) ** 2)
        ok = ~np.isnan(b)
        num[ok] += w[None] * b[ok, None, None]; den[ok] += w[None]
        if not ok[-1]:
            status.append(dict(buoy_id=s.buoy_id, used=False, reason=f"< {BUOY_MIN_DAYS} QC days in last 30")); continue
        m = getattr(s, "mmm_bias", np.nan)
        src = "buoy_sites.csv"
        if pd.isna(m) and isinstance(getattr(s, "nearest_logger", None), str) and s.nearest_logger in STT.index:
            mon = int(STT.at[s.nearest_logger, "mmm_month"])
            m = BI[(BI.station == s.nearest_logger) & (BI.month == mon)].bias_logger_minus_crw.iloc[0]; src = f"Data Logger {s.nearest_logger}"
        if pd.isna(m):
            m = b[-1]; src = "b_j of the last day"
        mnum += w * m; mden += w
        status.append(dict(buoy_id=s.buoy_id, used=True, lat=s.latitude, lon=s.longitude, crw_lat=float(lat[iy]), crw_lon=float(lon[ix]),
                           qc_days_30=int(g.reindex(span[-30:]).notna().sum()), b_sst=round(float(b[-1]), 3),
                           mmm_bias=round(float(m), 3), mmm_bias_source=src))
    dsst = (num / np.maximum(1.0, den)).astype("float32")
    dmmm = (mnum / np.maximum(1.0, mden)).astype("float32")
    return dsst, dmmm, den[-1].astype("float32"), status


def risk_level(score):
    """Project Bleaching Risk Level 0-6 = HSS (one level per score), -1 = no data."""
    s = np.asarray(score, float)
    return np.where(np.isnan(s), -1, np.clip(np.rint(np.nan_to_num(s)), 0, 6)).astype("int8")


def station_forecast(t_obs, clim_doy, bias_month, dates, coef, thr_logger, lower):
    """SST and HSS forecast at one station (report 9.2-9.3, equation fitted on Data Logger temperature).
    t_obs      : CRW SST at the station cell for the 60 days ending on the issue day
    clim_doy   : CRW daily climatology 1991-2020 (doy 1-365) at the cell
    bias_month : logger - CRW mean difference for months 1-12
    Steps: T = CRW + bias (logger scale); C = clim + bias; A = T - C
           A30 = mean A last 30 d, A7 = mean A last 7 d, S60 = linear trend of A over 60 d x 30
           A_hat(k) = a_k + b_k A30 + c_k A7 + d_k S60 (k = 1-90 days ahead); T_hat(k) = A_hat(k) + C(day k)
           HSS forecast for days 1-30, 31-60, 61-90 = number of 5-day blocks with mean T_hat > threshold - lower
           (hss0 = same without lowering, for comparison)."""
    past = dates[-60:]
    b_p = bias_month[past.month - 1]
    T = pd.Series(t_obs[-60:] + b_p, index=past)
    if T.notna().sum() < 45 or T.iloc[-7:].notna().sum() < 5:
        return None
    T = T.interpolate(limit_direction="both")
    C = clim_doy[np.minimum(past.dayofyear, 365) - 1] + b_p
    A = T.values - C
    A30, A7 = A[-30:].mean(), A[-7:].mean()
    S60 = np.polyfit(np.arange(60), A, 1)[0] * 30
    fut = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=90)
    Cf = clim_doy[np.minimum(fut.dayofyear, 365) - 1] + bias_month[fut.month - 1]
    Ahat = coef.a.values + coef.b_A30.values * A30 + coef.c_A7.values * A7 + coef.d_S60.values * S60
    That = Ahat + Cf
    out = dict(A30=A30, A7=A7, S60=S60, dates=fut, path=That)
    for m in (1, 2, 3):
        seg = That[(m - 1) * 30:m * 30]
        out[f"sst_m{m}"] = seg.mean()
        out[f"hss_m{m}"] = int((seg.reshape(6, 5).mean(1) > thr_logger - lower).sum())
        out[f"hss0_m{m}"] = int((seg.reshape(6, 5).mean(1) > thr_logger).sum())
    return out


def buoy_stations(dates, i0, i, lat, lon, sst, sstp, mmm, dmmm, bstat, valid, CL, BI, ST, CO_ALL):
    """Project bleaching level 0-6 at every buoy station (buoy_sites.csv rows with coordinates, active = 1).
    Daily temperature of the last 30 days: QC'd buoy temperature (input_buoy/buoy_daily.csv) on the days it
    exists, otherwise SST' of the buoy cell (CRW + Delta, report 9.3).  Threshold (same scale as the series):
        theta_j = MMM(cell) + m_j + delta_j      m_j = MMM bias of the buoy (buoy_adjustment); a buoy without
                                                 its own data takes Delta_MMM of its cell (0 = CRW only)
    HSS = number of 5-day blocks (>= 3 days) with mean > theta_j; level = HSS.  Forecast 1-30/31-60/61-90 days:
    regression of report 9.3 with the nearest Data Logger's climatology and bias (station_forecast).
    Returns rows (one per buoy, with the forecast) for the website gauges."""
    if not os.path.exists(BUOY_SITES):
        return []
    S = pd.read_csv(BUOY_SITES, encoding="utf-8-sig")
    S = S[S.latitude.notna() & S.longitude.notna() & (S.get("active", 1) != 0)]
    D = pd.read_csv(BUOY_DAILY, parse_dates=["date"], encoding="utf-8-sig") if os.path.exists(BUOY_DAILY) else None
    st = {b["buoy_id"]: b for b in bstat}
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    span = dates[i0:i + 1]
    out = []
    for s in S.itertuples():
        d2 = (LA - s.latitude) ** 2 + (LO - s.longitude) ** 2
        d2[~valid] = np.inf
        iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
        if np.hypot(lat[iy] - s.latitude, (lon[ix] - s.longitude) * np.cos(np.radians(s.latitude))) * 111.0 > 15:
            continue
        b = st.get(s.buoy_id, {})
        used = bool(b.get("used"))
        delta = float(s.delta) if "delta" in S.columns and not pd.isna(s.delta) else THRESHOLD_ADD
        m_j = float(b["mmm_bias"]) if used else float(dmmm[iy, ix])     # no own data: MMM' of the cell (neighbour buoys)
        nb = (not used) and abs(float(sstp[-1, iy, ix] - sst[i, iy, ix])) > 1e-6 if not np.isnan(sst[i, iy, ix]) else False
        theta = float(mmm[iy, ix]) + m_j + delta
        series = pd.Series(sstp[:, iy, ix], index=span)          # SST' (= CRW where no buoy)
        obs = pd.Series(np.nan, index=span)
        if D is not None and used:
            obs = D[D.buoy_id == s.buoy_id].set_index("date")[BUOY_TEMP_COLUMN].reindex(span)
        t30 = obs.iloc[-30:].where(obs.iloc[-30:].notna(), series.iloc[-30:])
        h = hss30(t30.values[:, None], np.array([theta]))[0]
        n_obs = int(obs.iloc[-30:].notna().sum())
        source = ("buoy" if n_obs >= 24 else "buoy + CRW reanalysis") if used else \
                 ("CRW reanalysed by nearby buoy" if nb else "CRW (waiting for buoy data)")
        row = dict(buoy_id=s.buoy_id, site_name=getattr(s, "site_name", ""), area=getattr(s, "area", ""),
                   province=getattr(s, "province", "") if isinstance(getattr(s, "province", ""), str) else "",
                   lat=float(s.latitude), lon=float(s.longitude), date=f"{dates[i]:%Y-%m-%d}",
                   buoy_used=used, buoy_days_30=n_obs, source=source,
                   temp_today=None if np.isnan(t30.iloc[-1]) else round(float(t30.iloc[-1]), 2),
                   temp_5d=round(float(np.nanmean(t30.values[-5:])), 2), mmm_cell=round(float(mmm[iy, ix]), 2),
                   mmm_bias=round(m_j, 3), delta=delta, threshold=round(theta, 3),
                   hss=None if np.isnan(h) else int(h))
        hsa = hsa30(t30.values[:, None], np.array([theta]))[0]
        hsp = hotspot_proj30(t30.values[:, None], np.array([theta]))[0]
        row.update(hss_blocks=block_flags(t30.values, theta),
                   hotspot_proj=None if np.isnan(hsp) else round(float(hsp), 2),
                   dhw_proj=None if np.isnan(hsa) else round(float(hsa), 2))
        # latest day of the buoy itself: buoy data can be newer than CRW (CRW lags ~2 days). The 30 days end on the
        # newest buoy day; days without buoy data use SST' (available up to the CRW day only).
        latest = dict(latest_date=row["date"], latest_hss=row["hss"], latest_hotspot_proj=row["hotspot_proj"],
                      latest_dhw_proj=row["dhw_proj"],
                      latest_blocks=row["hss_blocks"], latest_temp=row["temp_today"], latest_days_ahead=0)
        if D is not None and used:
            ob = D[D.buoy_id == s.buoy_id].dropna(subset=[BUOY_TEMP_COLUMN]).set_index("date")[BUOY_TEMP_COLUMN]
            if len(ob) and ob.index.max() > dates[i]:
                dl = ob.index.max()
                span2 = pd.date_range(dl - pd.Timedelta(days=29), dl)
                t2 = ob.reindex(span2)
                t2 = t2.where(t2.notna(), series.reindex(span2)).values
                h2 = hss30(t2[:, None], np.array([theta]))[0]
                a2 = hsa30(t2[:, None], np.array([theta]))[0]
                p2 = hotspot_proj30(t2[:, None], np.array([theta]))[0]
                latest = dict(latest_date=f"{dl:%Y-%m-%d}", latest_hss=None if np.isnan(h2) else int(h2),
                              latest_hotspot_proj=None if np.isnan(p2) else round(float(p2), 2),
                              latest_dhw_proj=None if np.isnan(a2) else round(float(a2), 2),
                              latest_blocks=block_flags(t2, theta), latest_temp=round(float(ob[dl]), 2),
                              latest_days_ahead=int((dl - dates[i]).days))
        row.update(latest)
        # forecast with the nearest Data Logger's climatology and bias
        lg = getattr(s, "nearest_logger", None)
        if not (isinstance(lg, str) and lg in ST.station.values):
            k = ((ST.lat - s.latitude) ** 2 + (ST.lon - s.longitude) ** 2).idxmin(); lg = ST.station[k]
        r = ST[ST.station == lg].iloc[0]
        bias = BI[BI.station == lg].sort_values("month").bias_logger_minus_crw.values
        CO = CO_ALL[CO_ALL.region == getattr(s, "region", r.region)].sort_values("lead_day")
        row["forecast_logger"] = lg
        if len(CO) == 90 and lg in CL.columns:
            m_fc = m_j if (used or nb) else float(bias[int(r.mmm_month) - 1])
            thr_fc = float(mmm[iy, ix]) + m_fc + delta
            f = station_forecast(sst[i0:i + 1, iy, ix], CL[lg].values, bias, span, CO, thr_fc, r.forecast_lower)
            if f is not None:
                for mth, lab in [(1, "1-30"), (2, "31-60"), (3, "61-90")]:
                    row[f"hss_d{lab}"] = f[f"hss_m{mth}"]
                    row[f"sst_d{lab}"] = round(float(f[f"sst_m{mth}"]), 2)
                row["forecast_criterion"] = round(thr_fc - r.forecast_lower, 3)
        for k in ["hss", "latest_hss", "hss_d1-30", "hss_d31-60", "hss_d61-90"]:
            v = row.get(k)
            if v is not None:
                row[k.replace("hss", "risk_name")] = RISK_NAMES[v]
                row[k.replace("hss", "risk_name_th")] = RISK_NAMES_TH[v]
                row[k.replace("hss", "risk_color")] = RISK_COLORS[v]
        out.append(row)
    return out


# ----------------------------------------------------------------------
# 3. Writers
# ----------------------------------------------------------------------
def write_nc(path, day, lat, lon, layers):
    f = netcdf_file(path, "w")
    f.title = "Coral bleaching heat stress products, eastern Gulf of Thailand (DMCR project)"
    f.date = day.strftime("%Y-%m-%d")
    f.source = "NOAA Coral Reef Watch CoralTemp v3.1 SST; MMM NOAA CRW 1985-2012"
    f.createDimension("lat", len(lat))
    f.createDimension("lon", len(lon))
    v = f.createVariable("lat", "f4", ("lat",)); v[:] = lat; v.units = "degrees_north"
    v = f.createVariable("lon", "f4", ("lon",)); v[:] = lon; v.units = "degrees_east"
    for name, (arr, units, long_name) in layers.items():
        if arr.dtype.kind == "i":
            v = f.createVariable(name, "b", ("lat", "lon")); v[:] = arr; v.missing_value = np.int8(-1)
        else:
            v = f.createVariable(name, "f4", ("lat", "lon")); v[:] = np.where(np.isnan(arr), -999.0, arr)
            v._FillValue = np.float32(-999.0)
        v.units = units
        v.long_name = long_name
    f.close()


def write_png(path, arr, kind):
    """Transparent PNG overlay (north up). kind: 'baa', 'risk', 'sst', 'dhw', 'hotspot', 'ssta'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgba
    if kind in ("baa", "risk"):
        cols = BAA_COLORS if kind == "baa" else RISK_COLORS
        rgba = np.zeros(arr.shape + (4,))
        for k, c in enumerate(cols):
            rgba[arr == k] = to_rgba(c)
    else:
        rng = {"sst": (26, 33, "turbo"), "dhw": (0, 16, "YlOrRd"), "hotspot": (0, 3, "YlOrRd"),
               "ssta": (-3, 3, "RdBu_r"), "hsa": (0, 4, "YlOrRd")}[kind]
        cm = plt.get_cmap(rng[2])
        rgba = cm(np.clip((arr - rng[0]) / (rng[1] - rng[0]), 0, 1))
        rgba[np.isnan(arr)] = 0
    plt.imsave(path, rgba[::-1])


def clean(x):
    """NaN -> None so that JSON files stay valid for web browsers."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    if isinstance(x, np.integer):
        return int(x)
    return x


def legends(meta):
    json.dump([{"value": k, "name": n, "color": c} for k, (n, c) in enumerate(zip(BAA_NAMES, BAA_COLORS))],
              open(os.path.join(meta, "legend_noaa_baa.json"), "w"), indent=1)
    json.dump([{"value": k, "hss": k, "name": n, "name_th": t, "color": c}
               for k, (n, t, c) in enumerate(zip(RISK_NAMES, RISK_NAMES_TH, RISK_COLORS))],
              open(os.path.join(meta, "legend_project_risk.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------
def compute_day(dates, lat, lon, sst, extra, i, mmm=None, verbose=True):
    """All equations for one day (index i in dates).  Returns a dict with
    layers {name: (array, units, long_name)}, rows (station_daily), fc_rows / fc_json (station_forecast),
    bstat (buoy status).  Used by main() here and by daily_archive.py (website archive)."""
    day = dates[i]
    win = sst[max(0, i - 83):i + 1]                        # up to 84 days ending on day
    dts = dates[max(0, i - 149):i + 1]
    if mmm is None:
        mmm = read_mmm(lat, lon)
    sst_d = sst[i]
    # HotSpot and DHW: NOAA's own values when the files contain them, otherwise computed (DHW needs 84 days)
    if "CRW_HOTSPOT" in extra and not np.all(np.isnan(extra["CRW_HOTSPOT"][i])):
        hs_raw = extra["CRW_HOTSPOT"][i]
    else:
        hs_raw = np.where(np.isnan(sst_d), np.nan, sst_d - mmm)
    hs = np.where(np.isnan(hs_raw), np.nan, np.maximum(hs_raw, 0.0))
    if "CRW_DHW" in extra and not np.all(np.isnan(extra["CRW_DHW"][i])):
        dh = extra["CRW_DHW"][i]
    elif i >= 83:
        dh = dhw(win, mmm)
    else:
        if verbose: print("  DHW needs 84 days of SST (or CRW_DHW in the files): DHW and BAA left empty")
        dh = np.full(sst_d.shape, np.nan)
    b = baa(hs_raw, dh)
    b[np.isnan(dh) & (b >= 2)] = -1
    # project HSS: SST' = CRW + Delta and MMM' = MMM + Delta_MMM around buoys (both 0 where no buoy)
    i0 = max(0, i - 149)
    dsst, dmmm, wsum, bstat = buoy_adjustment(dates, lat, lon, sst, mmm, i0, i)
    sstp = sst[i0:i + 1] + dsst                          # SST' for days i0..i
    winp = sstp[-30:]
    thr = mmm + dmmm + map_delta(lat, lon)               # bleaching threshold of every map cell = MMM' + delta
    h = hss30(winp, thr)
    hsa = hsa30(winp, thr)                               # project DHW
    hsp = hotspot_proj30(winp, thr)                      # project HotSpot
    rk = risk_level(h)
    with np.errstate(all="ignore"):
        sst5 = np.nanmean(winp[-5:], axis=0)
    if bstat and verbose:
        print("buoys:", ", ".join(f"{r['buoy_id']}={'used' if r['used'] else r.get('reason')}" for r in bstat))

    layers = {"CRW_SST": (sst_d, "degC", "Sea surface temperature (NOAA CRW CoralTemp)"),
              "SST_5D": (sst5, "degC", "Mean SST' of the last 5 days (CRW + buoy correction)"),
              "SST_ADJ": (dsst[-1], "degC", "Buoy correction of SST on this day (Delta, 0 = no buoy)"),
              "MMM_ADJ": (dmmm, "degC", "Buoy correction of MMM (Delta_MMM, 0 = no buoy)"),
              "BUOY_WEIGHT": (wsum, "1", "Sum of buoy weights exp[-(r/L)^2] (0 = no buoy influence)"),
              "MMM": (mmm, "degC", "Maximum Monthly Mean 1985-2012 (NOAA CRW)"),
              "HOTSPOT": (hs, "degC", "HotSpot = SST - MMM (negative set to 0)"),
              "DHW": (dh, "degC-weeks", "Degree Heating Week, 84 days"),
              "BAA": (b, "level", "NOAA Bleaching Alert Area 0-7 (-1 no data)"),
              "THRESHOLD": (thr, "degC", f"Project bleaching threshold MMM + delta (default {THRESHOLD_ADD}, threshold_areas.csv)"),
              "HSS": (h, "count", "Project 30-day Heat Stress Score 0-6"),
              "DHW_PROJ": (hsa, "degC-weeks", "Project DHW: sum over six 5-day blocks of (block mean - threshold) > 0, x 5 / 7"),
              "HOTSPOT_PROJ": (hsp, "degC", "Project HotSpot: latest 5-day mean SST' - threshold (MMM' + delta), negative = 0"),
              "RISK_LEVEL": (rk, "level", "Project Bleaching Risk Level 0-6 (-1 no data)")}
    # SST anomaly (CRW and buoy-reanalysed) and gridded SST prediction from CRW
    cm = read_clim_month(lat, lon)
    clim_d = clim_daily(cm, [day])[0]
    layers["CLIM"] = (clim_d, "degC", "Daily SST climatology 1985-2012 (NOAA CRW monthly means, interpolated)")
    layers["SSTA"] = (sst_d - clim_d, "degC", "SST anomaly = CRW SST - daily climatology (NOAA definition)")
    layers["SSTA_ADJ"] = (sst_d + dsst[-1] - (clim_d + dmmm), "degC",
                          "Buoy-reanalysed SST anomaly = SST' - (climatology + Delta_MMM); = SSTA without buoys")
    CO_G = pd.read_csv(os.path.join(STATIC, "forecast_coefficients_daily.csv"))
    CO_G = CO_G[CO_G.region == FORECAST_GRID_REGION].sort_values("lead_day")
    if i >= 59 and len(CO_G) == 90:
        fc, fut = grid_forecast(sst[i - 59:i + 1], dates[i - 59:i + 1], cm, CO_G)
        for m, lab in [(1, "days 1-30"), (2, "days 31-60"), (3, "days 61-90")]:
            layers[f"SST_PRED_M{m}"] = (fc[m][0], "degC", f"Predicted mean SST {lab} after {day:%Y-%m-%d} "
                                        f"(CRW, regression report 9.3, coefficients '{FORECAST_GRID_REGION}'; test)")
            layers[f"SSTA_PRED_M{m}"] = (fc[m][1], "degC", f"Predicted mean SST anomaly {lab} (test)")
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    # stations
    ST = pd.read_csv(os.path.join(STATIC, "station_thresholds.csv"))
    BI = pd.read_csv(os.path.join(STATIC, "station_monthly_bias.csv"))
    CL = pd.read_csv(os.path.join(STATIC, "station_climatology_doy.csv"), index_col="doy")
    CO_ALL = pd.read_csv(os.path.join(STATIC, "forecast_coefficients_daily.csv"))
    rows, fc_rows, fc_json = [], [], []
    for r in ST.itertuples():
        bias = BI[BI.station == r.station].sort_values("month").bias_logger_minus_crw.values
        # nearest grid cell with SST data (moved up: the buoy correction of the cell is needed for the threshold)
        d2 = (LA - r.crw_lat) ** 2 + (LO - r.crw_lon) ** 2
        d2[np.all(np.isnan(win), axis=0) | np.isnan(mmm)] = np.inf
        iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
        if np.hypot(lat[iy] - r.crw_lat, (lon[ix] - r.crw_lon) * np.cos(np.radians(r.lat))) * 111.0 > 15:
            if verbose: print(f"  {r.station}: no SST cell within 15 km in this run (outside REGION?) - skipped")
            continue
        threshold_crw = r.mmm_ctms + float(dmmm[iy, ix]) + r.delta          # CRW scale (+ buoy MMM correction)
        threshold_logger = r.mmm_ctms + bias[int(r.mmm_month) - 1] + r.delta  # sensor scale (forecast)
        ts = sst[i0:i + 1, iy, ix]                          # CRW SST (forecast input)
        tsp = sstp[:, iy, ix]                               # SST' (buoy-corrected) for the current HSS
        h_st = hss30(tsp[-30:, None], np.array([threshold_crw]))[0]
        hsa_st = hsa30(tsp[-30:, None], np.array([threshold_crw]))[0]
        hsp_st = hotspot_proj30(tsp[-30:, None], np.array([threshold_crw]))[0]
        rows.append(dict(station=r.station, name_th=getattr(r, "name_th", "") if isinstance(getattr(r, "name_th", ""), str) else "",
                         lat=r.lat, lon=r.lon, date=f"{day:%Y-%m-%d}",
                         region=getattr(r, "region", ""),
                         sst=round(float(ts[-1]), 2) if not np.isnan(ts[-1]) else None,
                         sst_5d=round(float(np.nanmean(tsp[-5:])), 2), sst_buoy_adj=round(float(dsst[-1, iy, ix]), 3),
                         mmm_noaa=round(float(mmm[iy, ix]), 2), hotspot=round(float(hs[iy, ix]), 2),
                         dhw=round(float(dh[iy, ix]), 2), baa=int(b[iy, ix]), baa_name=BAA_NAMES[b[iy, ix]] if b[iy, ix] >= 0 else None,
                         mmm_station=r.mmm_ctms, delta=r.delta, threshold=round(threshold_crw, 3),
                         hss=None if np.isnan(h_st) else int(h_st),
                         hss_blocks=block_flags(tsp[-30:], threshold_crw),
                         hotspot_proj=None if np.isnan(hsp_st) else round(float(hsp_st), 2),
                         dhw_proj=None if np.isnan(hsa_st) else round(float(hsa_st), 2),
                         risk_level=None if np.isnan(h_st) else int(h_st),
                         risk_name=None if np.isnan(h_st) else RISK_NAMES[int(h_st)],
                         risk_name_th=None if np.isnan(h_st) else RISK_NAMES_TH[int(h_st)],
                         risk_color=None if np.isnan(h_st) else RISK_COLORS[int(h_st)]))
        CO = CO_ALL[CO_ALL.region == getattr(r, "region", "east")].sort_values("lead_day")
        if len(CO) != 90 or r.station not in CL.columns:     # no fitted equation for this region yet
            continue
        f = station_forecast(ts, CL[r.station].values, bias, dts, CO, threshold_logger, r.forecast_lower)
        if f is None:
            continue
        fr = dict(station=r.station, region=getattr(r, "region", ""), issue_date=f"{day:%Y-%m-%d}", A30=round(f["A30"], 3), A7=round(f["A7"], 3),
                  S60=round(f["S60"], 3), threshold_logger=round(threshold_logger, 3), criterion=round(threshold_logger - r.forecast_lower, 3))
        for m, lab in [(1, "1-30"), (2, "31-60"), (3, "61-90")]:
            fr[f"sst_d{lab}"] = round(f[f"sst_m{m}"], 2)
            fr[f"hss_d{lab}"] = f[f"hss_m{m}"]
            fr[f"risk_d{lab}"] = RISK_NAMES[f[f"hss_m{m}"]]
            fr[f"hss_nolower_d{lab}"] = f[f"hss0_m{m}"]
        fc_rows.append(fr)
        fc_json.append({**fr, "risk_color": {k: RISK_COLORS[fr[f"hss_d{k}"]] for k in ("1-30", "31-60", "61-90")},
                        "daily_dates": [d.strftime("%Y-%m-%d") for d in f["dates"]],
                        "daily_sst_forecast": np.round(f["path"], 2).tolist(),
                        "recent_dates": [d.strftime("%Y-%m-%d") for d in dts[-60:]],
                        "recent_sst_crw": [None if np.isnan(v) else round(float(v), 2) for v in ts[-60:]]})
    valid = ~(np.all(np.isnan(win), axis=0) | np.isnan(mmm))
    buoys = buoy_stations(dates, i0, i, lat, lon, sst, sstp, mmm, dmmm, bstat, valid, CL, BI, ST, CO_ALL)
    return dict(day=day, lat=lat, lon=lon, layers=layers, rows=rows, fc_rows=fc_rows, fc_json=fc_json, bstat=bstat,
                buoys=buoys)


def main(day=None):
    if DOWNLOAD:
        end = pd.Timestamp(day) if day else pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=1)
        os.makedirs(os.path.join(HERE, "input_crw"), exist_ok=True)
        files = download_crw(end, DAYS_NEEDED, os.path.join(HERE, "input_crw", "crw_sst_recent.nc"))
    else:
        files = CRW_FILES
    if not files:
        raise SystemExit("no CRW SST files: put ERDDAP files in input_crw/ or set DOWNLOAD = True")
    dates, lat, lon, sst, extra = read_crw(files)
    if day:
        day = pd.Timestamp(day)
    else:                                                  # latest day with at least 90% of the usual cells
        n = np.sum(~np.isnan(sst), axis=(1, 2))
        day = dates[np.where(n >= 0.9 * n.max())[0][-1]]
    i = dates.get_loc(day)
    if i < 29:
        raise SystemExit("need at least 30 days of SST up to " + str(day.date()))
    win = sst[max(0, i - 83):i + 1]
    print(f"{day:%Y-%m-%d}: grid {len(lat)} x {len(lon)}, valid SST days in last 84 = "
          f"{int(np.sum(~np.all(np.isnan(win), axis=(1, 2))))}")
    R = compute_day(dates, lat, lon, sst, extra, i)
    layers, rows, fc_rows, fc_json, bstat = R["layers"], R["rows"], R["fc_rows"], R["fc_json"], R["bstat"]
    b, rk, sst_d, dh, hs = (layers[k][0] for k in ("BAA", "RISK_LEVEL", "CRW_SST", "DHW", "HOTSPOT"))

    od = os.path.join(OUT, f"{day:%Y%m%d}")
    os.makedirs(od, exist_ok=True)
    tag = f"{day:%Y%m%d}"
    write_nc(os.path.join(od, f"grid_{tag}.nc"), day, lat, lon, layers)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    g = pd.DataFrame({"lat": LA.ravel(), "lon": LO.ravel(), **{k: v[0].ravel() for k, v in layers.items()}})
    g = g[g.MMM.notna() & g.CRW_SST.notna()].round(3)
    g.to_csv(os.path.join(od, f"grid_{tag}.csv"), index=False)
    if MAKE_PNG:
        pd_ = os.path.join(od, "png")
        os.makedirs(pd_, exist_ok=True)
        for k, arr in [("baa", b), ("risk", rk), ("sst", sst_d), ("dhw", dh), ("hotspot", hs)]:
            write_png(os.path.join(pd_, f"{k}_{tag}.png"), arr, k)
        json.dump({"south": float(lat[0] - 0.025), "north": float(lat[-1] + 0.025),
                   "west": float(lon[0] - 0.025), "east": float(lon[-1] + 0.025),
                   "leaflet_bounds": [[float(lat[0] - 0.025), float(lon[0] - 0.025)], [float(lat[-1] + 0.025), float(lon[-1] + 0.025)]]},
                  open(os.path.join(pd_, "bounds.json"), "w"), indent=1)

    sd = pd.DataFrame(rows)
    sd.to_csv(os.path.join(od, f"station_daily_{tag}.csv"), index=False, encoding="utf-8-sig")
    json.dump(clean(rows), open(os.path.join(od, f"station_daily_{tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.DataFrame(fc_rows).to_csv(os.path.join(od, f"station_forecast_{tag}.csv"), index=False)
    json.dump(clean(fc_json), open(os.path.join(od, f"station_forecast_{tag}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    if bstat:
        pd.DataFrame(bstat).to_csv(os.path.join(od, f"buoy_status_{tag}.csv"), index=False, encoding="utf-8-sig")
    if R["buoys"]:                                        # buoy stations: level 0-6 now + forecast, and SVG gauges
        pd.DataFrame(R["buoys"]).to_csv(os.path.join(od, f"buoy_stations_{tag}.csv"), index=False, encoding="utf-8-sig")
        json.dump(clean(R["buoys"]), open(os.path.join(od, f"buoy_stations_{tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        from gauge_svg import gauge_svg
        os.makedirs(os.path.join(od, "gauge"), exist_ok=True)
        for b in R["buoys"]:
            open(os.path.join(od, "gauge", f"{b['buoy_id']}.svg"), "w", encoding="utf-8").write(gauge_svg(clean(b)))
    legends(od)
    json.dump({"latest_date": f"{day:%Y-%m-%d}", "folder": tag,
               "files": sorted(os.path.relpath(p, OUT).replace("\\", "/") for p in glob.glob(os.path.join(od, "**", "*.*"), recursive=True))},
              open(os.path.join(OUT, "latest.json"), "w"), indent=1)
    print(sd[["station", "sst", "dhw", "baa", "hss"]].to_string(index=False))
    if fc_rows:
        print(pd.DataFrame(fc_rows)[["station", "hss_d1-30", "hss_d31-60", "hss_d61-90"]].to_string(index=False))
    print("wrote", od)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DAY)
