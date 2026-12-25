# -*- coding: utf-8 -*-
"""
daily_archive.py  --  daily archive of coral bleaching layers for the DMCR website
(Cloud-Optimized GeoTIFF + PNG + JSON; methods = monthly report November 2569, bleaching/web_bleaching_daily.py)

Every run (GitHub Actions, 07:30 Bangkok):
  1. downloads the last DAYS_NEEDED days of NOAA CRW 5 km (CRW_SST, plus CRW_HOTSPOT / CRW_DHW for the
     last BACKFILL_DAYS days) for Thai waters from ERDDAP  (or reads local files with --files)
  2. reads QC'd daily buoy temperature (data/buoy/buoy_daily.csv or the URL in env BUOY_CSV_URL)
  3. for the newest day, and for any of the last BACKFILL_DAYS days missing from the archive, computes
     SST' (buoy-corrected), MMM', HotSpot, DHW, BAA, HSS 0-6 / risk level, station table and forecast
  4. writes them to ARCHIVE (default site/archive, the gh-pages branch) and updates the index files.
     Days already in the archive are not recomputed (use --force).

Archive layout (one URL per file; the web site reads them directly, GeoServer can mosaic cog/<layer>/):
  archive/latest.json                         newest date + URLs of all its files
  archive/index.json                          all dates, layers, units, legends, grid
  archive/cog/<layer>/<layer>_YYYYMMDD.tif    COG, EPSG:4326, 0.05 deg, north-up
  archive/png/<layer>/<layer>_YYYYMMDD.png    coloured transparent overlay (bounds in index.json)
  archive/stations/daily/station_daily_YYYYMMDD.json
  archive/stations/forecast/station_forecast_YYYYMMDD.json
  archive/stations/station_timeseries.csv     one row per station and day (all days)
  archive/stations/stations.geojson, archive/legends/*.json

Usage:
  python daily_archive.py                         download from ERDDAP, archive the newest day (+ gaps)
  python daily_archive.py --files "data/crw/*.nc" use local ERDDAP files instead of downloading
  python daily_archive.py --day 2026-10-26 --force
"""
import os
import sys
import glob
import json
import shutil
import argparse
import time
import urllib.request
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "bleaching"))
import web_bleaching_daily as W                     # all equations live there (one source of truth)
from gauge_svg import gauge_svg

# ERDDAP servers with the same NOAA CRW 5 km daily product (same variable names); tried in this order
ERDDAPS = [s for s in os.environ.get("ERDDAP", "").split(",") if s] or [
    "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km",     # PacIOOS (Hawaii)
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW",       # NOAA CoastWatch West Coast
    "https://upwell.pfeg.noaa.gov/erddap/griddap/dhw_5km"]            # NOAA UAF
DAYS_NEEDED = 150            # 84 DHW (taken from NOAA), 60 forecast predictors, 30+30 buoy bias
BACKFILL_DAYS = 14           # recompute days missing from the archive within the last 14 days
ARCHIVE = os.environ.get("ARCHIVE_DIR", os.path.join(HERE, "site", "archive"))
BUOY_LOCAL = os.path.join(HERE, "data", "buoy", "buoy_daily.csv")
BUOY_SITES_LOCAL = os.path.join(HERE, "data", "buoy", "buoy_sites.csv")   # overrides bleaching/static/
BASE_URL = os.environ.get("ARCHIVE_BASE_URL", "")  # e.g. https://plernida.github.io/dhw-monitor/archive

# layer: (key in compute_day layers, dtype, nodata, png kind or None)
LAYERS = {
    "risk":      ("RISK_LEVEL", "uint8", 255, "risk"),
    "hss":       ("HSS", "uint8", 255, None),
    "baa":       ("BAA", "uint8", 255, "baa"),
    "dhw":       ("DHW", "float32", -999.0, "dhw"),          # NOAA CRW (original definition, 12 weeks)
    "hotspot":   ("HOTSPOT", "float32", -999.0, "hotspot"),  # NOAA CRW (daily SST - MMM)
    "sst":       ("CRW_SST", "float32", -999.0, "sst"),
    "sst_adj":   ("SST_BUOY", "float32", -999.0, "sst"),   # SST' = CRW + Delta on this day
    "sst5d_adj": ("SST_5D", "float32", -999.0, None),
    "sst_delta": ("SST_ADJ", "float32", -999.0, None),
    "mmm_adj":   ("MMM_ADJ", "float32", -999.0, None),
    "threshold": ("THRESHOLD", "float32", -999.0, None),
    "dhw_proj":  ("DHW_PROJ", "float32", -999.0, "hsa"),     # project DHW: six 5-day blocks over threshold x 5/7 (degC-weeks)
    "hotspot_proj": ("HOTSPOT_PROJ", "float32", -999.0, "hotspot"),  # project HotSpot: latest 5-day mean - threshold
    "ssta":      ("SSTA", "float32", -999.0, "ssta"),        # CRW SST anomaly (vs NOAA daily climatology 1985-2012)
    "ssta_adj":  ("SSTA_ADJ", "float32", -999.0, "ssta"),    # buoy-reanalysed SST anomaly (= ssta without buoys)
    "sst_pred_m1": ("SST_PRED_M1", "float32", -999.0, "sst"),    # predicted mean SST, days 1-30 (CRW, test)
    "sst_pred_m2": ("SST_PRED_M2", "float32", -999.0, "sst"),    # days 31-60
    "sst_pred_m3": ("SST_PRED_M3", "float32", -999.0, "sst"),    # days 61-90
    "ssta_pred_m1": ("SSTA_PRED_M1", "float32", -999.0, "ssta"),
    "ssta_pred_m2": ("SSTA_PRED_M2", "float32", -999.0, "ssta"),
    "ssta_pred_m3": ("SSTA_PRED_M3", "float32", -999.0, "ssta"),
}


# ----------------------------------------------------------------------
def erddap_get(var_list, n_days, path):
    """ERDDAP griddap subset for W.REGION, the last n_days time steps (index syntax 'last').
    Tries every server in ERDDAPS (both latitude orders), twice each."""
    r = W.REGION
    errors = []
    for attempt in range(2):
        for server in ERDDAPS:
            for la in [(r["lat_max"], r["lat_min"]), (r["lat_min"], r["lat_max"])]:
                sub = f"[last-{n_days - 1}:1:last][({la[0]}):1:({la[1]})][({r['lon_min']}):1:({r['lon_max']})]"
                url = f"{server}.nc?" + ",".join(v + sub for v in var_list)
                print("download", url, flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "dhw-monitor (DMCR coral bleaching archive)"})
                try:
                    with urllib.request.urlopen(req, timeout=300) as f:
                        data = f.read()
                    if data[:3] != b"CDF":
                        raise IOError("not a netCDF3 file: " + data[:200].decode("latin1"))
                    open(path, "wb").write(data)
                    print("   ok:", server, f"{len(data) / 1e6:.1f} MB", flush=True)
                    return path
                except Exception as e:
                    msg = str(e)
                    print("   failed:", msg[:200], flush=True)
                    errors.append(msg)
                    if "timed out" in msg or "Connection" in msg or "Name or service" in msg:
                        break                       # server unreachable: skip the other latitude order
        time.sleep(60)
    raise SystemExit("ERDDAP download failed on all servers")


def download(workdir):
    os.makedirs(workdir, exist_ok=True)
    return [erddap_get(["CRW_SST"], DAYS_NEEDED, os.path.join(workdir, "crw_sst.nc")),
            erddap_get(["CRW_SST", "CRW_HOTSPOT", "CRW_DHW"], BACKFILL_DAYS, os.path.join(workdir, "crw_noaa.nc"))]


def buoy_input(workdir):
    """Daily buoy file: env BUOY_CSV_URL (downloaded) > data/buoy/buoy_daily.csv > none."""
    url = os.environ.get("BUOY_CSV_URL", "").strip()
    if url:
        p = os.path.join(workdir, "buoy_daily.csv")
        try:
            urllib.request.urlretrieve(url, p)
            print("buoy data:", url)
            return p
        except Exception as e:
            print("buoy download failed (continuing with CRW only):", e)
    if os.path.exists(BUOY_LOCAL):
        print("buoy data:", BUOY_LOCAL)
        return BUOY_LOCAL
    print("buoy data: none (SST' = CRW)")
    return None


# ----------------------------------------------------------------------
def write_cog(path, arr, lat, lon, dtype, nodata, desc, units):
    import rasterio
    from rasterio.transform import from_origin
    a = np.asarray(arr[::-1], dtype="float64")        # north-up
    a = np.where(np.isnan(a) | (a < 0) if dtype == "uint8" else np.isnan(a), nodata, a).astype(dtype)
    tr = from_origin(float(lon[0]) - 0.025, float(lat[-1]) + 0.025, 0.05, 0.05)
    tmp = path + ".tmp.tif"
    opts = dict(driver="COG", compress="DEFLATE", predictor=2 if dtype == "uint8" else 3,
                overview_resampling="nearest", blocksize=256)
    with rasterio.open(tmp, "w", height=a.shape[0], width=a.shape[1], count=1, dtype=dtype, crs="EPSG:4326",
                       transform=tr, nodata=nodata, **opts) as d:
        d.write(a, 1)
        d.set_band_description(1, desc)
        d.update_tags(1, units=units)
    os.replace(tmp, path)


def rows_to_csv(rows, path):
    """Station / buoy rows -> CSV (UTF-8 with BOM so Excel shows Thai); list-valued fields are left out."""
    df = pd.DataFrame(W.clean(rows))
    if not df.empty:
        df = df[[k for k in df.columns if not df[k].map(lambda v: isinstance(v, (list, dict))).any()]]
    df.to_csv(path, index=False, encoding="utf-8-sig")


def url(rel):
    return (BASE_URL.rstrip("/") + "/" + rel) if BASE_URL else rel


def archive_day(R, force=False):
    day = R["day"]; tag = f"{day:%Y%m%d}"; lat, lon = R["lat"], R["lon"]
    files = {}
    s, du = R["layers"]["CRW_SST"][0], R["layers"]["SST_ADJ"][0]
    R["layers"]["SST_BUOY"] = (s + du, "degC", "SST' = CRW SST + buoy correction Delta (report 9.3)")
    for name, (key, dtype, nodata, png) in LAYERS.items():
        if key not in R["layers"]:                  # e.g. prediction needs 60 days of CRW
            continue
        arr, units, desc = R["layers"][key]
        rel = f"cog/{name}/{name}_{tag}.tif"
        os.makedirs(os.path.dirname(os.path.join(ARCHIVE, rel)), exist_ok=True)
        write_cog(os.path.join(ARCHIVE, rel), arr, lat, lon, dtype, nodata, desc, units)
        files[f"cog_{name}"] = rel
        if png:
            relp = f"png/{name}/{name}_{tag}.png"
            os.makedirs(os.path.dirname(os.path.join(ARCHIVE, relp)), exist_ok=True)
            W.write_png(os.path.join(ARCHIVE, relp), arr, png)
            files[f"png_{name}"] = relp
    for sub, data in (("daily", R["rows"]), ("forecast", R["fc_json"])):
        rel = f"stations/{sub}/station_{sub}_{tag}.json"
        os.makedirs(os.path.dirname(os.path.join(ARCHIVE, rel)), exist_ok=True)
        json.dump(W.clean(data), open(os.path.join(ARCHIVE, rel), "w", encoding="utf-8"), ensure_ascii=False)
        files[f"stations_{sub}"] = rel
        rows_to_csv(data, os.path.join(ARCHIVE, rel[:-5] + ".csv"))
        files[f"stations_{sub}_csv"] = rel[:-5] + ".csv"
    # buoy stations (project level 0-6 now + forecast) and gauges of buoys and Data Logger stations
    rel = f"stations/buoy/buoy_stations_{tag}.json"
    os.makedirs(os.path.join(ARCHIVE, "stations", "buoy"), exist_ok=True)
    json.dump(W.clean(R["buoys"]), open(os.path.join(ARCHIVE, rel), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    files["stations_buoy"] = rel
    rows_to_csv(R["buoys"], os.path.join(ARCHIVE, rel[:-5] + ".csv"))
    files["stations_buoy_csv"] = rel[:-5] + ".csv"
    fc = {f["station"]: f for f in R["fc_rows"]}
    gauges = [(b["buoy_id"], b) for b in R["buoys"]]
    for r in R["rows"]:
        g = dict(r, source="logger", temp_5d=r.get("sst_5d"), site_name=r.get("name_th", ""), area="")
        g.update({k: v for k, v in fc.get(r["station"], {}).items() if k.startswith("hss_d")})
        gauges.append((r["station"], g))
    gdir = os.path.join(ARCHIVE, "gauge", tag)
    os.makedirs(gdir, exist_ok=True)
    for sid, g in gauges:
        open(os.path.join(gdir, f"{sid}.svg"), "w", encoding="utf-8").write(gauge_svg(W.clean(g)))
    files["gauges"] = f"gauge/{tag}/{{ID}}.svg"
    json.dump({"date": f"{day:%Y-%m-%d}", "files": files, "buoys": W.clean(R["bstat"])},
              open(os.path.join(ARCHIVE, "days", f"{tag}.json"), "w"), indent=1)
    return files


def update_timeseries(rows_by_day, name="station_timeseries.csv", key="station", cols=None):
    p = os.path.join(ARCHIVE, "stations", name)
    new = pd.DataFrame([r for rows in rows_by_day for r in rows])
    if new.empty:
        return
    cols = cols or ["date", "station", "region", "lat", "lon", "sst", "sst_5d", "sst_buoy_adj", "hotspot", "dhw", "baa",
                    "threshold", "hss", "hss_blocks", "hotspot_proj", "dhw_proj", "risk_level"]
    new = new[[c for c in cols if c in new.columns]]
    if os.path.exists(p):
        old = pd.read_csv(p, encoding="utf-8-sig")
        new = pd.concat([old[~old.set_index(["date", key]).index.isin(new.set_index(["date", key]).index)], new])
    new.sort_values(["date", key]).to_csv(p, index=False, encoding="utf-8-sig")


def update_index(lat, lon):
    days = sorted(f[:-5] for f in os.listdir(os.path.join(ARCHIVE, "days")) if f.endswith(".json"))
    dates = [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days]
    bounds = {"south": round(float(lat[0]) - 0.025, 4), "north": round(float(lat[-1]) + 0.025, 4),
              "west": round(float(lon[0]) - 0.025, 4), "east": round(float(lon[-1]) + 0.025, 4)}
    layers = {}
    for name, (key, dtype, nodata, png) in LAYERS.items():
        layers[name] = {"variable": key, "dtype": dtype, "nodata": nodata,
                        "cog": url(f"cog/{name}/{name}_{{YYYYMMDD}}.tif"),
                        "png": url(f"png/{name}/{name}_{{YYYYMMDD}}.png") if png else None}
    idx = {"title": "Coral bleaching heat stress, Thai waters (DMCR) - daily archive",
           "method": "Monthly report November 2569: NOAA CRW 5 km + buoy reanalysis (L = 10 km); HSS 0-6",
           "crs": "EPSG:4326", "resolution_deg": 0.05, "shape": [int(len(lat)), int(len(lon))], "bounds": bounds,
           "leaflet_bounds": [[bounds["south"], bounds["west"]], [bounds["north"], bounds["east"]]],
           "dates": dates, "first_date": dates[0], "latest_date": dates[-1], "layers": layers,
           "stations": {"daily": url("stations/daily/station_daily_{YYYYMMDD}.json"),
                        "forecast": url("stations/forecast/station_forecast_{YYYYMMDD}.json"),
                        "timeseries": url("stations/station_timeseries.csv"),
                        "buoy": url("stations/buoy/buoy_stations_{YYYYMMDD}.json"),
                        "buoy_csv": url("stations/buoy/buoy_stations_{YYYYMMDD}.csv"),
                        "daily_csv": url("stations/daily/station_daily_{YYYYMMDD}.csv"),
                        "forecast_csv": url("stations/forecast/station_forecast_{YYYYMMDD}.csv"),
                        "buoy_timeseries": url("stations/buoy_timeseries.csv"),
                        "gauge": url("gauge/{YYYYMMDD}/{ID}.svg"),
                        "geojson": url("stations/stations.geojson")},
           "legends": {"risk": url("legends/legend_project_risk.json"), "baa": url("legends/legend_noaa_baa.json")},
           "updated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    json.dump(idx, open(os.path.join(ARCHIVE, "index.json"), "w"), indent=1)
    last = json.load(open(os.path.join(ARCHIVE, "days", days[-1] + ".json")))
    json.dump({"latest_date": dates[-1], "bounds": bounds, "leaflet_bounds": idx["leaflet_bounds"],
               "files": {k: url(v) for k, v in last["files"].items()}, "buoys": last["buoys"],
               "gauge_latest": url("gauge/latest/{ID}.svg")},
              open(os.path.join(ARCHIVE, "latest.json"), "w"), indent=1)
    lg = os.path.join(ARCHIVE, "gauge", "latest")                 # stable URLs: gauge/latest/<ID>.svg
    for ext in ("json", "csv"):                                  # stable URL: newest buoy table
        src = os.path.join(ARCHIVE, "stations", "buoy", f"buoy_stations_{days[-1]}.{ext}")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(ARCHIVE, "stations", "buoy", f"buoy_latest.{ext}"))
    if os.path.isdir(os.path.join(ARCHIVE, "gauge", days[-1])):
        shutil.rmtree(lg, ignore_errors=True)
        shutil.copytree(os.path.join(ARCHIVE, "gauge", days[-1]), lg)
    return dates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", help="glob of local ERDDAP CRW .nc files (no download)")
    ap.add_argument("--day", help="archive this day only (YYYY-MM-DD)")
    ap.add_argument("--force", action="store_true", help="recompute days already in the archive")
    ap.add_argument("--work", default=os.path.join(HERE, "work"))
    a = ap.parse_args()

    files = sorted(glob.glob(a.files)) if a.files else download(a.work)
    b = buoy_input(a.work)
    W.BUOY_DAILY = b or os.path.join(a.work, "no_buoy_file.csv")
    if os.path.exists(BUOY_SITES_LOCAL):
        W.BUOY_SITES = BUOY_SITES_LOCAL
    dates, lat, lon, sst, extra = W.read_crw(files)
    n = np.sum(~np.isnan(sst), axis=(1, 2))
    good = np.where(n >= 0.9 * n.max())[0]
    good = good[good >= 29]                                     # HSS needs 30 days
    if a.day:
        todo = [dates.get_loc(pd.Timestamp(a.day))]
    else:
        todo = [i for i in good if dates[i] >= dates[good[-1]] - pd.Timedelta(days=BACKFILL_DAYS - 1)]
    os.makedirs(os.path.join(ARCHIVE, "days"), exist_ok=True)
    mmm = W.read_mmm(lat, lon)
    done, done_b = [], []
    for i in todo:
        tag = f"{dates[i]:%Y%m%d}"
        if not a.force and os.path.exists(os.path.join(ARCHIVE, "days", tag + ".json")):
            continue
        R = W.compute_day(dates, lat, lon, sst, extra, i, mmm=mmm, verbose=(i == todo[-1]))
        archive_day(R)
        done.append(R["rows"]); done_b.append(R["buoys"])
        hss = R["layers"]["HSS"][0]
        print(f"archived {dates[i]:%Y-%m-%d}: cells with HSS>=1 = {int(np.nansum(hss >= 1))}, "
              f"stations = {len(R['rows'])}, forecasts = {len(R['fc_rows'])}", flush=True)
    update_timeseries(done)
    update_timeseries(done_b, "buoy_timeseries.csv", "buoy_id",
                      ["date", "buoy_id", "site_name", "area", "province", "source", "buoy_days_30", "temp_today", "temp_5d",
                       "threshold", "hss", "hss_blocks", "hotspot_proj", "dhw_proj", "latest_date", "latest_hss",
                       "latest_hotspot_proj", "latest_dhw_proj",
                       "hss_d1-30", "hss_d31-60", "hss_d61-90"])
    for f in ("legend_project_risk.json", "legend_noaa_baa.json"):
        os.makedirs(os.path.join(ARCHIVE, "legends"), exist_ok=True)
        shutil.copy(os.path.join(W.STATIC, f), os.path.join(ARCHIVE, "legends", f))
    os.makedirs(os.path.join(ARCHIVE, "stations"), exist_ok=True)
    shutil.copy(os.path.join(W.STATIC, "stations.geojson"), os.path.join(ARCHIVE, "stations", "stations.geojson"))
    ds = update_index(lat, lon)
    print(f"archive: {len(ds)} days ({ds[0]} .. {ds[-1]}), {len(done)} new/updated -> {ARCHIVE}")


if __name__ == "__main__":
    main()
