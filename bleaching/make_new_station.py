# -*- coding: utf-8 -*-
"""
make_new_station.py  --  add (or update) a station / buoy site in static/ so that web_bleaching_daily.py
shows it in station_daily (any region) and, when its region has forecast coefficients, in station_forecast.

What it writes (one row / column per station, existing rows of the same id are replaced):
  static/station_thresholds.csv     station, region, lat, lon, crw_lat, crw_lon, mmm_ctms, mmm_month, delta, forecast_lower, name_th
  static/station_climatology_doy.csv  CRW daily climatology 1991-2020 (31-day smoothed) at the station cell, doy 1-365
  static/station_monthly_bias.csv   sensor - CRW mean difference per month (0 until sensor data are given)
  static/stations.geojson

MMM of a new station = NOAA MMM 1985-2012 of its CRW cell (static/crw_mmm_sst_thailand_1985-2012.nc).
(The 15 east-coast stations keep the ctms values of the November report.)

Usage (command line or set ARGS below for Spyder):
  python make_new_station.py ANDL1 9.4211 97.8702 andaman 1.0 --crw input_crw_history/andl1.nc
  python make_new_station.py ANDL1 9.4211 97.8702 andaman 1.0 --download            (ERDDAP point series 1985-today)
  python make_new_station.py ANDL1 9.4211 97.8702 andaman 1.0 --crw ... --sensor andl1_daily.csv
        sensor csv: date, temp (daily mean, QC done) -> monthly bias (months with >= 20 days; other months = all-month mean)
Requires: numpy, pandas, scipy
"""
import os
import sys
import json
import argparse
import urllib.request
import numpy as np
import pandas as pd
from scipy.io import netcdf_file

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
ERDDAP = "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km"
ARGS = None   # e.g. "ANDL1 9.4211 97.8702 andaman 1.0 --download" when running in Spyder


def crw_series(files, lat, lon):
    """Daily CRW_SST at the nearest cell with data, from one or more ERDDAP files (time x latitude x longitude)."""
    best = None
    for f in files:
        d = netcdf_file(f, "r", mmap=False, maskandscale=True)
        la = d.variables["latitude"][:].astype(float)
        lo = d.variables["longitude"][:].astype(float)
        t = pd.to_datetime(d.variables["time"][:].astype("int64"), unit="s").normalize()
        v = np.ma.filled(d.variables["CRW_SST"][:].astype("float32"), np.nan)
        d.close()
        v[(v < -5) | (v > 45)] = np.nan
        ok = np.isfinite(v).sum(0) > 0.5 * len(t)
        dist = (la[:, None] - lat) ** 2 + ((lo[None, :] - lon) * np.cos(np.radians(lat))) ** 2
        dist[~ok] = np.inf
        iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
        if best is None or dist[iy, ix] < best[0]:
            best = (dist[iy, ix], la[iy], lo[ix], pd.Series(v[:, iy, ix], index=t))
    if best is None or not np.isfinite(best[0]):
        raise SystemExit("no CRW data near the station")
    _, clat, clon, s = best
    km = np.hypot(clat - lat, (clon - lon) * np.cos(np.radians(lat))) * 111.0
    if km > 15:
        raise SystemExit(f"nearest CRW cell with data is {km:.0f} km away: the CRW file does not cover this station")
    s = s[~s.index.duplicated()].asfreq("D").interpolate(limit=5)
    return float(clat), float(clon), s


def download_point(lat, lon, path):
    t1 = (pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=2)).strftime("%Y-%m-%dT12:00:00Z")
    url = f"{ERDDAP}.nc?CRW_SST[(1985-04-01T12:00:00Z):1:({t1})][({lat})][({lon})]"
    print("download", url)
    with urllib.request.urlopen(url, timeout=1800) as f:
        open(path, "wb").write(f.read())
    return [path]


def climatology(s):
    base = s["1991":"2020"]
    cc = base.groupby(np.minimum(base.index.dayofyear, 365)).mean()
    cc = pd.concat([cc.iloc[-15:], cc, cc.iloc[:15]]).rolling(31, center=True).mean().iloc[15:-15]
    return cc.round(3).values


def noaa_mmm(lat, lon):
    d = netcdf_file(os.path.join(STATIC, "crw_mmm_sst_thailand_1985-2012.nc"), "r", mmap=False)
    la = d.variables["lat"][:].astype(float)
    lo = d.variables["lon"][:].astype(float)
    m = d.variables["sst"][:].astype(float)
    cm = d.variables["clim_month"][:].astype(float)
    d.close()
    dist = (la[:, None] - lat) ** 2 + (lo[None, :] - lon) ** 2
    dist[~((m > 0) & (m < 50))] = np.inf
    iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
    return round(float(m[iy, ix]), 3), int(np.nanargmax(np.where(cm[:, iy, ix] > 0, cm[:, iy, ix], np.nan)) + 1)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("station"); ap.add_argument("lat", type=float); ap.add_argument("lon", type=float)
    ap.add_argument("region"); ap.add_argument("delta", type=float)
    ap.add_argument("--crw", nargs="*", default=[]); ap.add_argument("--download", action="store_true")
    ap.add_argument("--sensor", default=None); ap.add_argument("--forecast_lower", type=float, default=0.5)
    ap.add_argument("--name", default="", help="Thai station name shown on the website gauges")
    a = ap.parse_args(argv)
    files = a.crw
    if a.download:
        os.makedirs(os.path.join(HERE, "input_crw_history"), exist_ok=True)
        files = download_point(a.lat, a.lon, os.path.join(HERE, "input_crw_history", f"{a.station}_crw_sst.nc"))
    if not files:
        raise SystemExit("give --crw files (CRW SST 1991-2020 or longer) or --download")
    clat, clon, s = crw_series(files, a.lat, a.lon)
    if s["1991":"2020"].notna().sum() < 3000:
        raise SystemExit("the CRW series must cover 1991-2020 for the climatology")
    mmm, mon = noaa_mmm(clat, clon)

    bias = pd.Series(0.0, index=range(1, 13)); n = pd.Series(0, index=range(1, 13))
    if a.sensor:
        x = pd.read_csv(a.sensor, parse_dates=["date"]).set_index("date")["temp"]
        dd = (x - s.reindex(x.index)).dropna()
        g = dd.groupby(dd.index.month).agg(["mean", "count"])
        for m_ in range(1, 13):
            n[m_] = int(g.loc[m_, "count"]) if m_ in g.index else 0
            bias[m_] = g.loc[m_, "mean"] if n[m_] >= 20 else dd.mean()

    p = os.path.join(STATIC, "station_thresholds.csv")
    ST = pd.read_csv(p)
    ST = ST[ST.station != a.station]
    row = dict(station=a.station, region=a.region, lat=a.lat, lon=a.lon, crw_lat=round(clat, 3), crw_lon=round(clon, 3),
               mmm_ctms=mmm, mmm_month=mon, delta=a.delta, forecast_lower=a.forecast_lower, name_th=a.name)
    ST = pd.concat([ST, pd.DataFrame([row])], ignore_index=True)[list(row)]
    ST.to_csv(p, index=False)
    p = os.path.join(STATIC, "station_climatology_doy.csv")
    CL = pd.read_csv(p, index_col="doy"); CL[a.station] = climatology(s); CL.to_csv(p)
    p = os.path.join(STATIC, "station_monthly_bias.csv")
    BI = pd.read_csv(p); BI = BI[BI.station != a.station]
    BI = pd.concat([BI, pd.DataFrame({"station": a.station, "month": range(1, 13), "bias_logger_minus_crw": bias.round(3).values,
                                      "n_days": n.values})], ignore_index=True)
    BI.to_csv(p, index=False)
    gj = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
          "properties": {"station": r.station, "region": r.region, "delta": r.delta}} for r in ST.itertuples()]}
    json.dump(gj, open(os.path.join(STATIC, "stations.geojson"), "w"), indent=1)
    print(row)
    print("bias (sensor - CRW) by month:", bias.round(2).tolist(), "(0 = no sensor data yet)")


if __name__ == "__main__":
    main(ARGS.split() if ARGS else sys.argv[1:])
