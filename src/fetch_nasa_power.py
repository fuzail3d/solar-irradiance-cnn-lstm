"""Download real hourly solar + weather data from NASA POWER (free, no API key).

Example:
    python -m src.fetch_nasa_power                         # NREL Golden, CO, 2023
    python -m src.fetch_nasa_power --lat 31.52 --lon 74.36 --name lahore --years 2022 2023

Output columns match the training pipeline: timestamp, GHI, temperature,
relative_humidity, wind_speed, plus clearsky_GHI. GHI is ALLSKY_SFC_SW_DWN: all-sky surface shortwave
downward irradiance, hourly mean in W/m². Data source: https://power.larc.nasa.gov
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://power.larc.nasa.gov/api/temporal/hourly/point"
PARAMS = {
    "ALLSKY_SFC_SW_DWN": "GHI",
    "T2M": "temperature",
    "RH2M": "relative_humidity",
    "WS2M": "wind_speed",
    "CLRSKY_SFC_SW_DWN": "clearsky_GHI",  # used by the fuzzy sky-condition system
}


def fetch_year(lat, lon, year):
    url = (f"{API}?parameters={','.join(PARAMS)}&community=RE&latitude={lat}&longitude={lon}"
           f"&start={year}0101&end={year}1231&format=JSON&time-standard=LST")
    with urllib.request.urlopen(url, timeout=120) as r:
        payload = json.load(r)
    if "properties" not in payload:
        raise RuntimeError(f"NASA POWER returned no data: {payload.get('messages') or payload}")
    series = payload["properties"]["parameter"]
    df = pd.DataFrame({PARAMS[k]: pd.Series(v) for k, v in series.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    return df


def main():
    p = argparse.ArgumentParser(description="Download hourly NASA POWER data for training.")
    p.add_argument("--lat", type=float, default=39.74)
    p.add_argument("--lon", type=float, default=-105.18)
    p.add_argument("--name", default="golden_co", help="Short site name used in the filename.")
    p.add_argument("--years", type=int, nargs="+", default=[2023])
    p.add_argument("--out-dir", default="data")
    a = p.parse_args()

    if not (-90 <= a.lat <= 90 and -180 <= a.lon <= 180):
        raise SystemExit("Latitude must be in [-90, 90] and longitude in [-180, 180].")

    frames = []
    for y in a.years:
        print(f"Downloading {y} for ({a.lat}, {a.lon}) ...")
        frames.append(fetch_year(a.lat, a.lon, y))
    df = pd.concat(frames).sort_index()

    # NASA marks missing values with -999; the training pipeline interpolates NaNs.
    df = df.replace(-999.0, np.nan)
    df[["GHI", "clearsky_GHI"]] = df[["GHI", "clearsky_GHI"]].clip(lower=0)
    df.index.name = "timestamp"

    out = Path(a.out_dir) / f"nasa_power_{a.name}_{min(a.years)}_{max(a.years)}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_csv(out, index=False)

    print(f"Saved {len(df):,} hourly rows to {out}")
    print(f"Missing values: {int(df.isna().sum().sum())} · GHI max {df['GHI'].max():.0f} W/m²")
    print(f"Train with:  python -m src.train --data {out.as_posix()}")


if __name__ == "__main__":
    main()
