import pandas as pd
import polars as pl
from wetterdienst.provider.dwd.observation import DwdObservationRequest

# ---------- 1) OPSD: read once, convert to hourly ----------
opsd = pd.read_csv(
    "time_series_15min_singleindex.csv",
    usecols=["utc_timestamp", "DE_solar_generation_actual",
             "DE_solar_capacity", "DE_solar_profile"],
    index_col="utc_timestamp", parse_dates=True,
)
opsd = opsd.resample("1h").mean()          # 4 quarter-hours -> 1 hour
print(opsd.index.min(), opsd.index.max())
print(opsd.isna().mean())

gap = opsd[opsd["DE_solar_capacity"].isna()]
print("capacity missing from", gap.index.min(), "to", gap.index.max(), "-", len(gap), "hours")

# ---------- 2) DWD: fetch radiation for the five chosen stations ----------
ids = ["00183", "00662", "00853", "04928", "05404"]
req = DwdObservationRequest(
    parameters=[("hourly", "solar", "radiation_global")],
    start="2015-01-01",
    end="2019-12-29",
).filter_by_station_id(ids)
dwd = req.values().all().df.to_pandas()

print(dwd.head())
print(dwd["value"].describe())
print(dwd.groupby("station_id")["value"].apply(lambda s: s.isna().mean()))

# ---------- 3) save, so you don't have to download again ----------
opsd.to_csv("opsd_hourly.csv")
dwd.to_csv("dwd_radiation.csv", index=False)