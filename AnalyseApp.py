"""
Data acquisition and initial quality assessment
================================================

Purpose
-------
Prepare the datasets required for the German solar-generation analysis.

1. Open Power System Data (OPSD):
   Actual German solar electricity generation, installed capacity,
   and solar generation profile.

2. German Weather Service (DWD):
   Hourly global solar radiation measured at five selected stations.

The OPSD dataset is converted from 15-minute to hourly resolution.
DWD radiation observations are downloaded for the same observation period.

The script performs initial data-quality checks and saves both datasets
as CSV files for subsequent analysis.

Output
------
- opsd_hourly.csv
- dwd_radiation.csv

"""

import pandas as pd
from wetterdienst.provider.dwd.observation import DwdObservationRequest


# ============================================================
# 1. OPSD: Load and aggregate electricity-generation data
# ============================================================

# Load the relevant variables from the OPSD 15-minute dataset.
#
# utc_timestamp:
#     Observation timestamp in UTC.
#
# DE_solar_generation_actual:
#     Actual solar electricity generation in Germany.
#
# DE_solar_capacity:
#     Installed solar generation capacity.
#
# DE_solar_profile:
#     Solar generation profile supplied by OPSD.

opsd = pd.read_csv(
    "time_series_15min_singleindex.csv",
    usecols=[
        "utc_timestamp",
        "DE_solar_generation_actual",
        "DE_solar_capacity",
        "DE_solar_profile",
    ],
    index_col="utc_timestamp",
    parse_dates=True,
)

# Aggregate four quarter-hourly observations into hourly means.
# This gives OPSD the same temporal resolution as the DWD dataset.

opsd = opsd.resample("1h").mean()

# Inspect the temporal coverage of the resulting dataset.

print(opsd.index.min(), opsd.index.max())

# Calculate the proportion of missing values in each column.
# A value of 0.10 corresponds to 10% missing observations.

print(opsd.isna().mean())

# Identify hours for which installed solar capacity is unavailable.
#
# Capacity is required to calculate the capacity factor:
#
#     capacity factor = actual generation / installed capacity

gap = opsd[opsd["DE_solar_capacity"].isna()]

# Report the beginning, end, and duration of the missing-capacity period.

print(
    "Capacity missing from",
    gap.index.min(),
    "to",
    gap.index.max(),
    "-",
    len(gap),
    "hours",
)


# ============================================================
# 2. DWD: Retrieve global solar radiation observations
# ============================================================

# Five DWD weather stations are selected to obtain radiation
# measurements from different geographical regions of Germany.

ids = ["00183", "00662", "00853", "04928", "05404"]

# Define the DWD observation request.
#
# hourly:
#     Hourly temporal resolution.
#
# solar:
#     Solar observation category.
#
# radiation_global:
#     Global solar radiation.

req = DwdObservationRequest(
    parameters=[
        ("hourly", "solar", "radiation_global")
    ],
    start="2015-01-01",
    end="2019-12-29",
).filter_by_station_id(ids)

# Execute the request and retrieve all available observations.
#
# Convert the resulting Polars DataFrame into pandas so that
# both datasets can be processed using the same library.

dwd = req.values().all().df.to_pandas()

# Inspect the first observations to verify the structure
# of the retrieved dataset.

print(dwd.head())

# Calculate descriptive statistics for the radiation measurements.
#
# These include:
# - Number of observations
# - Mean and standard deviation
# - Minimum and maximum values
# - Distribution quartiles

print(dwd["value"].describe())

# Calculate the proportion of missing radiation observations
# separately for each weather station.

print(
    dwd.groupby("station_id")["value"].apply(
        lambda s: s.isna().mean()
    )
)


# ============================================================
# 3. Save the processed datasets
# ============================================================

# Save the hourly OPSD dataset.
# The timestamp index is retained in the CSV file.

opsd.to_csv("opsd_hourly.csv")

# Save the DWD observations without an additional DataFrame index.
# Station identifiers and timestamps remain ordinary columns.

dwd.to_csv("dwd_radiation.csv", index=False)


# ============================================================
# End of data acquisition
# ============================================================
