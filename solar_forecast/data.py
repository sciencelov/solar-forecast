from pathlib import Path

import pandas as pd

from .config import ExperimentConfig


def load_opsd(config: ExperimentConfig) -> pd.DataFrame:
    df = pd.read_csv(
        config.opsd_file,
        usecols=[
            "utc_timestamp",
            "DE_solar_generation_actual",
            "DE_solar_capacity",
        ],
        index_col="utc_timestamp",
        parse_dates=True,
    )
    return df.resample("1h").mean()


def load_dwd(config: ExperimentConfig) -> pd.DataFrame:
    if not config.dwd_cache.exists():
        from wetterdienst.provider.dwd.observation import DwdObservationRequest

        request = DwdObservationRequest(
            parameters=[("hourly", "solar", "radiation_global")],
            start=config.start,
            end=config.end,
        ).filter_by_station_id(list(config.station_ids))

        request.values().all().df.to_pandas().to_csv(
            config.dwd_cache,
            index=False,
        )

    dwd = pd.read_csv(config.dwd_cache, dtype={"station_id": str})
    dwd["timestamp"] = pd.to_datetime(dwd["timestamp"], utc=True)
    return dwd


def build_dataset(
    config: ExperimentConfig,
    shift: int = -1,
) -> pd.DataFrame:
    opsd = load_opsd(config)
    dwd = load_dwd(config)

    radiation = dwd.pivot(
        index="timestamp",
        columns="station_id",
        values="value",
    )
    grid = pd.date_range(
        config.start,
        config.end + " 23:00",
        freq="1h",
        tz="UTC",
    )
    radiation = radiation.reindex(grid)
    radiation_mean = radiation.mean(axis=1).shift(shift).rename("rad_mean")

    data = opsd.join(radiation_mean, how="inner")
    data["cf"] = (
        data["DE_solar_generation_actual"]
        / data["DE_solar_capacity"]
    )
    return data.dropna(subset=["cf", "rad_mean"])
