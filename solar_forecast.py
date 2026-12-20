"""
Solar output in Germany from DWD radiation, with prediction intervals.

Purpose
-------
This script studies how well measured global solar radiation can explain and
estimate Germany's actual solar electricity generation. It compares three
regression models, estimates conditional prediction intervals, and investigates
seasonality, temporal drift, and the alignment of the two source datasets.

Important scope limitation
--------------------------
The radiation measurements and solar generation refer to the same hours. The
models therefore estimate generation from contemporaneous radiation; they are
not day-ahead or multi-hour-ahead forecasts based on weather forecasts.

Data sources
------------
- Open Power System Data (OPSD): hourly German solar generation and installed
  solar capacity.
- German Weather Service (DWD): hourly global radiation at five stations,
  retrieved with the ``wetterdienst`` package.

Run
---
    python3 solar_forecast.py

Outputs
-------
The script writes CSV tables, PNG figures, and a Markdown summary to
``results/``.

On the first run, DWD observations are downloaded and cached in
``dwd_radiation.csv``. Delete that cache file to download the observations
again. The OPSD input file is expected to be present beside this script.
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend: figures are written to files, not displayed
# in a desktop window. This also allows the script to run on headless systems.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------------------
# Configuration and file locations
# ---------------------------------------------------------------------------

# Resolve paths relative to this script, rather than to the directory from
# which the user happens to launch Python.
HERE = Path(__file__).parent
OPSD_FILE = HERE / "time_series_15min_singleindex.csv"
DWD_CACHE = HERE / "dwd_radiation.csv"
OUT = HERE / "results"

# DWD station identifiers. The five stations provide a broad geographic sample
# across Germany (north, central, east, southwest, and southeast).
STATION_IDS = ["00183", "00662", "00853", "04928", "05404"]

# Restrict both datasets to a period for which the required OPSD capacity data
# are available. The final date is inclusive when the hourly grid is built.
START, END = "2015-01-01", "2019-12-29"

# Chronological holdout split: observations before this timestamp are used for
# fitting; observations on or after it are reserved for evaluation.
TRAIN_END = "2018-01-01"

# Hours with mean radiation above this threshold are classified as daytime.
# Radiation is measured in MJ/m² per hour.
DAY_MIN_RAD = 0.05

# Shared hyperparameters for the histogram gradient-boosting models.
GBM_PARAMS = dict(max_iter=300, learning_rate=0.05, random_state=0)


# ---------------------------------------------------------------------------
# Data loading and dataset construction
# ---------------------------------------------------------------------------

def load_opsd() -> pd.DataFrame:
    """Load OPSD generation and capacity data and aggregate to hourly means.

    The source file contains 15-minute observations. Resampling with ``mean``
    combines the four quarter-hourly values in each hour into one hourly value.
    """
    df = pd.read_csv(
        OPSD_FILE,
        usecols=[
            "utc_timestamp",
            "DE_solar_generation_actual",
            "DE_solar_capacity",
        ],
        index_col="utc_timestamp",
        parse_dates=True,
    )
    return df.resample("1h").mean()


def load_dwd() -> pd.DataFrame:
    """Load cached DWD radiation observations, downloading them if necessary.

    The first call retrieves hourly global-radiation observations for the
    configured stations and date range. The resulting raw table is cached as
    CSV so later runs do not need to repeat the download.
    """
    if not DWD_CACHE.exists():
        from wetterdienst.provider.dwd.observation import DwdObservationRequest

        req = DwdObservationRequest(
            parameters=[("hourly", "solar", "radiation_global")],
            start=START,
            end=END,
        ).filter_by_station_id(STATION_IDS)

        # Store the raw observations, including station IDs, so the cache can
        # be reprocessed without contacting the DWD service again.
        req.values().all().df.to_pandas().to_csv(DWD_CACHE, index=False)

    dwd = pd.read_csv(DWD_CACHE, dtype={"station_id": str})
    dwd["timestamp"] = pd.to_datetime(dwd["timestamp"], utc=True)
    return dwd


def build_dataset(shift: int = -1) -> pd.DataFrame:
    """Combine OPSD generation/capacity with the mean radiation of five stations.

    Parameters
    ----------
    shift:
        Number of hourly positions by which the radiation series is shifted.
        The default ``-1`` aligns DWD's end-of-hour timestamps with OPSD's
        start-of-period timestamps. Use ``0`` to evaluate the effect of making
        no shift.

    Returns
    -------
    pandas.DataFrame
        Hourly observations containing the source variables, mean radiation,
        and the solar capacity factor.
    """
    opsd = load_opsd()
    dwd = load_dwd()

    # Convert the station-based table (one row per station and timestamp) into
    # a time series with one radiation column per station.
    rad = dwd.pivot(index="timestamp", columns="station_id", values="value")

    # Create a complete hourly UTC index. Reindexing makes missing station-hour
    # combinations explicit as NaN rather than silently changing the timeline.
    grid = pd.date_range(START, END + " 23:00", freq="1h", tz="UTC")
    rad = rad.reindex(grid)

    # DWD labels hourly radiation sums at the END of the hour
    # (timestamp_position="end" in the wetterdienst metadata), whereas OPSD
    # labels its values at the START of the period. Shifting by -1 hour makes
    # the two timestamps refer to the same physical hour. Passing shift=0
    # disables this correction for the alignment experiment below.
    rad_mean = rad.mean(axis=1).shift(shift).rename("rad_mean")

    # Keep timestamps present in both datasets. The capacity factor is the
    # fraction of installed capacity represented by actual generation:
    #
    #     capacity factor = actual generation / installed capacity
    #
    # It is dimensionless (typically between 0 and 1, though data artefacts
    # can occasionally produce values outside that range).
    df = opsd.join(rad_mean, how="inner")
    df["cf"] = (
        df["DE_solar_generation_actual"] / df["DE_solar_capacity"]
    )

    # A model cannot use an observation if either its target or radiation
    # predictor is missing.
    return df.dropna(subset=["cf", "rad_mean"])


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Build the feature matrix used by the nonlinear model.

    Radiation is the physical predictor. Hour of day and day of year are
    included so the model can learn systematic daily and seasonal patterns.
    """
    return pd.DataFrame(
        {
            "rad": d["rad_mean"],
            "hour": d.index.hour,
            "doy": d.index.day_of_year,
        },
        index=d.index,
    )


def lin_features(X: pd.DataFrame) -> pd.DataFrame:
    """Create radiation-by-season features for the linear regression baseline.

    A plain linear model cannot represent a changing radiation-to-output
    relationship over the year. Multiplying radiation by sine and cosine terms
    of day-of-year allows that relationship to vary smoothly with season.
    """
    ang = 2 * np.pi * X["doy"] / 365.25
    return pd.DataFrame(
        {
            "rad": X["rad"],
            "rad_cos": X["rad"] * np.cos(ang),
            "rad_sin": X["rad"] * np.sin(ang),
        },
        index=X.index,
    )


def fit_proportional(d: pd.DataFrame) -> float:
    """Fit the through-origin model ``capacity_factor = a * radiation``.

    The returned coefficient is the least-squares estimate of ``a`` when the
    intercept is constrained to zero. In closed form:

        a = sum(cf * radiation) / sum(radiation**2)
    """
    return (d["cf"] * d["rad_mean"]).sum() / (d["rad_mean"] ** 2).sum()


def metrics(y: pd.Series, p) -> dict:
    """Calculate RMSE, coefficient of determination, and mean residual.

    Residual convention throughout this project is actual minus predicted.
    Thus, a negative mean residual indicates average over-prediction.
    """
    e = y - p
    return {
        "rmse": float(np.sqrt((e ** 2).mean())),
        "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "mean_resid": float(e.mean()),
    }


# ---------------------------------------------------------------------------
# Experiments and model evaluation
# ---------------------------------------------------------------------------

def lag_check(df: pd.DataFrame) -> pd.DataFrame:
    """Measure correlation after shifting radiation by lags from -3 to +3 h.

    If the timestamp alignment is correct, the strongest correlation should
    occur at lag zero. This is a diagnostic, not by itself proof of causality
    or correct physical alignment.
    """
    full = df.asfreq("1h")
    return pd.DataFrame(
        {
            "lag_h": range(-3, 4),
            "corr": [
                full["cf"].corr(full["rad_mean"].shift(k))
                for k in range(-3, 4)
            ],
        }
    )


def compare_models(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Fit three point-prediction models and compare them on daytime test hours.

    Models:
    - proportional: a single fitted radiation coefficient, with no intercept;
    - linear + season: linear regression with seasonal radiation interactions;
    - gradient boosting: a nonlinear histogram-based gradient-boosting model.

    All models are fitted only on ``train``. Their predictions are evaluated
    on the daytime subset of ``test``.
    """
    day = test["rad_mean"] > DAY_MIN_RAD
    y = test.loc[day, "cf"]
    Xtr, Xte = add_features(train), add_features(test)[day]

    # Baseline 1: least-squares proportionality between radiation and capacity
    # factor. The coefficient is estimated exclusively from training data.
    a = fit_proportional(train)
    rows = {"proportional": a * test.loc[day, "rad_mean"]}

    # Baseline 2: linear regression with smooth seasonal modulation.
    lin = LinearRegression().fit(lin_features(Xtr), train["cf"])
    rows["linear + season"] = lin.predict(lin_features(Xte))

    # Model 3: nonlinear regression, allowing interactions and thresholds
    # between radiation, hour of day, and day of year.
    gbm = HistGradientBoostingRegressor(**GBM_PARAMS).fit(Xtr, train["cf"])
    rows["gradient boosting"] = gbm.predict(Xte)

    # Each row of the result corresponds to one model; columns are metrics.
    out = pd.DataFrame(
        {name: metrics(y, p) for name, p in rows.items()}
    ).T
    out["n_hours"] = len(y)
    return out


def quantile_intervals(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Estimate lower, median, and upper conditional prediction quantiles.

    Three separate gradient-boosting models are fitted with quantile loss:
    q=0.05, q=0.50, and q=0.95. The 5th and 95th percentiles define a nominal
    90% prediction interval; the 50th percentile is the median prediction.

    The models are fitted independently, so quantile crossing is possible
    (the predicted lower bound can exceed the upper bound). This function
    deliberately reports the raw model outputs apart from clipping negative
    lower bounds to zero.
    """
    Xtr, Xte = add_features(train), add_features(test)
    preds = {}

    for q in (0.05, 0.5, 0.95):
        m = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            **GBM_PARAMS,
        )
        preds[q] = m.fit(Xtr, train["cf"]).predict(Xte)

    return pd.DataFrame(
        {
            "y": test["cf"].values,
            "lo": np.clip(preds[0.05], 0, None),
            "med": preds[0.5],
            "hi": preds[0.95],
        },
        index=test.index,
    )


def monthly_table(res: pd.DataFrame, day: pd.Series) -> pd.DataFrame:
    """Summarise interval coverage and median-model errors by calendar month.

    ``coverage`` is the observed fraction of targets inside the predicted
    lower/upper interval. For a well-calibrated nominal 90% interval, this
    fraction should be approximately 0.90 over a sufficiently large sample.

    ``mean_resid`` uses actual minus median prediction: negative values mean
    that the model over-predicts on average.
    """
    d = res[day.values].copy()
    d["abs_err"] = (d["y"] - d["med"]).abs()
    d["inside"] = (d["y"] >= d["lo"]) & (d["y"] <= d["hi"])
    d["resid"] = d["y"] - d["med"]
    g = d.groupby(d.index.month.rename("month"))

    return pd.DataFrame(
        {
            "rel_err": g["abs_err"].mean() / g["y"].mean(),
            "coverage": g["inside"].mean(),
            "mean_resid": g["resid"].mean(),
        }
    )


def yearly_drift(df: pd.DataFrame) -> pd.DataFrame:
    """Track yearly radiation/output ratios and bias of an early-period model.

    A proportional model is fitted to the first two calendar years and then
    kept fixed. For each year, the function reports that year's fitted
    proportionality coefficient and the mean residual of the frozen model.
    Changes can indicate temporal drift, but they do not identify its cause.
    """
    first = df[df.index.year <= df.index.year.min() + 1]
    a_first = fit_proportional(first)
    rows = []

    for yr, g in df.groupby(df.index.year):
        # Restrict the yearly diagnostics to daytime observations.
        g = g[g["rad_mean"] > DAY_MIN_RAD]
        resid = g["cf"] - a_first * g["rad_mean"]

        rows.append(
            {
                "year": yr,
                "a_ratio": fit_proportional(g),
                "capacity_MW": g["DE_solar_capacity"].mean(),
                "generation_MW": g["DE_solar_generation_actual"].mean(),
                "radiation": g["rad_mean"].mean(),
                "frozen_model_resid": resid.mean(),
            }
        )

    return pd.DataFrame(rows).set_index("year")


def walk_forward(df: pd.DataFrame, window: int = 2) -> pd.DataFrame:
    """Evaluate gradient boosting year by year using a rolling training window.

    For each test year, the model is trained on the immediately preceding
    ``window`` calendar years and evaluated on the current year. This preserves
    chronological order and avoids training on future observations.
    """
    rows = []

    for yr in range(
        df.index.year.min() + window,
        df.index.year.max() + 1,
    ):
        tr = df[
            (df.index.year >= yr - window)
            & (df.index.year < yr)
        ]
        te = df[
            (df.index.year == yr)
            & (df["rad_mean"] > DAY_MIN_RAD)
        ]

        gbm = HistGradientBoostingRegressor(**GBM_PARAMS).fit(
            add_features(tr),
            tr["cf"],
        )
        m = metrics(te["cf"], gbm.predict(add_features(te)))
        rows.append(
            {
                "test_year": yr,
                "train_years": f"{yr - window}-{yr - 1}",
                **m,
            }
        )

    return pd.DataFrame(rows).set_index("test_year")


def alignment_effect() -> pd.DataFrame:
    """Compare proportional-model error with and without the one-hour shift.

    Both variants use the same chronological train/test split. The reported
    RMSE is calculated over all test hours, including night-time observations,
    so it is not directly comparable to the daytime-only model table.
    """
    rows = []

    for shift in (0, -1):
        d = build_dataset(shift)
        tr, te = d[d.index < TRAIN_END], d[d.index >= TRAIN_END]

        # Fit on the training period, then evaluate on the held-out period.
        a = fit_proportional(tr)
        rmse = float(
            np.sqrt(((te["cf"] - a * te["rad_mean"]) ** 2).mean())
        )
        rows.append(
            {
                "radiation_shift_h": shift,
                "rmse_all_hours": rmse,
            }
        )

    out = pd.DataFrame(rows).set_index("radiation_shift_h")

    # Relative RMSE change compared with the unshifted (shift=0) version.
    # A negative value means that applying the shift reduced the RMSE.
    out["change_vs_no_shift"] = (
        out["rmse_all_hours"] / out.loc[0, "rmse_all_hours"] - 1
    )
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_scatter(df):
    """Save a scatter plot of radiation against the observed capacity factor."""
    ax = df.plot.scatter(
        x="rad_mean",
        y="cf",
        s=1,
        alpha=0.1,
        figsize=(6.4, 4.8),
    )
    ax.set(
        xlabel="mean global radiation [MJ/m² per hour]",
        ylabel="solar capacity factor",
    )
    plt.tight_layout()
    plt.savefig(OUT / "scatter.png", dpi=130)
    plt.close()


def fig_weeks(res):
    """Plot actual values and 90% prediction intervals for two example weeks."""
    weeks = [
        ("2018-06-18", "2018-06-24"),
        ("2018-12-10", "2018-12-16"),
    ]
    fig, axs = plt.subplots(2, 1, figsize=(11, 7))

    for ax, (a, b) in zip(axs, weeks):
        w = res.loc[a:b]

        # Shaded region: 5th-to-95th predicted quantile.
        ax.fill_between(
            w.index,
            w["lo"],
            w["hi"],
            alpha=0.3,
            label="90% interval",
        )
        ax.plot(w.index, w["med"], label="median prediction")
        ax.plot(w.index, w["y"], "k", lw=1, label="actual")
        ax.set_ylabel("capacity factor")
        ax.legend()

    plt.tight_layout()
    plt.savefig(OUT / "uncertainty.png", dpi=130)
    plt.close()


def fig_monthly(tab):
    """Plot monthly interval coverage and mean prediction residual."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    # The dashed reference line is the nominal coverage of a 90% interval.
    ax[0].bar(tab.index, tab["coverage"])
    ax[0].axhline(0.9, c="k", ls="--")
    ax[0].set(
        xlabel="month",
        ylabel="coverage of 90% interval",
        ylim=(0.7, 1.0),
    )

    # Residuals are actual minus predicted: values below zero indicate
    # over-prediction, while values above zero indicate under-prediction.
    ax[1].bar(tab.index, tab["mean_resid"])
    ax[1].axhline(0, c="k", lw=0.8)
    ax[1].set(
        xlabel="month",
        ylabel="mean residual (negative = over-prediction)",
    )

    plt.tight_layout()
    plt.savefig(OUT / "monthly.png", dpi=130)
    plt.close()


def fig_drift(drift):
    """Plot the fitted yearly proportionality coefficient."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(drift.index, drift["a_ratio"], "o-")
    ax.set(
        xlabel="year",
        ylabel="output per radiation (a)",
        title="Radiation-to-output ratio",
    )
    plt.tight_layout()
    plt.savefig(OUT / "drift.png", dpi=130)
    plt.close()


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------

def main():
    """Run the complete analysis, save its outputs, and print the summary."""
    OUT.mkdir(exist_ok=True)

    # Build the aligned dataset and create a strictly chronological split.
    df = build_dataset()
    train = df[df.index < TRAIN_END]
    test = df[df.index >= TRAIN_END]
    day_test = test["rad_mean"] > DAY_MIN_RAD

    print(
        f"{len(df)} hours, train {len(train)}, "
        f"test {len(test)} ({day_test.sum()} daytime)"
    )

    # Run the diagnostics and model experiments.
    lag = lag_check(df)
    models = compare_models(train, test)
    res = quantile_intervals(train, test)

    # Evaluate interval calibration on daytime test observations. Coverage is
    # the fraction of actual values between the 5th and 95th predicted
    # quantiles; mean width measures the average interval size.
    inside = (res["y"] >= res["lo"]) & (res["y"] <= res["hi"])
    coverage = float(inside[day_test.values].mean())
    width = float((res["hi"] - res["lo"])[day_test.values].mean())

    # Count quantile crossings. A positive count means the independently
    # fitted lower quantile exceeded the upper quantile for some observations.
    crossings = int((res["lo"] > res["hi"]).sum())

    monthly = monthly_table(res, day_test)
    drift = yearly_drift(df)
    wf = walk_forward(df)
    align = alignment_effect()

    # Save the numerical results as separate, machine-readable CSV files.
    lag.to_csv(OUT / "lag_check.csv", index=False)
    models.to_csv(OUT / "models.csv")
    monthly.to_csv(OUT / "monthly.csv")
    drift.to_csv(OUT / "drift.csv")
    wf.to_csv(OUT / "walk_forward.csv")
    align.to_csv(OUT / "alignment_effect.csv")

    # Generate the figures from the same result tables used in the summary.
    fig_scatter(df)
    fig_weeks(res)
    fig_monthly(monthly)
    fig_drift(drift)

    # Assemble a reproducible human-readable report. The metrics table is
    # daytime-only, whereas the alignment experiment explicitly uses all
    # held-out hours; that distinction is stated in the section headings/text.
    summary = (
        "# Results\n\n"
        f"Train: before {TRAIN_END}; test: from {TRAIN_END}. "
        "Metrics on daytime hours only.\n\n"
        "## Effect of the one-hour shift "
        "(proportional model, all test hours)\n\n"
        + align.round(4).to_markdown()
        + "\n\n"
        "## Lag check (should peak at 0)\n\n"
        + lag.round(4).to_markdown(index=False)
        + "\n\n"
        "## Models\n\n"
        + models.round(4).to_markdown()
        + "\n\n"
        f"## 90% interval (daytime)\n\n"
        f"coverage = {coverage:.3f}, mean width = {width:.4f}, "
        f"rows with lower bound above upper bound = {crossings}\n\n"
        "## By month\n\n"
        + monthly.round(3).to_markdown()
        + "\n\n"
        "## Yearly drift\n\n"
        + drift.round(4).to_markdown()
        + "\n\n"
        "## Walk-forward (2-year training window)\n\n"
        + wf.round(4).to_markdown()
        + "\n"
    )

    (OUT / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
