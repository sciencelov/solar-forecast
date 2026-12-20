"""
Solar output in Germany from DWD radiation, with prediction intervals.

Data:   Open Power System Data (hourly solar generation and capacity)
        DWD global radiation from five stations (via the wetterdienst package)
Run:    python3 solar_forecast.py
Output: results/*.csv, results/*.png, results/summary.md

The first run downloads the DWD data and caches it in dwd_radiation.csv.
Delete that file to download again.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

# ----------------------------------------------------------------- settings
HERE = Path(__file__).parent
OPSD_FILE = HERE / "time_series_15min_singleindex.csv"
DWD_CACHE = HERE / "dwd_radiation.csv"
OUT = HERE / "results"

STATION_IDS = ["00183", "00662", "00853", "04928", "05404"]  # N, middle, E, SW, SE
START, END = "2015-01-01", "2019-12-29"   # OPSD capacity is missing after 2019-12-29
TRAIN_END = "2018-01-01"                  # train < this date, test >= this date
DAY_MIN_RAD = 0.05                        # "daytime" = mean radiation above this [MJ/m2 per hour]
GBM_PARAMS = dict(max_iter=300, learning_rate=0.05, random_state=0)


# --------------------------------------------------------------------- data
def load_opsd() -> pd.DataFrame:
    df = pd.read_csv(
        OPSD_FILE,
        usecols=["utc_timestamp", "DE_solar_generation_actual", "DE_solar_capacity"],
        index_col="utc_timestamp",
        parse_dates=True,
    )
    return df.resample("1h").mean()  # 4 quarter-hours -> 1 hour


def load_dwd() -> pd.DataFrame:
    if not DWD_CACHE.exists():
        from wetterdienst.provider.dwd.observation import DwdObservationRequest

        req = DwdObservationRequest(
            parameters=[("hourly", "solar", "radiation_global")],
            start=START,
            end=END,
        ).filter_by_station_id(STATION_IDS)
        req.values().all().df.to_pandas().to_csv(DWD_CACHE, index=False)
    dwd = pd.read_csv(DWD_CACHE, dtype={"station_id": str})
    dwd["timestamp"] = pd.to_datetime(dwd["timestamp"], utc=True)
    return dwd


def build_dataset(shift: int = -1) -> pd.DataFrame:
    opsd = load_opsd()
    dwd = load_dwd()

    rad = dwd.pivot(index="timestamp", columns="station_id", values="value")
    grid = pd.date_range(START, END + " 23:00", freq="1h", tz="UTC")
    rad = rad.reindex(grid)  # missing hours become NaN

    # DWD stamps hourly solar sums at the END of the hour (timestamp_position "end" in the
    # wetterdienst metadata), OPSD at the START of the period: shift radiation by one hour so
    # both describe the same hour. shift=0 disables this (used to measure its effect).
    rad_mean = rad.mean(axis=1).shift(shift).rename("rad_mean")

    df = opsd.join(rad_mean, how="inner")
    df["cf"] = df["DE_solar_generation_actual"] / df["DE_solar_capacity"]  # capacity factor
    return df.dropna(subset=["cf", "rad_mean"])


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"rad": d["rad_mean"], "hour": d.index.hour, "doy": d.index.day_of_year},
        index=d.index,
    )


def lin_features(X: pd.DataFrame) -> pd.DataFrame:
    ang = 2 * np.pi * X["doy"] / 365.25
    return pd.DataFrame(
        {"rad": X["rad"], "rad_cos": X["rad"] * np.cos(ang), "rad_sin": X["rad"] * np.sin(ang)},
        index=X.index,
    )


def fit_proportional(d: pd.DataFrame) -> float:
    return (d["cf"] * d["rad_mean"]).sum() / (d["rad_mean"] ** 2).sum()


def metrics(y: pd.Series, p) -> dict:
    e = y - p
    return {
        "rmse": float(np.sqrt((e ** 2).mean())),
        "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "mean_resid": float(e.mean()),
    }


# -------------------------------------------------------------- experiments
def lag_check(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation of capacity factor with radiation shifted by -3..+3 hours.
    On the aligned data the maximum should be at lag 0."""
    full = df.asfreq("1h")
    return pd.DataFrame(
        {"lag_h": range(-3, 4),
         "corr": [full["cf"].corr(full["rad_mean"].shift(k)) for k in range(-3, 4)]}
    )


def compare_models(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    day = test["rad_mean"] > DAY_MIN_RAD
    y = test.loc[day, "cf"]
    Xtr, Xte = add_features(train), add_features(test)[day]

    a = fit_proportional(train)
    rows = {"proportional": a * test.loc[day, "rad_mean"]}
    lin = LinearRegression().fit(lin_features(Xtr), train["cf"])
    rows["linear + season"] = lin.predict(lin_features(Xte))
    gbm = HistGradientBoostingRegressor(**GBM_PARAMS).fit(Xtr, train["cf"])
    rows["gradient boosting"] = gbm.predict(Xte)

    out = pd.DataFrame({name: metrics(y, p) for name, p in rows.items()}).T
    out["n_hours"] = len(y)
    return out


def quantile_intervals(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    Xtr, Xte = add_features(train), add_features(test)
    preds = {}
    for q in (0.05, 0.5, 0.95):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, **GBM_PARAMS)
        preds[q] = m.fit(Xtr, train["cf"]).predict(Xte)
    return pd.DataFrame(
        {"y": test["cf"].values, "lo": np.clip(preds[0.05], 0, None),
         "med": preds[0.5], "hi": preds[0.95]},
        index=test.index,
    )


def monthly_table(res: pd.DataFrame, day: pd.Series) -> pd.DataFrame:
    d = res[day.values].copy()
    d["abs_err"] = (d["y"] - d["med"]).abs()
    d["inside"] = (d["y"] >= d["lo"]) & (d["y"] <= d["hi"])
    d["resid"] = d["y"] - d["med"]  # negative = model predicts too much
    g = d.groupby(d.index.month.rename("month"))
    return pd.DataFrame(
        {"rel_err": g["abs_err"].mean() / g["y"].mean(),
         "coverage": g["inside"].mean(),
         "mean_resid": g["resid"].mean()}
    )


def yearly_drift(df: pd.DataFrame) -> pd.DataFrame:
    """Radiation-to-output ratio per year, plus the bias of a model frozen on the first two years."""
    first = df[df.index.year <= df.index.year.min() + 1]
    a_first = fit_proportional(first)
    rows = []
    for yr, g in df.groupby(df.index.year):
        g = g[g["rad_mean"] > DAY_MIN_RAD]
        resid = g["cf"] - a_first * g["rad_mean"]
        rows.append({"year": yr, "a_ratio": fit_proportional(g),
                     "capacity_MW": g["DE_solar_capacity"].mean(),
                     "generation_MW": g["DE_solar_generation_actual"].mean(),
                     "radiation": g["rad_mean"].mean(),
                     "frozen_model_resid": resid.mean()})
    return pd.DataFrame(rows).set_index("year")


def walk_forward(df: pd.DataFrame, window: int = 2) -> pd.DataFrame:
    rows = []
    for yr in range(df.index.year.min() + window, df.index.year.max() + 1):
        tr = df[(df.index.year >= yr - window) & (df.index.year < yr)]
        te = df[(df.index.year == yr) & (df["rad_mean"] > DAY_MIN_RAD)]
        gbm = HistGradientBoostingRegressor(**GBM_PARAMS).fit(add_features(tr), tr["cf"])
        m = metrics(te["cf"], gbm.predict(add_features(te)))
        rows.append({"test_year": yr, "train_years": f"{yr - window}-{yr - 1}", **m})
    return pd.DataFrame(rows).set_index("test_year")


def alignment_effect() -> pd.DataFrame:
    """Error of the proportional model on the test years (all hours) without and with the shift."""
    rows = []
    for shift in (0, -1):
        d = build_dataset(shift)
        tr, te = d[d.index < TRAIN_END], d[d.index >= TRAIN_END]
        a = fit_proportional(tr)
        rmse = float(np.sqrt(((te["cf"] - a * te["rad_mean"]) ** 2).mean()))
        rows.append({"radiation_shift_h": shift, "rmse_all_hours": rmse})
    out = pd.DataFrame(rows).set_index("radiation_shift_h")
    out["change_vs_no_shift"] = out["rmse_all_hours"] / out.loc[0, "rmse_all_hours"] - 1
    return out


# ------------------------------------------------------------------- figures
def fig_scatter(df):
    ax = df.plot.scatter(x="rad_mean", y="cf", s=1, alpha=0.1, figsize=(6.4, 4.8))
    ax.set(xlabel="mean global radiation [MJ/m² per hour]", ylabel="solar capacity factor")
    plt.tight_layout(); plt.savefig(OUT / "scatter.png", dpi=130); plt.close()


def fig_weeks(res):
    weeks = [("2018-06-18", "2018-06-24"), ("2018-12-10", "2018-12-16")]
    fig, axs = plt.subplots(2, 1, figsize=(11, 7))
    for ax, (a, b) in zip(axs, weeks):
        w = res.loc[a:b]
        ax.fill_between(w.index, w["lo"], w["hi"], alpha=0.3, label="90% interval")
        ax.plot(w.index, w["med"], label="median prediction")
        ax.plot(w.index, w["y"], "k", lw=1, label="actual")
        ax.set_ylabel("capacity factor"); ax.legend()
    plt.tight_layout(); plt.savefig(OUT / "uncertainty.png", dpi=130); plt.close()


def fig_monthly(tab):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(tab.index, tab["coverage"]); ax[0].axhline(0.9, c="k", ls="--")
    ax[0].set(xlabel="month", ylabel="coverage of 90% interval", ylim=(0.7, 1.0))
    ax[1].bar(tab.index, tab["mean_resid"]); ax[1].axhline(0, c="k", lw=0.8)
    ax[1].set(xlabel="month", ylabel="mean residual (negative = over-prediction)")
    plt.tight_layout(); plt.savefig(OUT / "monthly.png", dpi=130); plt.close()


def fig_drift(drift):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(drift.index, drift["a_ratio"], "o-")
    ax.set(xlabel="year", ylabel="output per radiation (a)", title="Radiation-to-output ratio")
    plt.tight_layout(); plt.savefig(OUT / "drift.png", dpi=130); plt.close()


# ---------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    df = build_dataset()
    train, test = df[df.index < TRAIN_END], df[df.index >= TRAIN_END]
    day_test = test["rad_mean"] > DAY_MIN_RAD
    print(f"{len(df)} hours, train {len(train)}, test {len(test)} ({day_test.sum()} daytime)")

    lag = lag_check(df)
    models = compare_models(train, test)
    res = quantile_intervals(train, test)
    inside = (res["y"] >= res["lo"]) & (res["y"] <= res["hi"])
    coverage = float(inside[day_test.values].mean())
    width = float((res["hi"] - res["lo"])[day_test.values].mean())
    crossings = int((res["lo"] > res["hi"]).sum())
    monthly = monthly_table(res, day_test)
    drift = yearly_drift(df)
    wf = walk_forward(df)
    align = alignment_effect()

    lag.to_csv(OUT / "lag_check.csv", index=False)
    models.to_csv(OUT / "models.csv")
    monthly.to_csv(OUT / "monthly.csv")
    drift.to_csv(OUT / "drift.csv")
    wf.to_csv(OUT / "walk_forward.csv")
    align.to_csv(OUT / "alignment_effect.csv")
    fig_scatter(df); fig_weeks(res); fig_monthly(monthly); fig_drift(drift)

    summary = (
        "# Results\n\n"
        f"Train: before {TRAIN_END}; test: from {TRAIN_END}. Metrics on daytime hours only.\n\n"
        "## Effect of the one-hour shift (proportional model, all test hours)\n\n"
        + align.round(4).to_markdown() + "\n\n"
        "## Lag check (should peak at 0)\n\n" + lag.round(4).to_markdown(index=False) + "\n\n"
        "## Models\n\n" + models.round(4).to_markdown() + "\n\n"
        f"## 90% interval (daytime)\n\ncoverage = {coverage:.3f}, mean width = {width:.4f}, "
        f"rows with lower bound above upper bound = {crossings}\n\n"
        "## By month\n\n" + monthly.round(3).to_markdown() + "\n\n"
        "## Yearly drift\n\n" + drift.round(4).to_markdown() + "\n\n"
        "## Walk-forward (2-year training window)\n\n" + wf.round(4).to_markdown() + "\n"
    )
    (OUT / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
