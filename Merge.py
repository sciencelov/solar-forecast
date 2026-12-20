import pandas as pd
import matplotlib.pyplot as plt

opsd = pd.read_csv("opsd_hourly.csv", index_col=0, parse_dates=True)
dwd = pd.read_csv("dwd_radiation.csv", parse_dates=["timestamp"])

# one column per station, on a complete hourly grid (UTC)
rad = dwd.pivot(index="timestamp", columns="station_id", values="value")
grid = pd.date_range("2015-01-01", "2019-12-29 23:00", freq="1h", tz="UTC")
rad = rad.reindex(grid)
print(rad.isna().mean())            # real gaps now show up

rad["rad_mean"] = rad.mean(axis=1).shift(-1)   # align DWD (end-stamped) with OPSD (start-stamped)

# merge with solar output and compute capacity factor
df = opsd.join(rad["rad_mean"], how="inner")
df["cf"] = df["DE_solar_generation_actual"] / df["DE_solar_capacity"]

# does my capacity factor match OPSD's ready-made profile?
print((df["cf"] - df["DE_solar_profile"]).abs().describe())

df = df.dropna(subset=["cf", "rad_mean"])
print(len(df))
print(df[["cf", "rad_mean"]].corr())

df.plot.scatter(x="rad_mean", y="cf", s=1, alpha=0.1)
plt.xlabel("mean global radiation [MJ/m² per hour]")
plt.ylabel("solar capacity factor")
plt.show()

import numpy as np

# 1) timing check: shift radiation by -3..+3 hours, see which lag correlates best
full = df.asfreq("1h")                       # puts missing hours back as NaN
for lag in range(-3, 4):
    print(lag, round(full["cf"].corr(full["rad_mean"].shift(lag)), 4))

# 2) baseline model: cf = a * radiation, fitted on 2015-2017, tested on 2018-2019
train = df[df.index < "2018-01-01"]
test = df[df.index >= "2018-01-01"]
a = (train["cf"] * train["rad_mean"]).sum() / (train["rad_mean"] ** 2).sum()
pred = a * test["rad_mean"]

rmse = np.sqrt(((test["cf"] - pred) ** 2).mean())
r2 = 1 - ((test["cf"] - pred) ** 2).sum() / ((test["cf"] - test["cf"].mean()) ** 2).sum()
print("a =", a, " RMSE =", rmse, " R2 =", r2)
print("RMSE if we always predict the mean:", test["cf"].std())

day = test["rad_mean"] > 0.05            # exclude night and the very darkest hours
err = (test["cf"] - pred)[day]
rmse_day = np.sqrt((err ** 2).mean())
r2_day = 1 - (err ** 2).sum() / ((test["cf"][day] - test["cf"][day].mean()) ** 2).sum()
print("daytime only: RMSE =", rmse_day, " R2 =", r2_day, " hours:", day.sum())

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

def add_features(d):
    X = pd.DataFrame(index=d.index)
    X["rad"] = d["rad_mean"]
    X["hour"] = d.index.hour
    X["doy"] = d.index.dayofyear
    return X

Xtr, Xte = add_features(train), add_features(test)

def report(name, p):
    e = (test["cf"] - p)[day]
    rmse = np.sqrt((e ** 2).mean())
    r2 = 1 - (e ** 2).sum() / ((test["cf"][day] - test["cf"][day].mean()) ** 2).sum()
    print(f"{name:28s} daytime RMSE = {rmse:.4f}   R2 = {r2:.4f}")

report("proportional (baseline)", a * test["rad_mean"])

# linear model where the radiation effect can change with the season
def lin_features(X):
    ang = 2 * np.pi * X["doy"] / 365.25
    return pd.DataFrame({"rad": X["rad"],
                         "rad_cos": X["rad"] * np.cos(ang),
                         "rad_sin": X["rad"] * np.sin(ang)}, index=X.index)

lin = LinearRegression().fit(lin_features(Xtr), train["cf"])
report("linear + season", lin.predict(lin_features(Xte)))

# gradient boosting: learns nonlinear shape, hour and season effects itself
gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
gbm.fit(Xtr, train["cf"])
report("gradient boosting", gbm.predict(Xte))

q_pred = {}
for q in (0.05, 0.5, 0.95):
    m = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                      max_iter=300, learning_rate=0.05, random_state=0)
    m.fit(Xtr, train["cf"])
    q_pred[q] = m.predict(Xte)

res = pd.DataFrame({"y": test["cf"].values,
                    "lo": np.clip(q_pred[0.05], 0, None),
                    "med": q_pred[0.5],
                    "hi": q_pred[0.95]}, index=test.index)

inside = (res["y"] >= res["lo"]) & (res["y"] <= res["hi"])
d = day.values
print("coverage of the 90% interval, all hours:", inside.mean())
print("coverage of the 90% interval, daytime  :", inside[d].mean())
print("mean interval width, daytime           :", (res["hi"] - res["lo"])[d].mean())

# where is the model worst? mean absolute error per month, daytime only
abs_err = (res["y"] - res["med"]).abs()[d]
print(abs_err.groupby(abs_err.index.month).mean().round(4))

# one summer week and one winter week
fig, axs = plt.subplots(2, 1, figsize=(11, 7))
for ax, (a_, b_) in zip(axs, [("2018-06-18", "2018-06-24"), ("2018-12-10", "2018-12-16")]):
    w = res.loc[a_:b_]
    ax.fill_between(w.index, w["lo"], w["hi"], alpha=0.3, label="90% interval")
    ax.plot(w.index, w["med"], label="median prediction")
    ax.plot(w.index, w["y"], "k", lw=1, label="actual")
    ax.set_ylabel("capacity factor"); ax.legend()
plt.tight_layout()
plt.savefig("uncertainty.png", dpi=130)



# relative error per month, and coverage per month (daytime only)
dd = res[d].copy()
dd["abs_err"] = (dd["y"] - dd["med"]).abs()
dd["inside"] = (dd["y"] >= dd["lo"]) & (dd["y"] <= dd["hi"])
g = dd.groupby(dd.index.month)
print(pd.DataFrame({"rel_err": g["abs_err"].mean() / g["y"].mean(),
                    "coverage": g["inside"].mean()}).round(3))

dd["resid"] = dd["y"] - dd["med"]           # negative = model predicts too much
print(dd.groupby(dd.index.month)["resid"].mean().round(4))


for yr, g in df.groupby(df.index.year):
    g = g[g["rad_mean"] > 0.05]
    a_yr = (g["cf"] * g["rad_mean"]).sum() / (g["rad_mean"] ** 2).sum()
    print(yr, round(a_yr, 4), len(g))


# 1) where does the drop come from? yearly means on daytime hours
dayall = df[df["rad_mean"] > 0.05]
print(dayall.groupby(dayall.index.year).agg(
    capacity_MW=("DE_solar_capacity", "mean"),
    generation_MW=("DE_solar_generation_actual", "mean"),
    rad=("rad_mean", "mean"),
    cf=("cf", "mean")).round(3))

# 2) does the model get worse over time? fit on 2015-2016 only, test each later year
tr = df[df.index < "2017-01-01"]
a_tr = (tr["cf"] * tr["rad_mean"]).sum() / (tr["rad_mean"] ** 2).sum()
for yr in (2017, 2018, 2019):
    te = df[(df.index.year == yr) & (df["rad_mean"] > 0.05)]
    r = te["cf"] - a_tr * te["rad_mean"]
    print(yr, "mean residual:", round(r.mean(), 4), " RMSE:", round(np.sqrt((r ** 2).mean()), 4))

rows = []
for yr in (2017, 2018, 2019):
    tr = df[(df.index.year >= yr - 2) & (df.index.year < yr)]
    te = df[(df.index.year == yr) & (df["rad_mean"] > 0.05)]
    g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    g.fit(add_features(tr), tr["cf"])
    r = te["cf"] - g.predict(add_features(te))
    rows.append((yr, round(r.mean(), 4), round(np.sqrt((r ** 2).mean()), 4)))
print(pd.DataFrame(rows, columns=["test_year", "mean_resid", "rmse"]))