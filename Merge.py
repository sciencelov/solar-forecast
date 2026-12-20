"""
German Solar Generation: Data Analysis and Predictive Modelling
================================================================

Purpose
-------
Investigate the relationship between measured global solar radiation and
actual German solar electricity generation.

The analysis combines:
1. Hourly electricity-generation and installed-capacity data from OPSD.
2. Hourly global-radiation observations from five DWD weather stations.

The script performs the following experiments:
- Align the timestamps of the OPSD and DWD datasets.
- Construct the solar capacity factor.
- Compare the calculated capacity factor with the OPSD solar profile.
- Examine the temporal relationship between radiation and generation.
- Fit and evaluate several regression models.
- Estimate conditional prediction intervals using quantile regression.
- Analyse model errors by month and year.
- Investigate changes in the radiation-to-output relationship over time.
- Perform a chronological, rolling-window evaluation.

Important scope limitation
--------------------------
The models use measured radiation from the same hour as the generation
observation. They therefore estimate solar generation conditional on
contemporaneous radiation. They are not day-ahead forecasts and do not use
weather forecasts as future predictors.

Input files
-----------
- opsd_hourly.csv
- dwd_radiation.csv

Output
------
- uncertainty.png

The remaining diagnostics and numerical results are printed to the terminal.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression


# =====================================================================
# 1. Load the previously prepared datasets
# =====================================================================

# Load the hourly OPSD dataset.
#
# index_col=0:
#     Use the first column (the timestamp) as the DataFrame index.
#
# parse_dates=True:
#     Interpret the index as datetime values rather than ordinary strings.

opsd = pd.read_csv(
    "opsd_hourly.csv",
    index_col=0,
    parse_dates=True,
)

# Load the DWD observations and parse the timestamp column as datetimes.
#
# Unlike OPSD, the DWD table contains one row per station and observation
# timestamp. It will be transformed into a station-based time series below.

dwd = pd.read_csv(
    "dwd_radiation.csv",
    parse_dates=["timestamp"],
)


# =====================================================================
# 2. Reshape and align the DWD radiation observations
# =====================================================================

# Convert the DWD table from long format to wide format.
#
# Before pivoting:
#     Each row represents one station at one timestamp.
#
# After pivoting:
#     Each station has its own column, and timestamps form the index.
#
# The resulting table contains one radiation time series per station.

rad = dwd.pivot(
    index="timestamp",
    columns="station_id",
    values="value",
)

# Construct a complete hourly UTC time index for the observation period.
#
# A complete grid is important because timestamps missing from the original
# DWD data would otherwise be invisible in a simple missing-value analysis.

grid = pd.date_range(
    "2015-01-01",
    "2019-12-29 23:00",
    freq="1h",
    tz="UTC",
)

# Reindex the station data onto the complete hourly grid.
#
# Any missing station-hour combination is now explicitly represented by NaN.

rad = rad.reindex(grid)

# Inspect the proportion of missing observations for each station.
#
# This is a more informative assessment of temporal completeness because
# missing timestamps have been introduced by the reindexing operation.

print(rad.isna().mean())

# Calculate the arithmetic mean radiation across the available stations.
#
# DWD timestamps its hourly radiation sums at the END of the observed hour,
# whereas OPSD timestamps its hourly values at the START of the period.
#
# Shifting the radiation series by -1 hour aligns the observations so that
# both datasets refer to the same physical hour.
#
# Note:
# The mean is calculated across the available station observations. It is
# not an area-weighted estimate of radiation over the whole of Germany.

rad["rad_mean"] = rad.mean(axis=1).shift(-1)


# =====================================================================
# 3. Combine radiation and electricity-generation data
# =====================================================================

# Join the hourly OPSD data with the aligned mean radiation series.
#
# An inner join retains timestamps that occur in both datasets.

df = opsd.join(
    rad["rad_mean"],
    how="inner",
)

# Calculate the solar capacity factor:
#
#     capacity factor = actual solar generation / installed capacity
#
# The capacity factor is dimensionless. It describes the fraction of
# installed generation capacity represented by actual electricity output.

df["cf"] = (
    df["DE_solar_generation_actual"]
    / df["DE_solar_capacity"]
)

# Compare the calculated capacity factor with the ready-made OPSD profile.
#
# The absolute difference is used because the interest here is the magnitude
# of disagreement, irrespective of its sign.
#
# If the two quantities are equivalent, the differences should be close to
# zero, apart from possible rounding or methodological differences.

print(
    (
        df["cf"] - df["DE_solar_profile"]
    ).abs().describe()
)

# Remove observations for which either the capacity factor or radiation
# is unavailable. These observations cannot be used in the subsequent
# regression analysis.

df = df.dropna(
    subset=["cf", "rad_mean"],
)

# Report the number of complete observations remaining.

print(len(df))

# Calculate the Pearson correlation between capacity factor and radiation.
#
# This provides an initial measure of their linear association.
# Correlation alone does not establish causality or predictive accuracy.

print(
    df[["cf", "rad_mean"]].corr()
)


# =====================================================================
# 4. Visualise the radiation-generation relationship
# =====================================================================

# Plot each available hourly observation as a point.
#
# A small marker size and transparency reduce visual overplotting.
#
# The resulting scatter plot provides an initial view of:
# - The overall relationship between radiation and generation.
# - Possible nonlinear behaviour.
# - The spread of generation values at comparable radiation levels.

df.plot.scatter(
    x="rad_mean",
    y="cf",
    s=1,
    alpha=0.1,
)

plt.xlabel("mean global radiation [MJ/m² per hour]")
plt.ylabel("solar capacity factor")
plt.show()


# =====================================================================
# 5. Temporal alignment diagnostic
# =====================================================================

# Restore a complete hourly index.
#
# Missing hours are reintroduced as NaN. This ensures that shifting the
# radiation series by one position corresponds to shifting it by one hour,
# rather than by one available observation.

full = df.asfreq("1h")

# Calculate the correlation between capacity factor and radiation for
# time shifts ranging from -3 to +3 hours.
#
# A maximum correlation at lag zero is consistent with the chosen alignment.
#
# The sign convention is determined by pandas:
#     shift(k) moves the radiation series by k index positions.

for lag in range(-3, 4):
    print(
        lag,
        round(
            full["cf"].corr(
                full["rad_mean"].shift(lag)
            ),
            4,
        ),
    )


# =====================================================================
# 6. Chronological training and test split
# =====================================================================

# Divide the observations chronologically:
#
# Training period:
#     2015-2017
#
# Test period:
#     2018-2019
#
# The test observations are not used to fit the models. This provides a
# more realistic evaluation than randomly splitting a time series, although
# it does not eliminate every possible source of temporal dependence.

train = df[df.index < "2018-01-01"]
test = df[df.index >= "2018-01-01"]


# =====================================================================
# 7. Baseline model: proportional radiation relationship
# =====================================================================

# Assume a simple proportional relationship:
#
#     cf = a * radiation
#
# The coefficient a is estimated by least squares with the intercept
# constrained to zero.
#
# The analytical solution is:
#
#     a = sum(cf * radiation) / sum(radiation**2)
#
# Only training observations are used to estimate a.

a = (
    (train["cf"] * train["rad_mean"]).sum()
    / (train["rad_mean"] ** 2).sum()
)

# Apply the fitted proportional model to the test observations.

pred = a * test["rad_mean"]

# Calculate the root mean squared error (RMSE).
#
# RMSE = sqrt(mean((actual - predicted)**2))
#
# Squaring the residuals penalises larger errors more strongly.

rmse = np.sqrt(
    (
        (test["cf"] - pred) ** 2
    ).mean()
)

# Calculate the coefficient of determination R².
#
# R² = 1 - SSE / SST
#
# SSE: sum of squared prediction residuals.
# SST: total sum of squared deviations from the test-set mean.
#
# R² measures the model's performance relative to predicting the
# test-set mean. It can be negative when the model performs worse
# than that reference prediction.

r2 = 1 - (
    (test["cf"] - pred) ** 2
).sum() / (
    (test["cf"] - test["cf"].mean()) ** 2
).sum()

print(
    "a =",
    a,
    " RMSE =",
    rmse,
    " R2 =",
    r2,
)

# Calculate the standard deviation of the test-set capacity factor.
#
# This provides a simple scale reference for the variation in the target.
# It is not exactly the RMSE of a mean predictor because pandas uses the
# sample standard deviation by default.

print(
    "RMSE if we always predict the mean:",
    test["cf"].std(),
)


# =====================================================================
# 8. Evaluate the baseline model on daytime observations
# =====================================================================

# Define daytime observations using a radiation threshold.
#
# Very dark and night-time hours are excluded because they can dominate
# the overall evaluation with observations where solar output is close
# to zero.

day = test["rad_mean"] > 0.05

# Calculate residuals for daytime observations only.
#
# Residual convention:
#
#     residual = actual - predicted
#
# Negative residuals indicate over-prediction.
# Positive residuals indicate under-prediction.

err = (test["cf"] - pred)[day]

# Calculate daytime RMSE and R².

rmse_day = np.sqrt(
    (err ** 2).mean()
)

r2_day = 1 - (
    (err ** 2).sum()
    / (
        (
            test["cf"][day]
            - test["cf"][day].mean()
        ) ** 2
    ).sum()
)

print(
    "daytime only: RMSE =",
    rmse_day,
    " R2 =",
    r2_day,
    " hours:",
    day.sum(),
)


# =====================================================================
# 9. Construct explanatory features for machine-learning models
# =====================================================================

def add_features(d):
    """Create the feature matrix for the nonlinear regression model.

    Features
    --------
    rad:
        Mean global radiation across the selected DWD stations.

    hour:
        Hour of the day, from 0 to 23.

    doy:
        Day of the year, from 1 to 365 or 366.

    These variables allow the model to learn relationships involving
    radiation, daily timing, and seasonal timing.
    """
    X = pd.DataFrame(index=d.index)

    X["rad"] = d["rad_mean"]
    X["hour"] = d.index.hour
    X["doy"] = d.index.dayofyear

    return X


# Construct training and test feature matrices.
#
# The target variable remains the solar capacity factor.

Xtr = add_features(train)
Xte = add_features(test)


# =====================================================================
# 10. Common model-evaluation function
# =====================================================================

def report(name, p):
    """Print daytime RMSE and R² for a supplied prediction series.

    Parameters
    ----------
    name:
        Descriptive model name.

    p:
        Predictions corresponding to the observations in the test dataset.

    The evaluation is restricted to the daytime mask defined above.
    """
    e = (test["cf"] - p)[day]

    rmse = np.sqrt(
        (e ** 2).mean()
    )

    r2 = 1 - (
        (e ** 2).sum()
        / (
            (
                test["cf"][day]
                - test["cf"][day].mean()
            ) ** 2
        ).sum()
    )

    print(
        f"{name:28s} daytime RMSE = {rmse:.4f}   R2 = {r2:.4f}"
    )


# Evaluate the proportional baseline on daytime observations.

report(
    "proportional (baseline)",
    a * test["rad_mean"],
)


# =====================================================================
# 11. Linear regression with seasonal modulation
# =====================================================================

def lin_features(X):
    """Create seasonal interaction features for linear regression.

    The day-of-year variable is transformed into sine and cosine terms.
    These terms represent a smooth periodic annual cycle.

    Multiplying radiation by these terms allows the fitted radiation
    coefficient to vary smoothly with the season.

    The resulting model is still linear in its fitted coefficients.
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


# Fit the seasonal linear regression using training observations only.

lin = LinearRegression().fit(
    lin_features(Xtr),
    train["cf"],
)

# Predict the test observations and evaluate daytime performance.

report(
    "linear + season",
    lin.predict(lin_features(Xte)),
)


# =====================================================================
# 12. Nonlinear regression: histogram gradient boosting
# =====================================================================

# Histogram-based gradient boosting builds an ensemble of decision trees.
#
# Unlike the linear model, it can learn nonlinear relationships and
# interactions between radiation, hour of day, and day of year.
#
# max_iter:
#     Maximum number of boosting iterations.
#
# learning_rate:
#     Contribution of each boosting iteration.
#
# random_state:
#     Fixes the random seed for reproducibility.

gbm = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    random_state=0,
)

# Fit the model using the training features and capacity factor.

gbm.fit(
    Xtr,
    train["cf"],
)

# Evaluate the nonlinear model on the daytime test observations.

report(
    "gradient boosting",
    gbm.predict(Xte),
)


# =====================================================================
# 13. Quantile regression: estimate prediction intervals
# =====================================================================

# Instead of estimating only the conditional mean, fit three models
# to estimate different conditional quantiles of the capacity factor.
#
# q = 0.05:
#     Estimated 5th percentile (lower interval boundary).
#
# q = 0.50:
#     Estimated median.
#
# q = 0.95:
#     Estimated 95th percentile (upper interval boundary).
#
# The interval between the 5th and 95th percentiles is nominally a
# 90% prediction interval.
#
# Each quantile is fitted independently. Consequently, quantile crossing
# is possible: the estimated lower quantile can exceed the upper quantile.

q_pred = {}

for q in (0.05, 0.5, 0.95):
    m = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_iter=300,
        learning_rate=0.05,
        random_state=0,
    )

    # Fit the quantile model using the training observations.

    m.fit(
        Xtr,
        train["cf"],
    )

    # Predict the requested conditional quantile for the test period.

    q_pred[q] = m.predict(Xte)


# Assemble the observed values and predicted quantiles into one DataFrame.
#
# lo:
#     Lower predicted boundary (5th percentile).
#
# med:
#     Median prediction (50th percentile).
#
# hi:
#     Upper predicted boundary (95th percentile).
#
# The lower boundary is clipped at zero because negative solar capacity
# factors are not physically meaningful.

res = pd.DataFrame(
    {
        "y": test["cf"].values,
        "lo": np.clip(q_pred[0.05], 0, None),
        "med": q_pred[0.5],
        "hi": q_pred[0.95],
    },
    index=test.index,
)


# =====================================================================
# 14. Evaluate prediction-interval coverage and width
# =====================================================================

# Determine whether each observed capacity factor lies inside its interval.
#
# An observation is covered if:
#
#     lower boundary <= actual value <= upper boundary

inside = (
    (res["y"] >= res["lo"])
    & (res["y"] <= res["hi"])
)

# Convert the daytime mask into a NumPy array for positional indexing.

d = day.values

# Calculate the empirical coverage over all test observations.

print(
    "coverage of the 90% interval, all hours:",
    inside.mean(),
)

# Calculate empirical coverage over daytime test observations only.

print(
    "coverage of the 90% interval, daytime  :",
    inside[d].mean(),
)

# Calculate the mean width of the predicted interval during daytime.
#
# Interval width = upper predicted quantile - lower predicted quantile.
#
# Smaller intervals are more informative, provided that coverage remains
# sufficiently close to the nominal 90% level.

print(
    "mean interval width, daytime           :",
    (res["hi"] - res["lo"])[d].mean(),
)


# =====================================================================
# 15. Monthly absolute prediction error
# =====================================================================

# Calculate the absolute difference between the observed capacity factor
# and the median prediction, restricted to daytime observations.

abs_err = (
    res["y"] - res["med"]
).abs()[d]

# Group the absolute errors by calendar month and calculate the mean.
#
# This reveals whether the median model performs differently during
# different parts of the year.

print(
    abs_err.groupby(
        abs_err.index.month
    ).mean().round(4)
)


# =====================================================================
# 16. Visualise prediction intervals for representative weeks
# =====================================================================

# Select one summer week and one winter week.
#
# The comparison illustrates how the model behaves under different
# seasonal radiation conditions.

fig, axs = plt.subplots(
    2,
    1,
    figsize=(11, 7),
)

for ax, (a_, b_) in zip(
    axs,
    [
        ("2018-06-18", "2018-06-24"),
        ("2018-12-10", "2018-12-16"),
    ],
):
    # Extract the observations within the selected date range.

    w = res.loc[a_:b_]

    # Shade the region between the predicted 5th and 95th percentiles.

    ax.fill_between(
        w.index,
        w["lo"],
        w["hi"],
        alpha=0.3,
        label="90% interval",
    )

    # Plot the predicted median and the observed capacity factor.

    ax.plot(
        w.index,
        w["med"],
        label="median prediction",
    )

    ax.plot(
        w.index,
        w["y"],
        "k",
        lw=1,
        label="actual",
    )

    ax.set_ylabel("capacity factor")
    ax.legend()

plt.tight_layout()

# Save the figure instead of displaying it.
# The resulting PNG can be included in the project documentation.

plt.savefig(
    "uncertainty.png",
    dpi=130,
)


# =====================================================================
# 17. Monthly relative error and interval coverage
# =====================================================================

# Select daytime observations from the prediction-results DataFrame.

dd = res[d].copy()

# Absolute error of the median prediction.

dd["abs_err"] = (
    dd["y"] - dd["med"]
).abs()

# Boolean indicator: did the observed value fall inside the interval?

dd["inside"] = (
    (dd["y"] >= dd["lo"])
    & (dd["y"] <= dd["hi"])
)

# Group observations by calendar month.

g = dd.groupby(
    dd.index.month
)

# Calculate two monthly diagnostics:
#
# rel_err:
#     Mean absolute error divided by mean actual capacity factor.
#     This is a relative error measure, expressed as a ratio.
#
# coverage:
#     Fraction of observations contained in the nominal 90% interval.

print(
    pd.DataFrame(
        {
            "rel_err": g["abs_err"].mean() / g["y"].mean(),
            "coverage": g["inside"].mean(),
        }
    ).round(3)
)

# Calculate the mean monthly residual.
#
# Residual = actual - predicted median.
#
# Negative values indicate average over-prediction.
# Positive values indicate average under-prediction.

dd["resid"] = dd["y"] - dd["med"]

print(
    dd.groupby(
        dd.index.month
    )["resid"].mean().round(4)
)


# =====================================================================
# 18. Yearly radiation-to-output relationship
# =====================================================================

# Fit a separate proportional model for each calendar year.
#
# This examines whether the fitted coefficient relating radiation
# to capacity factor changes over time.
#
# Only daytime observations are included.

for yr, g in df.groupby(df.index.year):

    # Exclude night-time and very low-radiation observations.

    g = g[g["rad_mean"] > 0.05]

    # Estimate the proportional coefficient for the current year.

    a_yr = (
        (g["cf"] * g["rad_mean"]).sum()
        / (g["rad_mean"] ** 2).sum()
    )

    # Report the year, coefficient, and number of observations.

    print(
        yr,
        round(a_yr, 4),
        len(g),
    )


# =====================================================================
# 19. Investigate yearly changes in generation and radiation
# =====================================================================

# Restrict the dataset to daytime observations.

dayall = df[df["rad_mean"] > 0.05]

# Calculate yearly means for:
#
# capacity_MW:
#     Mean installed solar capacity.
#
# generation_MW:
#     Mean actual solar generation.
#
# rad:
#     Mean measured global radiation.
#
# cf:
#     Mean solar capacity factor.
#
# These values provide descriptive context for changes in the
# radiation-to-output relationship.

print(
    dayall.groupby(
        dayall.index.year
    ).agg(
        capacity_MW=("DE_solar_capacity", "mean"),
        generation_MW=("DE_solar_generation_actual", "mean"),
        rad=("rad_mean", "mean"),
        cf=("cf", "mean"),
    ).round(3)
)


# =====================================================================
# 20. Test temporal drift using a frozen early-period model
# =====================================================================

# Fit a proportional model using only 2015 and 2016.
#
# The resulting coefficient is then kept fixed for the later years.
#
# This experiment investigates whether a model calibrated on an early
# period develops systematic prediction bias in subsequent years.

tr = df[df.index < "2017-01-01"]

a_tr = (
    (tr["cf"] * tr["rad_mean"]).sum()
    / (tr["rad_mean"] ** 2).sum()
)

# Evaluate the frozen model separately for 2017, 2018, and 2019.

for yr in (2017, 2018, 2019):

    # Select daytime observations from the current test year.

    te = df[
        (df.index.year == yr)
        & (df["rad_mean"] > 0.05)
    ]

    # Calculate residuals using the coefficient fitted on 2015-2016.

    r = te["cf"] - a_tr * te["rad_mean"]

    # Mean residual measures systematic bias.
    # RMSE measures the overall magnitude of prediction errors.

    print(
        yr,
        "mean residual:",
        round(r.mean(), 4),
        " RMSE:",
        round(np.sqrt((r ** 2).mean()), 4),
    )


# =====================================================================
# 21. Walk-forward evaluation with a two-year training window
# =====================================================================

# Evaluate whether the nonlinear model maintains its performance
# when it is repeatedly retrained on the two immediately preceding years.
#
# For each test year:
#     2017: train on 2015-2016
#     2018: train on 2016-2017
#     2019: train on 2017-2018
#
# This is a chronological evaluation: no future observations are used
# to train a model that predicts an earlier year.

rows = []

for yr in (2017, 2018, 2019):

    # Select the two preceding calendar years for training.

    tr = df[
        (df.index.year >= yr - 2)
        & (df.index.year < yr)
    ]

    # Select daytime observations in the current test year.

    te = df[
        (df.index.year == yr)
        & (df["rad_mean"] > 0.05)
    ]

    # Create and fit a fresh gradient-boosting model for this year.

    g = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        random_state=0,
    )

    g.fit(
        add_features(tr),
        tr["cf"],
    )

    # Calculate residuals on the current year's test observations.

    r = (
        te["cf"]
        - g.predict(add_features(te))
    )

    # Store the test year, mean residual, and RMSE.

    rows.append(
        (
            yr,
            round(r.mean(), 4),
            round(np.sqrt((r ** 2).mean()), 4),
        )
    )

# Convert the accumulated results into a readable table.

print(
    pd.DataFrame(
        rows,
        columns=[
            "test_year",
            "mean_resid",
            "rmse",
        ],
    )
)
