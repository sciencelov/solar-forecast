import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .config import ExperimentConfig
from .features import add_features, lin_features


def fit_proportional(data: pd.DataFrame) -> float:
    return (
        (data["cf"] * data["rad_mean"]).sum()
        / (data["rad_mean"] ** 2).sum()
    )


def metrics(actual: pd.Series, predicted) -> dict:
    residual = actual - predicted
    return {
        "rmse": float(np.sqrt((residual**2).mean())),
        "r2": float(
            1
            - (residual**2).sum()
            / ((actual - actual.mean()) ** 2).sum()
        ),
        "mean_resid": float(residual.mean()),
    }


def lag_check(data: pd.DataFrame) -> pd.DataFrame:
    full = data.asfreq("1h")
    return pd.DataFrame(
        {
            "lag_h": range(-3, 4),
            "corr": [
                full["cf"].corr(full["rad_mean"].shift(lag))
                for lag in range(-3, 4)
            ],
        }
    )


def compare_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:
    day = test["rad_mean"] > config.day_min_radiation
    actual = test.loc[day, "cf"]
    train_features = add_features(train)
    test_features = add_features(test)[day]

    proportional = fit_proportional(train)
    predictions = {
        "proportional": proportional * test.loc[day, "rad_mean"],
    }

    linear = LinearRegression().fit(
        lin_features(train_features),
        train["cf"],
    )
    predictions["linear + season"] = linear.predict(
        lin_features(test_features)
    )

    gbm = HistGradientBoostingRegressor(
        **config.gbm_params
    ).fit(train_features, train["cf"])
    predictions["gradient boosting"] = gbm.predict(test_features)

    result = pd.DataFrame(
        {
            name: metrics(actual, prediction)
            for name, prediction in predictions.items()
        }
    ).T
    result["n_hours"] = len(actual)
    return result


def quantile_intervals(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:
    train_features = add_features(train)
    test_features = add_features(test)
    predictions = {}

    for quantile in (0.05, 0.5, 0.95):
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            **config.gbm_params,
        )
        predictions[quantile] = model.fit(
            train_features,
            train["cf"],
        ).predict(test_features)

    return pd.DataFrame(
        {
            "y": test["cf"].values,
            "lo": np.clip(predictions[0.05], 0, None),
            "med": predictions[0.5],
            "hi": predictions[0.95],
        },
        index=test.index,
    )


def monthly_table(
    results: pd.DataFrame,
    daytime: pd.Series,
) -> pd.DataFrame:
    data = results[daytime.values].copy()
    data["abs_err"] = (data["y"] - data["med"]).abs()
    data["inside"] = (
        (data["y"] >= data["lo"])
        & (data["y"] <= data["hi"])
    )
    data["resid"] = data["y"] - data["med"]
    grouped = data.groupby(data.index.month.rename("month"))

    return pd.DataFrame(
        {
            "rel_err": (
                grouped["abs_err"].mean()
                / grouped["y"].mean()
            ),
            "coverage": grouped["inside"].mean(),
            "mean_resid": grouped["resid"].mean(),
        }
    )


def yearly_drift(
    data: pd.DataFrame,
    config: ExperimentConfig | None = None,
) -> pd.DataFrame:
    first = data[
        data.index.year
        <= data.index.year.min() + 1
    ]
    first_coefficient = fit_proportional(first)
    rows = []

    for year, group in data.groupby(data.index.year):
        threshold = (
            config.day_min_radiation
            if config is not None
            else 0.05
        )
        daytime = group[group["rad_mean"] > threshold]
        residual = (
            daytime["cf"]
            - first_coefficient * daytime["rad_mean"]
        )
        rows.append(
            {
                "year": year,
                "a_ratio": fit_proportional(daytime),
                "capacity_MW": (
                    daytime["DE_solar_capacity"].mean()
                ),
                "generation_MW": (
                    daytime["DE_solar_generation_actual"].mean()
                ),
                "radiation": daytime["rad_mean"].mean(),
                "frozen_model_resid": residual.mean(),
            }
        )

    return pd.DataFrame(rows).set_index("year")


def walk_forward(
    data: pd.DataFrame,
    config: ExperimentConfig,
    window: int = 2,
) -> pd.DataFrame:
    rows = []

    for year in range(
        data.index.year.min() + window,
        data.index.year.max() + 1,
    ):
        train = data[
            (data.index.year >= year - window)
            & (data.index.year < year)
        ]
        test = data[
            (data.index.year == year)
            & (data["rad_mean"] > config.day_min_radiation)
        ]
        gbm = HistGradientBoostingRegressor(
            **config.gbm_params
        ).fit(add_features(train), train["cf"])
        model_metrics = metrics(
            test["cf"],
            gbm.predict(add_features(test)),
        )
        rows.append(
            {
                "test_year": year,
                "train_years": f"{year - window}-{year - 1}",
                **model_metrics,
            }
        )

    return pd.DataFrame(rows).set_index("test_year")


def alignment_effect(
    config: ExperimentConfig,
) -> pd.DataFrame:
    from .data import build_dataset

    rows = []
    for shift in (0, -1):
        data = build_dataset(config, shift)
        train = data[data.index < config.train_end]
        test = data[data.index >= config.train_end]
        coefficient = fit_proportional(train)
        rmse = float(
            np.sqrt(
                (
                    (test["cf"] - coefficient * test["rad_mean"])
                    ** 2
                ).mean()
            )
        )
        rows.append(
            {
                "radiation_shift_h": shift,
                "rmse_all_hours": rmse,
            }
        )

    result = pd.DataFrame(rows).set_index("radiation_shift_h")
    result["change_vs_no_shift"] = (
        result["rmse_all_hours"]
        / result.loc[0, "rmse_all_hours"]
        - 1
    )
    return result
