from pathlib import Path

import pandas as pd

from .config import ExperimentConfig, default_config
from .data import build_dataset
from .models import (
    alignment_effect,
    compare_models,
    lag_check,
    monthly_table,
    quantile_intervals,
    walk_forward,
    yearly_drift,
)
from .plotting import (
    fig_drift,
    fig_monthly,
    fig_scatter,
    fig_weeks,
)


def build_summary(
    config: ExperimentConfig,
    lag: pd.DataFrame,
    models: pd.DataFrame,
    coverage: float,
    width: float,
    crossings: int,
    monthly: pd.DataFrame,
    drift: pd.DataFrame,
    walk: pd.DataFrame,
    alignment: pd.DataFrame,
) -> str:
    return (
        "# Results\n\n"
        f"Train: before {config.train_end}; test: from {config.train_end}. "
        "Metrics on daytime hours only.\n\n"
        "## Effect of the one-hour shift "
        "(proportional model, all test hours)\n\n"
        + alignment.round(4).to_markdown()
        + "\n\n"
        "## Lag check (should peak at 0)\n\n"
        + lag.round(4).to_markdown(index=False)
        + "\n\n"
        "## Models\n\n"
        + models.round(4).to_markdown()
        + "\n\n"
        "## 90% interval (daytime)\n\n"
        f"coverage = {coverage:.3f}, mean width = {width:.4f}, "
        f"rows with lower bound above upper bound = {crossings}\n\n"
        "## By month\n\n"
        + monthly.round(3).to_markdown()
        + "\n\n"
        "## Yearly drift\n\n"
        + drift.round(4).to_markdown()
        + "\n\n"
        "## Walk-forward (2-year training window)\n\n"
        + walk.round(4).to_markdown()
        + "\n"
    )


def run(config: ExperimentConfig | None = None) -> str:
    if config is None:
        config = default_config(Path(__file__).resolve().parent.parent)

    config.output_dir.mkdir(exist_ok=True)
    data = build_dataset(config)
    train = data[data.index < config.train_end]
    test = data[data.index >= config.train_end]
    daytime_test = (
        test["rad_mean"] > config.day_min_radiation
    )

    print(
        f"{len(data)} hours, train {len(train)}, "
        f"test {len(test)} ({daytime_test.sum()} daytime)"
    )

    lag = lag_check(data)
    models = compare_models(train, test, config)
    intervals = quantile_intervals(train, test, config)

    inside = (
        (intervals["y"] >= intervals["lo"])
        & (intervals["y"] <= intervals["hi"])
    )
    coverage = float(inside[daytime_test.values].mean())
    width = float(
        (
            intervals["hi"] - intervals["lo"]
        )[daytime_test.values].mean()
    )
    crossings = int(
        (intervals["lo"] > intervals["hi"]).sum()
    )

    monthly = monthly_table(intervals, daytime_test)
    drift = yearly_drift(data, config)
    walk = walk_forward(data, config)
    alignment = alignment_effect(config)

    lag.to_csv(config.output_dir / "lag_check.csv", index=False)
    models.to_csv(config.output_dir / "models.csv")
    monthly.to_csv(config.output_dir / "monthly.csv")
    drift.to_csv(config.output_dir / "drift.csv")
    walk.to_csv(config.output_dir / "walk_forward.csv")
    alignment.to_csv(
        config.output_dir / "alignment_effect.csv"
    )

    fig_scatter(data, config.output_dir)
    fig_weeks(intervals, config.output_dir)
    fig_monthly(monthly, config.output_dir)
    fig_drift(drift, config.output_dir)

    summary = build_summary(
        config,
        lag,
        models,
        coverage,
        width,
        crossings,
        monthly,
        drift,
        walk,
        alignment,
    )
    (config.output_dir / "summary.md").write_text(summary)
    print(summary)
    return summary
