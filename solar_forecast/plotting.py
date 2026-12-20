import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def fig_scatter(data: pd.DataFrame, output_dir) -> None:
    axis = data.plot.scatter(
        x="rad_mean",
        y="cf",
        s=1,
        alpha=0.1,
        figsize=(6.4, 4.8),
    )
    axis.set(
        xlabel="mean global radiation [MJ/m² per hour]",
        ylabel="solar capacity factor",
    )
    plt.tight_layout()
    plt.savefig(output_dir / "scatter.png", dpi=130)
    plt.close()


def fig_weeks(results: pd.DataFrame, output_dir) -> None:
    weeks = [
        ("2018-06-18", "2018-06-24"),
        ("2018-12-10", "2018-12-16"),
    ]
    figure, axes = plt.subplots(2, 1, figsize=(11, 7))

    for axis, (start, end) in zip(axes, weeks):
        week = results.loc[start:end]
        axis.fill_between(
            week.index,
            week["lo"],
            week["hi"],
            alpha=0.3,
            label="90% interval",
        )
        axis.plot(week.index, week["med"], label="median prediction")
        axis.plot(week.index, week["y"], "k", lw=1, label="actual")
        axis.set_ylabel("capacity factor")
        axis.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "uncertainty.png", dpi=130)
    plt.close()


def fig_monthly(monthly: pd.DataFrame, output_dir) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(monthly.index, monthly["coverage"])
    axes[0].axhline(0.9, c="k", ls="--")
    axes[0].set(
        xlabel="month",
        ylabel="coverage of 90% interval",
        ylim=(0.7, 1.0),
    )

    axes[1].bar(monthly.index, monthly["mean_resid"])
    axes[1].axhline(0, c="k", lw=0.8)
    axes[1].set(
        xlabel="month",
        ylabel="mean residual (negative = over-prediction)",
    )

    plt.tight_layout()
    plt.savefig(output_dir / "monthly.png", dpi=130)
    plt.close()


def fig_drift(drift: pd.DataFrame, output_dir) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(drift.index, drift["a_ratio"], "o-")
    axis.set(
        xlabel="year",
        ylabel="output per radiation (a)",
        title="Radiation-to-output ratio",
    )
    plt.tight_layout()
    plt.savefig(output_dir / "drift.png", dpi=130)
    plt.close()
