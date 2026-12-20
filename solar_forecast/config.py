from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    root: Path
    opsd_file: Path
    dwd_cache: Path
    output_dir: Path
    station_ids: tuple[str, ...] = (
        "00183",
        "00662",
        "00853",
        "04928",
        "05404",
    )
    start: str = "2015-01-01"
    end: str = "2019-12-29"
    train_end: str = "2018-01-01"
    day_min_radiation: float = 0.05
    gbm_params: dict = field(
        default_factory=lambda: {
            "max_iter": 300,
            "learning_rate": 0.05,
            "random_state": 0,
        }
    )


def default_config(root: Path) -> ExperimentConfig:
    root = root.resolve()
    return ExperimentConfig(
        root=root,
        opsd_file=root / "time_series_15min_singleindex.csv",
        dwd_cache=root / "dwd_radiation.csv",
        output_dir=root / "results",
    )
