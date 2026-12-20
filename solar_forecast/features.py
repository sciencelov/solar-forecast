import numpy as np
import pandas as pd


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rad": data["rad_mean"],
            "hour": data.index.hour,
            "doy": data.index.day_of_year,
        },
        index=data.index,
    )


def lin_features(features: pd.DataFrame) -> pd.DataFrame:
    angle = 2 * np.pi * features["doy"] / 365.25
    return pd.DataFrame(
        {
            "rad": features["rad"],
            "rad_cos": features["rad"] * np.cos(angle),
            "rad_sin": features["rad"] * np.sin(angle),
        },
        index=features.index,
    )
