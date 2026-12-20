import unittest

import numpy as np
import pandas as pd

from solar_forecast.features import add_features, lin_features
from solar_forecast.models import fit_proportional, metrics


class FeatureTests(unittest.TestCase):
    def test_add_features(self):
        index = pd.DatetimeIndex(["2024-01-02 03:00:00"], tz="UTC")
        data = pd.DataFrame({"rad_mean": [0.8]}, index=index)

        result = add_features(data)

        self.assertEqual(list(result.columns), ["rad", "hour", "doy"])
        self.assertEqual(result.loc[index[0], "hour"], 3)
        self.assertEqual(result.loc[index[0], "doy"], 2)

    def test_linear_features_are_seasonally_interacted(self):
        features = pd.DataFrame(
            {"rad": [2.0], "doy": [0.0]},
            index=pd.date_range("2024-01-01", periods=1, freq="1h"),
        )

        result = lin_features(features)

        self.assertAlmostEqual(result.loc[result.index[0], "rad_cos"], 2.0)
        self.assertAlmostEqual(result.loc[result.index[0], "rad_sin"], 0.0)


class ModelTests(unittest.TestCase):
    def test_fit_proportional_uses_closed_form(self):
        data = pd.DataFrame({"rad_mean": [1.0, 2.0], "cf": [0.2, 0.4]})

        self.assertAlmostEqual(fit_proportional(data), 0.2)

    def test_metrics_residual_direction(self):
        actual = pd.Series([1.0, 3.0])

        result = metrics(actual, pd.Series([1.5, 2.5]))

        self.assertTrue(np.isfinite(result["rmse"]))
        self.assertAlmostEqual(result["mean_resid"], 0.0)


if __name__ == "__main__":
    unittest.main()
