# Predicting German solar output from weather data, with prediction intervals

How well can hourly solar output in Germany be predicted from DWD radiation measurements, and how reliable are the prediction intervals?

![90% prediction intervals, one summer week and one winter week of 2018](results/uncertainty.png)

![Radiation-to-output ratio per year](results/drift.png)

## Main findings

- A gradient boosting model reaches a daytime RMSE of 0.0365 (R² 0.95) on unseen years, 21% lower than the simplest model.
- The 90% prediction intervals contain 89.1% of real daytime values, but coverage varies by season: 83-87% in June to August, 99% in December.
- The relationship between radiation and output **drifted**: a model fitted on 2015-2016 was unbiased on 2017 and over-predicted by 0.0081 (2018) and 0.0194 (2019) in capacity factor. The cause is not established here.
- Correcting a one-hour timestamp offset between the two sources reduced the error of the simplest model by about 30% before any modelling.

## Data

- **Open Power System Data**, time series package (15-minute file, converted to hourly): solar generation and installed capacity. https://data.open-power-system-data.org/time_series/
- **DWD** hourly global radiation from five stations (Arkona, Braunschweig, Chemnitz, Stuttgart-Schnarrenberg, Weihenstephan-Duernast), downloaded with the `wetterdienst` package and averaged.
- Target: capacity factor = generation / installed capacity.
- Period: 2015-01-01 to 2019-12-29 (OPSD capacity is missing afterwards), 43,672 usable hours.
- Split: train 2015-2017, test 2018-2019. Metrics use daytime hours only (mean radiation above 0.05 MJ/m² per hour): 8,539 test hours.

## Method

1. Align the two sources in time. DWD hourly sums are stamped at the end of the hour, OPSD at the start, so radiation is shifted by one hour (checked with a lag-correlation table).
2. Compare three models: output proportional to radiation, linear with a seasonal term, gradient boosting (features: radiation, hour, day of year).
3. 90% prediction intervals from quantile gradient boosting; coverage checked per month.
4. Drift check: radiation-to-output ratio per year, and walk-forward retraining with a two-year window.

## Results

All numbers are from `results/summary.md`.

### Lag check (correlation of capacity factor with radiation shifted by k hours)

| lag (h) | corr |
|--------:|-----:|
| -3 | 0.6265 |
| -2 | 0.7987 |
| -1 | 0.9232 |
| 0 | 0.9798 |
| 1 | 0.9575 |
| 2 | 0.8608 |
| 3 | 0.7068 |

The maximum is at lag 0 after the one-hour shift. Before the shift it was at lag -1.

### Models (test years 2018-2019, daytime hours)

| model | RMSE | R² | mean residual |
|:--|--:|--:|--:|
| proportional | 0.0461 | 0.9215 | -0.0134 |
| linear + season | 0.0412 | 0.9372 | -0.0181 |
| gradient boosting | 0.0365 | 0.9509 | -0.0138 |

A negative mean residual means the model predicts too much.

### 90% prediction interval (daytime)

Coverage 0.891, mean width 0.1106. In 2 test rows the lower bound lies above the upper bound.

### By month

| month | relative error | coverage | mean residual |
|--:|--:|--:|--:|
| 1 | 0.269 | 0.940 | 0.007 |
| 2 | 0.129 | 0.944 | 0.002 |
| 3 | 0.173 | 0.868 | -0.022 |
| 4 | 0.098 | 0.905 | -0.014 |
| 5 | 0.103 | 0.869 | -0.011 |
| 6 | 0.107 | 0.833 | -0.020 |
| 7 | 0.102 | 0.874 | -0.016 |
| 8 | 0.101 | 0.842 | -0.018 |
| 9 | 0.117 | 0.881 | -0.018 |
| 10 | 0.128 | 0.921 | -0.010 |
| 11 | 0.195 | 0.961 | -0.008 |
| 12 | 0.204 | 0.989 | -0.006 |

### Yearly drift

| year | output per radiation (a) | capacity (MW) | generation (MW) | radiation | bias of model fitted on 2015-2016 |
|--:|--:|--:|--:|--:|--:|
| 2015 | 0.2183 | 37861.4 | 8128.74 | 0.9735 | 0.0034 |
| 2016 | 0.2159 | 39087.5 | 8087.54 | 0.9511 | 0.0004 |
| 2017 | 0.2163 | 40856.2 | 8421.13 | 0.9459 | 0.0008 |
| 2018 | 0.2082 | 44395.2 | 9632.03 | 1.0377 | -0.0081 |
| 2019 | 0.1963 | 49553.3 | 9789.92 | 0.9988 | -0.0194 |

### Walk-forward retraining (gradient boosting, two-year window)

| test year | train years | RMSE | R² | mean residual |
|--:|:--|--:|--:|--:|
| 2017 | 2015-2016 | 0.0371 | 0.9500 | -0.0002 |
| 2018 | 2016-2017 | 0.0339 | 0.9609 | -0.0062 |
| 2019 | 2017-2018 | 0.0374 | 0.9428 | -0.0161 |

The walk-forward model and the 2015-2016 proportional model differ in both method and window, so the two bias series are not a strict comparison. In both, the bias grows year by year.

## Run it

```bash
pip install pandas numpy matplotlib scikit-learn wetterdienst tabulate
# put time_series_15min_singleindex.csv from OPSD next to solar_forecast.py
python3 solar_forecast.py
```

The first run downloads the DWD data and caches it in `dwd_radiation.csv`. Tables and figures are written to `results/`.

## Limitations

- Five stations cannot see cloud cover over all of Germany.
- One train/test split; the test years include the very sunny summer of 2018.
- The drift is documented, not explained. Candidate causes (how the capacity series is built, self-consumption, curtailment, heat) were not tested.
- Quantile models are trained separately, so a few rows can have a lower bound above the upper bound.
