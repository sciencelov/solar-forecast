# Estimating German solar output from measured weather, with prediction intervals

How well does measured solar radiation explain hourly solar output in Germany, and how reliable are the prediction intervals?

**Scope.** The model uses the *measured* radiation of the same hour as input. It is therefore an estimate of output from observed weather (a "nowcast"), not a forecast. A real forecast would have to use predicted weather and would be less accurate than the numbers below.

![90% prediction intervals, one summer week and one winter week of 2018](results/uncertainty.png)

![Radiation-to-output ratio per year](results/drift.png)

## Main findings

- A gradient boosting model reaches a daytime RMSE of 0.0365 (R² 0.95) on unseen years, 21% lower than the simplest model.
- The 90% prediction intervals contain 89.1% of real daytime values, but coverage varies by season: 83-87% in June to August, 99% in December.
- The relationship between radiation and output **drifted**: a model fitted on 2015-2016 was unbiased on 2017 and over-predicted by 0.0081 (2018) and 0.0194 (2019) in capacity factor. The cause is not established here.
- The two data sources use different timestamp conventions. Shifting the radiation series by one hour reduced the error of the simplest model from 0.0460 to 0.0322 (-30%, all test hours).

## Data

- **Open Power System Data**, time series package (15-minute file, converted to hourly): solar generation and installed capacity.
- **DWD** hourly global radiation from five stations (Arkona, Braunschweig, Chemnitz, Stuttgart-Schnarrenberg, Weihenstephan-Duernast), downloaded with the `wetterdienst` package and averaged. Unit as returned by the package: about MJ/m² per hour.
- Target: capacity factor = generation / installed capacity.
- Period: 2015-01-01 to 2019-12-29 (OPSD capacity is missing afterwards), 43,672 usable hours.
- Split: train 2015-2017, test 2018-2019. Metrics use daytime hours only (mean radiation above 0.05 MJ/m² per hour): 8,539 test hours.

### Sources

- Open Power System Data. TODO_YEAR. Data Package Time series. Version TODO_VERSION. https://data.open-power-system-data.org/time_series/
- Deutscher Wetterdienst (DWD), Climate Data Center, hourly station observations (solar), accessed with the `wetterdienst` package.

## Method

1. **Align the two sources in time.** In the metadata of the `wetterdienst` package, hourly DWD solar values are stamped at the end of the hour, while OPSD stamps the start of the period. Without a one-hour shift the correlation peaks at lag -1 instead of 0 (lag table below), so radiation is shifted by one hour.
2. **Compare three models:** output proportional to radiation, linear with a seasonal term, gradient boosting (features: radiation, hour, day of year).
3. **90% prediction intervals** from quantile gradient boosting; coverage checked per month.
4. **Drift check:** radiation-to-output ratio per year, and walk-forward retraining with a two-year window.

## Results

All numbers are from `results/summary.md`.

### Effect of the one-hour shift (proportional model, all test hours)

| radiation shift | RMSE |
|:--|--:|
| none | 0.0460 |
| 1 hour | 0.0322 |

### Lag check (correlation of capacity factor with radiation shifted by k hours, after the one-hour shift)

| lag (h) | corr |
|--------:|-----:|
| -3 | 0.6265 |
| -2 | 0.7987 |
| -1 | 0.9232 |
| 0 | 0.9798 |
| 1 | 0.9575 |
| 2 | 0.8608 |
| 3 | 0.7068 |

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

The last column is a proportional model fitted on 2015-2016. For those two years it is an in-sample value and not a test.

| year | output per radiation (a) | capacity (MW) | generation (MW) | radiation | bias of the 2015-2016 model |
|--:|--:|--:|--:|--:|--:|
| 2015 | 0.2183 | 37861.4 | 8128.74 | 0.9735 | in-sample |
| 2016 | 0.2159 | 39087.5 | 8087.54 | 0.9511 | in-sample |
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
pip install -r requirements.txt
# put time_series_15min_singleindex.csv from OPSD next to solar_forecast.py
python3 solar_forecast.py
```

The implementation is split by responsibility:

- `solar_forecast/config.py` - experiment paths and parameters
- `solar_forecast/data.py` - OPSD/DWD loading and alignment
- `solar_forecast/features.py` - model input construction
- `solar_forecast/models.py` - fitting, diagnostics, and metrics
- `solar_forecast/plotting.py` - figure generation
- `solar_forecast/pipeline.py` - orchestration and report assembly

Run the focused unit tests with:

```bash
python3 -m unittest discover -s tests -v
```

The first run downloads the DWD data and caches it in `dwd_radiation.csv`. Tables and figures are written to `results/`. `requirements.txt` lists the package versions this was run with; the `wetterdienst` API has changed between versions.

## Limitations

- This is an estimate from measured weather, not a forecast (see Scope).
- Five stations cannot see cloud cover over all of Germany.
- One train/test split; the test years include the very sunny summer of 2018. Hourly values are strongly correlated within a day, so differences of a few percentage points in the monthly coverage are not statistically established.
- The drift is documented, not explained. Candidate causes (how the capacity series is built, self-consumption, curtailment, heat) were not tested.
- Quantile models are trained separately, so a few rows can have a lower bound above the upper bound.
