A solar forecast that stopped being right: predicting German PV output from weather data
Case study based on Open Power System Data and DWD radiation measurements, 2015–2019
Question
How well can hourly solar output in Germany be predicted from DWD radiation measurements, and how reliable are the prediction intervals?
Short answer. A gradient boosting model explains about 95% of the daytime variation in unseen years, and its 90% intervals contain 89% of real values. But the relationship between radiation and output changed during the period, so a model trained on earlier years over-predicted by about 6–7% in 2019, and the intervals were too narrow in summer. The cause of the drift is not established here.
Data
• Open Power System Data: hourly solar generation and installed capacity for Germany.
• DWD: hourly global radiation from five stations (north, middle, east, southwest, southeast), averaged.
• Target: capacity factor (generation divided by installed capacity), so that growth in installed capacity isn’t mistaken for weather.
• Period: 2015 to 2019 (43,672 usable hours). Train on 2015–2017, test on 2018–2019.
A timing error worth finding
The two sources stamp hours differently, so the radiation series was one hour out of step with the output. A lag check showed the best correlation at −1 hour (0.9798 instead of 0.9575 at 0). After shifting by one hour, the error of the simplest model fell from 0.0460 to 0.0322, about 30%, before any modelling.
Models
Evaluated on 8,539 daytime hours of the unseen years:
Model	RMSE	R²
Output proportional to radiation	0.0461	0.92
Linear, with seasonal effect	0.0412	0.94
Gradient boosting	0.0365	0.95
Each step helps (11% and 21% lower error than the baseline), but the gains are moderate. Five stations cannot see the cloud cover over a whole country, and that is probably what limits the model.
Prediction intervals
The 90% intervals (from quantile regression) contained 89.1% of real daytime values, close to the target. Averages can hide problems, though:
• Summer: coverage was too low (June 83%, August 84%, July 87%).
• Winter: intervals were too wide to be useful (December 99%).
• Bias: the model over-predicted in 10 of 12 months, most strongly from March to September.
The main finding: the relationship drifted
Output per unit of radiation, fitted year by year, was stable for three years and then fell:
Year	Output per radiation	Frozen-model bias
2015	0.2183	–
2016	0.2159	–
2017	0.2163	+0.0008
2018	0.2082	−0.0081
2019	0.1963	−0.0194
A model fitted on 2015–2016 was unbiased on 2017, so the method is sound, and then it over-predicted by more each year. In 2019 installed capacity grew by about 12% and radiation fell by about 4%, but generation rose by only 1.6%, so this is not simply the weather. Retraining on the two most recent years reduced the 2019 bias only slightly (−0.0194 to −0.0161, with a different model, so not a strict comparison), which means the drift outpaces a two-year retraining window.
What I don’t know. Candidate causes include how the capacity figure is built, more rooftop systems whose output is consumed on site, curtailment, and heat. I did not test any of them. The capacity data would be my first check.
Limitations
• Five stations are a crude proxy for national weather.
• One train/test split; the test period includes the unusually sunny summer of 2018.
• Quantile models are trained separately, and in 2 test rows the lower bound exceeds the upper bound.
• The drift is documented, not explained.
What this means in practice
A forecast model is only as good as the stability of the relationship it learned. Checking for drift, and reporting intervals that are tested rather than assumed, matters more than squeezing out a lower RMSE.
Code and results on GitHub: [add link]
