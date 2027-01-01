# Forecasting evidence and chronological baseline

Run with Python 3.9+ (standard library only):

    python evaluation/chronological_baselines.py --out baseline_results.json
    python -m unittest discover -s evaluation -v

The committed raw CSV contains 1,080 rows: 90 days (2023-01-01 to 2023-03-31), four regions, three resource types (VM, Storage, Container). Aggregate to one row per region/day using mean CPU, sum storage and sum active users. Fix the chronological split at 72 train days and 18 test days per region. Forecast one day ahead using previous-day observation, trailing seven-day mean or fixed training mean. Earlier realized test observations may be used for later one-day-ahead forecasts, never the current or future target. This is not a fixed-origin 18-day forecast. There are 216 prediction rows (12 region/metric series x 18 test dates). The outcome includes per-series RMSE, MAE and MAPE with explicit nonzero count, plus raw predictions and a source SHA-256.

Observed Southeast Asia CPU baseline:
| Method | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| Previous day | 11.196 | 10.074 | 14.465% |
| Trailing seven-day mean | 7.978 | 6.598 | 9.411% |
| Fixed training mean | 7.740 | 6.207 | 9.160% |

All three evaluator tests passed on 2027-01-01. This establishes a reproducible independent baseline; it does **not** validate the trained ARIMA, XGBoost or LSTM models.

## Historical figures vs reproducible evidence

The committed historical training report at backend automated reports/intelligent_training_report/intelligent_training_report_20251009_152216.json records the Southeast Asia CPU LSTM result: RMSE 6.892707, MAE 5.636522 and MAPE 7.929135%. This is a saved prior experiment, not a freshly rerun independent test. The README's 84.7% prediction accuracy is not accompanied by a verified calculation of that exact number. Calling regression MAPE-derived complement "classification accuracy" is incorrect; report RMSE/MAE/MAPE instead.

Before claiming generalization, correct the existing training protocol:
- XGBoost currently builds a rolling target mean including the current target; shift before rolling. Do not use same-day covariates unless available at prediction time.
- LSTM fits MinMaxScaler on the whole series prior to splitting; fit on training data only.
- The original pipeline compares hyperparameters on the same last-20% slice and selects the model with that score. Use separate validation and final holdout or nested rolling-origin validation.
- Align forecast horizon, observation availability, metric aggregation and date boundaries across models. Save per-example predictions and dataset/model fingerprints.

The historical metrics and the fresh baseline results should not be directly compared as proof of model improvement: the training/evaluation protocols differ. No original model or code path was changed by this evaluation.
