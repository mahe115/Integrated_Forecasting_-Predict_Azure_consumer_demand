"""Independent leakage-safe one-day-ahead baseline for the committed Azure CSV.

This does not rerun the repository's historical ARIMA/LSTM/XGBoost models.
It establishes a reproducible reference for future model evaluation.
"""
import argparse
import csv
from collections import defaultdict
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
AGGREGATORS = {"usage_cpu": mean, "usage_storage": sum, "users_active": sum}
EXPECTED_TYPES = {"VM", "Storage", "Container"}

def load_daily(path):
    groups = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            day = date.fromisoformat(row["date"])
            region, resource = row["region"], row["resource_type"]
            key = (region, day)
            if resource in groups[key]:
                raise ValueError(f"Duplicate source row: {key} {resource}")
            values = {metric: float(row[metric]) for metric in AGGREGATORS}
            if not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError(f"Invalid source value: {key}")
            groups[key][resource] = values
    daily = defaultdict(list)
    for (region, day), resources in sorted(groups.items()):
        if resources.keys() != EXPECTED_TYPES:
            raise ValueError(f"Incomplete or unexpected resources: {region} {day}")
        daily[region].append((day, {metric: fn(r[metric] for r in resources.values())
                                  for metric, fn in AGGREGATORS.items()}))
    for region, rows in daily.items():
        if any(b[0] - a[0] != timedelta(days=1) for a, b in zip(rows, rows[1:])):
            raise ValueError(f"Non-contiguous days: {region}")
    return daily

def metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted series must have equal nonzero length")
    errors = [a - p for a, p in zip(actual, predicted)]
    nonzero = [abs(e / a) for a, e in zip(actual, errors) if a != 0]
    return {"n": len(actual), "rmse": math.sqrt(mean(e**2 for e in errors)),
            "mae": mean(abs(e) for e in errors),
            "mape_percent": 100 * mean(nonzero) if nonzero else None,
            "mape_nonzero_n": len(nonzero)}

def evaluate(path):
    daily = load_daily(path)
    series = []
    predictions = []
    for region, rows in sorted(daily.items()):
        cut = int(0.8 * len(rows))
        if cut < 7 or len(rows) - cut < 1:
            raise ValueError("Need at least seven training days and one test day")
        for metric in AGGREGATORS:
            y = [values[metric] for _, values in rows]
            train_mean = mean(y[:cut])
            actual, last, rolling, fixed = [], [], [], []
            for i in range(cut, len(y)):
                # Only days strictly preceding the predicted day are accessed.
                # Previous test observations are available in this one-step online protocol.
                pred = {"previous_day": y[i-1], "trailing_7_day_mean": mean(y[i-7:i]),
                        "training_mean": train_mean}
                actual.append(y[i]); last.append(pred["previous_day"])
                rolling.append(pred["trailing_7_day_mean"]); fixed.append(train_mean)
                predictions.append({"region":region, "metric":metric, "date":rows[i][0].isoformat(),
                                    "actual":y[i], **pred})
            series.append({"region": region, "metric": metric,
                           "train_days": cut, "test_days":len(actual),
                           "train_end":rows[cut-1][0].isoformat(), "test_start":rows[cut][0].isoformat(),
                           "test_end":rows[-1][0].isoformat(),
                           "scores": {name:metrics(actual, pred) for name,pred in
                                      [("previous_day",last), ("trailing_7_day_mean",rolling), ("training_mean",fixed)]}})
    return {"source": "data/raw/azure_usage.csv",
            "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "protocol": "80% chronological train, last 20% one-day-ahead holdout; prior observed test days available",
            "aggregation": {"usage_cpu": "mean", "usage_storage": "sum", "users_active": "sum"},
            "series":series,"predictions":predictions}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/raw/azure_usage.csv")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = evaluate(args.data)
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
