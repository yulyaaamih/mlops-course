import argparse
import json

import pandas as pd

from src.config import TARGET, feature_columns, load_params


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list):
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    presets = [DataDriftPreset()]
    if TARGET in reference.columns and TARGET in current.columns:
        presets.append(TargetDriftPreset())

    keep = [c for c in columns + [TARGET] if c in reference.columns and c in current.columns]
    report = Report(metrics=presets)
    report.run(reference_data=reference[keep], current_data=current[keep])
    return report


def summarize(report) -> dict:
    metrics = report.as_dict()["metrics"]
    result = metrics[0]["result"]
    by_column = next(
        (m["result"]["drift_by_columns"] for m in metrics if "drift_by_columns" in m["result"]),
        {},
    )
    return {
        "dataset_drift": bool(result.get("dataset_drift", False)),
        "share_of_drifted_columns": float(result.get("share_of_drifted_columns", 0.0)),
        "n_drifted_columns": int(result.get("number_of_drifted_columns", 0)),
        "drifted_columns": sorted(n for n, i in by_column.items() if i.get("drift_detected")),
    }


def save_report(report):
    report.save_html("reports/drift.html")  # для человека: посмотреть, разобраться

    summary = summarize(report)  # для автоматики: принять решение
    with open("reports/drift.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="data/raw/fresh.csv")
    args = parser.parse_args()

    params = load_params()

    ref = pd.read_csv("data/processed/train.csv")
    cur = pd.read_csv(args.current)

    report = build_report(ref, cur, feature_columns(params))

    save_report(report)
