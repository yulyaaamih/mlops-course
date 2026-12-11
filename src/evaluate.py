"""evaluate: оценка обученной модели на тестовых данных.

Запуск: python -m src.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from src.config import load_params, resolve
from src.logging_setup import setup_logging
from src.train import MODEL_PATH, compute_metrics, load_data, save_metrics, split_xy

log = setup_logging()

EVAL_METRICS_PATH = "reports/eval_metrics.json"
ROC_PATH = "reports/roc.json"
SEGMENT_MIN_SIZE = 200
TENURE_BINS = [0, 12, 48, float("inf")]
TENURE_LABELS = ["до 12 мес", "12-48 мес", "48 мес и больше"]


def predict(model: Pipeline, X: pd.DataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    proba = model.predict_proba(X)[:, 1]
    return proba, (proba >= threshold).astype(int)


def save_roc_curve(y_true: pd.Series, proba: np.ndarray, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, proba)
    step = max(1, len(fpr) // 200)
    points = [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step])]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(points, f)
    log.info("ROC-кривая сохранена в %s", path)


def is_quality_ok(metrics: dict[str, float], min_roc_auc: float) -> bool:
    if metrics["roc_auc"] < min_roc_auc:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], min_roc_auc)
        return False
    log.info("ROC-AUC %.4f не ниже порога %.4f", metrics["roc_auc"], min_roc_auc)
    return True


def is_segments_ok(X: pd.DataFrame, y: pd.Series, proba: np.ndarray, min_roc_auc: float) -> bool:
    splits = {
        "contract_type": X["contract_type"],
        "internet_service": X["internet_service"],
        "tenure": pd.cut(X["tenure_months"], bins=TENURE_BINS, labels=TENURE_LABELS, right=False),
    }
    proba = pd.Series(proba, index=y.index)
    ok = True
    for name, by in splits.items():
        for segment, idx in y.groupby(by, observed=True).groups.items():
            if len(idx) <= SEGMENT_MIN_SIZE or y[idx].nunique() < 2:
                continue
            auc = roc_auc_score(y[idx], proba[idx])
            if auc < min_roc_auc:
                log.error("ROC-AUC %.4f в сегменте %s=%s ниже порога %.4f", auc, name, segment, min_roc_auc)
                ok = False
    if ok:
        log.info(
            "ROC-AUC во всех сегментах больше %s строк не ниже порога %.4f", SEGMENT_MIN_SIZE, min_roc_auc
        )
    return ok


def main() -> None:
    params = load_params()
    cfg = params["evaluate"]

    # 1. Загрузка обученной модели (Pipeline вместе с препроцессором)
    model = joblib.load(resolve(MODEL_PATH))

    # 2. Загрузка test и разделение на признаки X и таргет y
    test_df = load_data(resolve(params["data"]["processed_dir"]) / "test.csv")
    X_test, y_test = split_xy(test_df, params)

    # 3. Предсказание на test с порогом из params.yaml
    proba, pred = predict(model, X_test, cfg["threshold"])

    # 4. Подсчёт метрик
    metrics = compute_metrics(y_test, proba, pred)
    log.info("метрики на test: %s", metrics)

    # 5. Сохранение метрик (до проверки порога: файл нужен, даже если порог не пройден)
    save_metrics(metrics, resolve(EVAL_METRICS_PATH))
    save_roc_curve(y_test, proba, resolve(ROC_PATH))

    # 6. Проверка порога качества: ниже min_roc_auc — выход с кодом 1
    quality_ok = is_quality_ok(metrics, cfg["min_roc_auc"])

    # 7. Проверка порога в сегментах: хотя бы один ниже min_roc_auc_segment — выход с кодом 1
    segments_ok = is_segments_ok(X_test, y_test, proba, cfg["min_roc_auc_segment"])

    if not (quality_ok and segments_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
