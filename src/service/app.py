import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.config import feature_columns, load_params
from src.logging_setup import request_id_var, setup_logging
from src.service.model_loader import ModelHolder, holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Customer,
    Explanation,
    FeatureContribution,
    HealthResponse,
    Prediction,
)

log = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель грузится ОДИН раз на старте. Если грузить в обработчике,
    # каждый запрос будет идти секундами.
    try:
        holder.load()
        MODEL_LOADED.set(1)
    except Exception as exc:
        MODEL_LOADED.set(0)
        log.error("не удалось загрузить модель: %s", exc)
    yield


app = FastAPI(
    title="Churn Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)


REQUESTS = Counter("prediction_requests_total", "Число запросов предсказания", ["endpoint", "status"])
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.5),
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение предсказанных вероятностей",
    buckets=[i / 10 for i in range(11)],
)
MODEL_LOADED = Gauge("model_loaded", "1 — модель загружена, 0 — нет")

UNLOGGED_PATHS = {"/metrics"}


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    start = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    token = request_id_var.set(request_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        if request.url.path not in UNLOGGED_PATHS:
            log.info(
                "%s %s -> %s за %.1f мс",
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - start) * 1000,
            )
        return response
    except Exception:
        log.exception(
            "%s %s -> 500 за %.1f мс", request.method, request.url.path, (time.perf_counter() - start) * 1000
        )
        raise
    finally:
        request_id_var.reset(token)


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Жив ли процесс и загружена ли модель."""
    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
        app_version=app.version,
    )


@app.post("/reload", response_model=HealthResponse, tags=["service"])
def reload() -> HealthResponse:
    fresh = ModelHolder()
    try:
        fresh.load()
        MODEL_LOADED.set(1)
    except Exception as exc:
        log.error("не удалось перезагрузить модель, работает прежняя %s: %s", holder.version, exc)
        raise HTTPException(status_code=500, detail=f"Не удалось перезагрузить модель: {exc}") from exc

    previous = holder.version
    holder.model, holder.version, holder.input_columns = fresh.model, fresh.version, fresh.input_columns
    log.info("модель перезагружена: %s заменена на %s", previous, holder.version)
    return health()


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(request: BatchRequest) -> BatchPrediction:
    start = time.perf_counter()
    try:
        params = load_params()
        threshold = params["evaluate"]["threshold"]
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        df = pd.DataFrame([c.model_dump() for c in request.items])[feature_columns(params)]
        probas = holder.model.predict_proba(df)[:, 1]
        predictions = [
            Prediction(
                churn_probability=round(float(p), 6),
                churn=int(p >= threshold),
                threshold=threshold,
                model_version=holder.version,
            )
            for p in probas
        ]
        REQUESTS.labels("predict_batch", "ok").inc()
        return BatchPrediction(predictions=predictions, count=len(predictions))
    except HTTPException:
        REQUESTS.labels("predict_batch", "error").inc()
        raise
    finally:
        LATENCY.labels("predict_batch").observe(time.perf_counter() - start)


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    params = load_params()
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    df = pd.DataFrame([customer.model_dump()])[feature_columns(params)]
    preprocessor = holder.model.named_steps["preprocessor"]
    model = holder.model.named_steps["model"]
    names = [n.split("__", 1)[1] for n in preprocessor.get_feature_names_out()]

    if hasattr(model, "coef_"):
        row = preprocessor.transform(df)
        row = row.toarray() if hasattr(row, "toarray") else row
        values = row[0] * model.coef_[0]
        method = "linear_contribution"
    else:
        values = model.feature_importances_
        method = "global_importance"

    top = np.argsort(-np.abs(values))[:5]
    return Explanation(
        churn_probability=round(float(holder.model.predict_proba(df)[0, 1]), 6),
        method=method,
        top_features=[
            FeatureContribution(feature=names[i], contribution=round(float(values[i]), 6)) for i in top
        ],
        model_version=holder.version,
    )


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:

    start = time.perf_counter()

    try:
        params = load_params()
        threshold = params["evaluate"]["threshold"]

        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        df = pd.DataFrame([customer.model_dump()])[feature_columns(params)]
        proba = float(holder.model.predict_proba(df)[0, 1])

        PROBA.observe(proba)
        REQUESTS.labels("predict", "ok").inc()

        return Prediction(
            churn_probability=round(proba, 6),
            churn=int(proba >= threshold),
            threshold=threshold,
            model_version=holder.version,
        )
    except HTTPException:
        REQUESTS.labels("predict", "error").inc()
        raise
    finally:
        LATENCY.labels("predict").observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
