from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from pathlib import Path
import json
import time

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, ConfigDict

from mlops.monitoring import monitor
from guardrails.input_guard import check_input
from guardrails.output_guard import protect_output
from app.rag_answer import answer_with_details
# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "predictions.jsonl"


# --------------------------------------------------
# 2. LOAD TRAINED MODELS
# --------------------------------------------------

eta_model = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
cancel_model = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")

with open(MODELS_DIR / "cancel_threshold.json", "r") as file:
    threshold_config = json.load(file)

CANCEL_THRESHOLD = float(threshold_config["threshold"])

MODEL_VERSION = "1.0.0"


# --------------------------------------------------
# 3. PREDICTION LOGGING
# --------------------------------------------------

def log_prediction(endpoint, prediction, confidence, latency_ms):

    log_entry = {
        "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
        "model_version": MODEL_VERSION,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 2)
    }

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(log_entry) + "\n")


# --------------------------------------------------
# 4. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Zomato Order Intelligence Platform",
    description=(
        "API for delivery-time prediction, cancellation-risk "
        "prediction and customer support."
    ),
    version=MODEL_VERSION
)


# --------------------------------------------------
# 5. BASIC ENDPOINTS
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to Zomato Order Intelligence Platform",
        "version": MODEL_VERSION
    }


@app.get("/health")
def health():

    return {"status": "ok"}


@app.get("/info")
def info():

    return {
        "model_version": MODEL_VERSION,
        "models": {
            "eta": {
                "name": "ElasticNet",
                "version": MODEL_VERSION,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES
            },
            "cancel_risk": {
                "name": "XGBoost",
                "version": MODEL_VERSION,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES
            }
        },
        "cancel_threshold": CANCEL_THRESHOLD
    }

# --------------------------------------------------
# 6. PREDICTION REQUEST VALIDATION
# --------------------------------------------------


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    order_id: int = Field(ge=0)
    customer_id: int = Field(ge=0)
    restaurant_id: int = Field(ge=0)
    order_ts: str
    city: str

    items: int = Field(ge=1)

    order_value_inr: float = Field(ge=0)
    distance_km: float | None = Field(default=None, ge=0)
    prep_time_min: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)

    weather: str | None = None
    payment_mode: str

    promo_used: int = Field(ge=0, le=1)
    is_value_outlier: int = Field(ge=0, le=1)

    @field_validator("weather")
    @classmethod
    def validate_weather(cls, value):
        if value is not None and value not in {"clear", "rain", "heavy_rain"}:
            raise ValueError(
                "Weather must be clear, rain, or heavy_rain"
            )
        return value

# --------------------------------------------------
# SUPPORT REQUEST VALIDATION
# --------------------------------------------------

class SupportRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )
# --------------------------------------------------
# 6.1 PREPARE INPUT FOR TRAINED PIPELINES
# --------------------------------------------------

def prepare_model_input(request):

    input_df = pd.DataFrame([request.model_dump()])

    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier"
    ]

    for column in numeric_columns:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="coerce"
        )

    return input_df
# --------------------------------------------------
# 7. ETA PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict/eta")
def predict_eta(request: PredictionRequest):

    start_time = time.perf_counter()

    input_df = prepare_model_input(request)

    prediction = eta_model.predict(input_df)[0]

    latency_ms = (time.perf_counter() - start_time) * 1000

    log_prediction(
        endpoint="/predict/eta",
        prediction=round(float(prediction), 2),
        confidence=None,
        latency_ms=latency_ms
    )

    monitor.record_prediction(
        endpoint="/predict/eta",
        latency_ms=latency_ms
    )

    return {
        "eta_minutes": float(prediction),
        "model_version": MODEL_VERSION,
        "latency_ms": round(latency_ms, 2)
    }


# --------------------------------------------------
# 8. CANCELLATION-RISK PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: PredictionRequest):

    start_time = time.perf_counter()

    input_df = prepare_model_input(request)

    probability = cancel_model.predict_proba(input_df)[0][1]

    flag = int(probability >= CANCEL_THRESHOLD)

    latency_ms = (time.perf_counter() - start_time) * 1000

    log_prediction(
        endpoint="/predict/cancel-risk",
        prediction=flag,
        confidence=float(max(probability, 1 - probability)),
        latency_ms=latency_ms
    )

    monitor.record_prediction(
        endpoint="/predict/cancel-risk",
        latency_ms=latency_ms,
        flag=flag
    )

    return {
        "cancel_probability": float(probability),
        "flag": flag,
        "threshold": CANCEL_THRESHOLD,
        "model_version": MODEL_VERSION,
        "latency_ms": round(latency_ms, 2)
    }
@app.get("/monitoring/metrics")
def monitoring_metrics():

    metrics = monitor.get_metrics()

    latencies = metrics["latencies_ms"]

    if latencies:
        metrics["latency_p50_ms"] = round(
            float(pd.Series(latencies).quantile(0.50)), 2
        )
        metrics["latency_p95_ms"] = round(
            float(pd.Series(latencies).quantile(0.95)), 2
        )
        metrics["latency_p99_ms"] = round(
            float(pd.Series(latencies).quantile(0.99)), 2
        )
    else:
        metrics["latency_p50_ms"] = 0
        metrics["latency_p95_ms"] = 0
        metrics["latency_p99_ms"] = 0

    metrics.pop("latencies_ms", None)

    return metrics
# --------------------------------------------------
# 10. CUSTOMER SUPPORT ENDPOINT
# --------------------------------------------------

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    # 1. Input guard
    guard_result = check_input(question)

    if guard_result["combined"] == "BLOCK":
        return {
            "status": "blocked",
            "answer": "Your question could not be processed.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": guard_result,
                "threshold_guard": {
                    "decision": "NOT_RUN",
                    "reason": "Input blocked"
                }
            }
        }

    # 2. Retrieval and threshold guard
    try:
        rag_result = answer_with_details(question)

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Support retrieval is currently unavailable."
        )

    # 3. Output guard
    safe_response = protect_output(rag_result["answer"])

    return {
        "status": "success",
        "answer": safe_response,
        "refused": rag_result["refused"],
        "sources": rag_result["sources"],
        "guardrail_decisions": {
            "input_guard": guard_result,
            "threshold_guard": rag_result["threshold_guard"],
            "output_guard": "APPLIED"
        }
    }
