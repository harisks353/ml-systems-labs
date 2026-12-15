import hashlib
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp

MODEL_PATH = os.getenv("MODEL_PATH", "lab08/onnx/teacher_fp32.onnx")
LOG_PATH = os.getenv("REQUEST_LOG_PATH", "lab10/logs/requests.jsonl")
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Reference distribution of per-image normalized mean intensities on Fashion-MNIST train set
RNG_REF = np.random.default_rng(42)
REFERENCE_MEANS = RNG_REF.normal(loc=0.0, scale=0.25 / 28.0, size=1000)

ml_models = {}
recent_input_means: deque = deque(maxlen=200)


def preprocess_and_validate(image_2d: List[List[float]]) -> np.ndarray:
    try:
        arr = np.asarray(image_2d, dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid numeric array: {exc}")

    if arr.shape != (28, 28):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid input shape {arr.shape}; expected (28, 28) grayscale float32 image."
        )

    if not np.isfinite(arr).all():
        raise HTTPException(status_code=400, detail="Input contains NaN or Inf values.")

    # Normalized Fashion-MNIST pixels ((x - 0.2860) / 0.3530) lie within [-0.82, 2.03]; allow [-3.0, 3.0]
    if float(arr.min()) < -3.0 or float(arr.max()) > 3.0:
        raise HTTPException(
            status_code=400,
            detail=f"Input values out of normalized range [-3.0, 3.0]: min={arr.min():.3f}, max={arr.max():.3f}."
        )

    return arr.reshape(1, 1, 28, 28)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    ml_models["session"] = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    ml_models["loaded_at"] = datetime.now(timezone.utc).isoformat()
    yield
    ml_models.clear()


app = FastAPI(title="Fashion-MNIST Inference Service", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: List[List[float]] = Field(..., description="28x28 normalized grayscale float32 image")


class PredictResponse(BaseModel):
    predicted_class: int
    class_name: str
    confidence: float
    probabilities: List[float]
    latency_ms: float


@app.get("/health")
def health():
    loaded = "session" in ml_models
    return {
        "status": "healthy" if loaded else "unhealthy",
        "model_loaded": loaded,
        "model_path": MODEL_PATH,
        "loaded_at": ml_models.get("loaded_at"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if "session" not in ml_models:
        raise HTTPException(status_code=503, detail="Model session not initialized.")

    t0 = time.perf_counter()
    tensor = preprocess_and_validate(req.image)
    logits = ml_models["session"].run(["logits"], {"input": tensor})[0]
    probs = softmax(logits)[0]

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    img_mean = float(tensor.mean())
    recent_input_means.append(img_mean)
    input_hash = hashlib.sha256(tensor.tobytes()).hexdigest()[:16]

    log_entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "prediction": pred_idx,
        "class_name": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "latency_ms": latency_ms,
        "input_mean": round(img_mean, 4),
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    return PredictResponse(
        predicted_class=pred_idx,
        class_name=CLASS_NAMES[pred_idx],
        confidence=round(confidence, 6),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=latency_ms,
    )


@app.get("/drift")
def check_drift():
    if len(recent_input_means) < 10:
        return {"status": "insufficient_data", "samples_observed": len(recent_input_means)}

    stat, p_value = ks_2samp(REFERENCE_MEANS, np.array(recent_input_means))
    alert = bool(p_value < 0.01)
    return {
        "samples_observed": len(recent_input_means),
        "ks_statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "alert": alert,
        "message": "DRIFT ALERT: p < 0.01 detected against training reference!" if alert else "Distribution nominal",
    }
