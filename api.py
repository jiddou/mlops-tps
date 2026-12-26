import logging
import time
import joblib
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field, FiniteFloat
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

app = FastAPI()
model = joblib.load("model.joblib")
requests = Counter("api_requests", "Requêtes HTTP", ["status"])
latency = Histogram("prediction_seconds", "Durée HTTP de /predict")
classes = Counter("predictions", "Classes prédites", ["label"])


class Input(BaseModel):
    features: list[FiniteFloat] = Field(min_length=30, max_length=30)


@app.middleware("http")
async def monitor(request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - start
        requests.labels(str(status)).inc()
        if request.url.path == "/predict":
            latency.observe(elapsed)
        logging.getLogger("uvicorn.error").info("%s %s %.4fs", request.url.path, status, elapsed)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(data: Input):
    probabilities = model.predict_proba([data.features])[0]
    index = int(probabilities.argmax())
    label = ["malignant", "benign"][index]
    classes.labels(label).inc()
    return {"prediction": index, "label": label, "probability": float(probabilities[index])}
