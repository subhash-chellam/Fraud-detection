from fastapi import FastAPI, BackgroundTasks
import uuid
import joblib
import shap
import numpy as np
import mlflow.sklearn
import mlflow
import pandas as pd
import time
import logging

from src.ai.investigator import investigate
import concurrent.futures
from src.api.background import generate_and_store_explanation
from src.api.store import explanations_store
import src.features.transform as tf
from src.monitoring.drift import run_drift_check 
from prometheus_client import Counter, Histogram, start_http_server

# -------------------------------
# ✅ LOGGING SETUP
# -------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# -------------------------------
# ✅ PROMETHEUS METRICS
# -------------------------------
REQUEST_COUNT = Counter('api_requests_total', 'Total API Requests')
PREDICTION_COUNT = Counter('predictions_total', 'Total Predictions')
FRAUD_COUNT = Counter('fraud_predictions_total', 'Fraud Predictions')
DRIFT_COUNT = Counter('drift_detected_total', 'Drift detected events')
REQUEST_LATENCY = Histogram('request_latency_seconds', 'API Latency')

drift_buffer = []

app = FastAPI()

# -------------------------------
# ✅ START METRICS SERVER (SAFE)
# -------------------------------
try:
    start_http_server(8002)
    print("📊 Prometheus metrics running on port 8002")
except Exception as e:
    print(f"⚠️ Metrics server already running: {e}")

# -------------------------------
# ✅ Load BEST model from MLflow (SAFE FALLBACK)
# -------------------------------
mlflow.set_tracking_uri("http://localhost:5001")

try:
    print("🚀 Trying to load model from MLflow...")
    model = mlflow.sklearn.load_model("models:/fraud-model/Production")
    print("✅ Loaded model from MLflow")
except Exception as e:
    print(f"⚠️ MLflow load failed: {e}")
    print("🔁 Falling back to local model.pkl")

    artifact = joblib.load("model.pkl")
    model = artifact["model"]

# -------------------------------
# ✅ SHAP explainer (SAFE INIT)
# -------------------------------
try:
    explainer = shap.Explainer(model)
    print("✅ SHAP explainer initialized")
except Exception as e:
    print(f"⚠️ SHAP initialization failed: {e}")
    explainer = None

# -------------------------------
# ✅ Load features & encoders
# -------------------------------
artifact = joblib.load("model.pkl")
features = artifact["features"]
encoders = artifact["encoders"]

# -------------------------------
# Predict API
# -------------------------------
@app.post("/predict")
def predict(txn: dict):

    start_time = time.time()
    REQUEST_COUNT.inc()

    features_vector = tf.transform(txn, encoders, features)

    probs = model.predict_proba([features_vector])[0]
    score = probs[1] if len(probs) > 1 else 0.0

    PREDICTION_COUNT.inc()

    decision = "APPROVE"
    if score > 0.6:
        decision = "BLOCK"
        FRAUD_COUNT.inc()

    latency = time.time() - start_time
    REQUEST_LATENCY.observe(latency)

    logger.info(f"Prediction | Score: {score:.4f} | Decision: {decision} | Latency: {latency:.4f}s")

    return {
        "risk_score": float(score),
        "decision": decision
    }

# -------------------------------
# Analyze API (with SHAP + DRIFT + METRICS)
# -------------------------------
@app.post("/analyze")
def analyze(txn: dict, background_tasks: BackgroundTasks):

    start_time = time.time()
    REQUEST_COUNT.inc()

    txn_id = str(uuid.uuid4())

    features_vector = tf.transform(txn, encoders, features)
    print("🔥 USING TRANSFORM FROM:", tf.__file__)

    probs = model.predict_proba([features_vector])[0]
    score = probs[1] if len(probs) > 1 else 0.0

    PREDICTION_COUNT.inc()

    # -------------------------------
    # ✅ DRIFT DETECTION (BUFFERED + METRIC)
    # -------------------------------
    try:
        drift_buffer.append(features_vector)

        if len(drift_buffer) >= 20:
            logger.info("🚨 Running drift detection on batch")

            drift_df = pd.DataFrame(drift_buffer, columns=features)

            run_drift_check(drift_df)

            DRIFT_COUNT.inc()

            drift_buffer.clear()

    except Exception as e:
        print("Drift check failed:", e)

    decision = "APPROVE"
    explanation = "Low risk transaction"

    # -------------------------------
    # ✅ HYBRID EXPLAINABILITY
    # -------------------------------
    top_features = []

    try:
        if explainer:
            try:
                shap_values = explainer([features_vector])

                if hasattr(shap_values, "values"):
                    shap_output = shap_values.values[0]
                    shap_output = np.array(shap_output).reshape(-1)

                    if len(shap_output) == len(features):
                        feature_impact = dict(zip(features, shap_output))

                        top_features = sorted(
                            feature_impact.items(),
                            key=lambda x: abs(x[1]),
                            reverse=True
                        )[:3]

            except Exception as e:
                print("⚠️ SHAP failed → using fallback:", e)

        # ✅ FALLBACK (ALWAYS SAFE)
        if not top_features:
            print("🔁 Using model feature importance fallback")

            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_

                feature_impact = dict(zip(features, importances))

                top_features = sorted(
                    feature_impact.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True
                )[:3]

    except Exception as e:
        print("Explainability error:", e)
        top_features = []

    # -------------------------------
    # Decision logic
    # -------------------------------
    if score > 0.8:
        decision = "BLOCK"
        FRAUD_COUNT.inc()

        background_tasks.add_task(
            generate_and_store_explanation,
            txn_id,
            txn,
            score
        )

        explanation = "High risk - investigation in progress"

    latency = time.time() - start_time
    REQUEST_LATENCY.observe(latency)

    logger.info(f"Analyze | Score: {score:.4f} | Decision: {decision} | Latency: {latency:.4f}s")

    return {
        "txn_id": txn_id,
        "risk_score": float(score),
        "decision": decision,
        "explanation": explanation,
        "top_risk_factors": top_features
    }

# -------------------------------
# LLM investigation
# -------------------------------
def run_investigation(txn, score, timeout=3):
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(investigate, txn, score)
        try:
            return future.result(timeout=timeout)
        except:
            return "Investigation timed out. Flagged for review."
        
# -------------------------------
# Get explanation
# -------------------------------
@app.get("/explanation/{txn_id}")
def get_explanation(txn_id: str):

    explanation = explanations_store.get(txn_id)

    if not explanation:
        return {"status": "PENDING"}

    return {
        "status": "COMPLETED",
        "explanation": explanation
    }