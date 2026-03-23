import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from datetime import datetime, timedelta
import random
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
import mlflow.pyfunc

# ✅ NEW (XGBoost)
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except:
    XGB_AVAILABLE = False

# ✅ NEW IMPORTS (ADDED - NO REMOVAL)
from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os


# -------------------------------
# 1. Generate Synthetic Data
# -------------------------------
def generate_data(n=1000):
    data = []

    merchant_categories = ["grocery", "electronics", "travel", "luxury"]
    channels = ["web", "mobile", "atm"]
    regions = ["IN", "US", "EU", "APAC"]

    for i in range(n):
        timestamp = datetime.now() - timedelta(minutes=random.randint(0, 10000))
        amount = np.random.exponential(scale=2000)

        txn = {
            "transaction_id": f"TXN{i}",
            "customer_id": f"CUST{random.randint(1, 100)}",
            "timestamp": timestamp,
            "amount": amount,
            "merchant_category": random.choice(merchant_categories),
            "channel": random.choice(channels),
            "device_id": f"DEV{random.randint(1, 50)}",
            "region": random.choice(regions),
            "account_age": random.randint(10, 2000),
            "transaction_frequency": random.randint(1, 20),
            "historical_avg_amount": np.random.uniform(100, 3000),
        }

        high_amount = txn["amount"] > 5000
        high_deviation = txn["amount"] > 3 * txn["historical_avg_amount"]
        high_frequency = txn["transaction_frequency"] > 10
        new_account = txn["account_age"] < 100
        risky_category = txn["merchant_category"] in ["luxury", "electronics"]
        odd_hour = txn["timestamp"].hour < 6

        risk_score_rule = (
            high_amount * 2 +
            high_deviation * 2 +
            high_frequency * 1 +
            new_account * 1 +
            risky_category * 1 +
            odd_hour * 1
        )

        txn["risk_score_rule"] = risk_score_rule

        if risk_score_rule >= 5:
            txn["label"] = 1
        elif risk_score_rule >= 3:
            txn["label"] = 1 if random.random() > 0.3 else 0
        else:
            txn["label"] = 0

        data.append(txn)

    return pd.DataFrame(data)


# -------------------------------
# 2. Feature Engineering
# -------------------------------
def feature_engineering(df):
    df = df.copy()

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["amount_deviation"] = df["amount"] - df["historical_avg_amount"]

    encoders = {}
    categorical_cols = ["merchant_category", "channel", "region"]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    return df, encoders


# -------------------------------
# 3. Train Model (RF + XGB)
# -------------------------------
def train_model(df):
    features = [
        "amount", "merchant_category", "channel", "region",
        "account_age", "transaction_frequency",
        "historical_avg_amount", "amount_deviation",
        "hour", "day_of_week", "risk_score_rule"
    ]

    mlflow.set_tracking_uri("http://localhost:5001")
    mlflow.set_experiment("fraud-detection")

    X = df[features]
    y = df["label"]

    with mlflow.start_run():

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        joblib.dump(X_train, "reference_data.pkl")
        # -------------------------------
        # Model selection
        # -------------------------------
        model_type = random.choice(["rf", "xgb"] if XGB_AVAILABLE else ["rf"])

        if model_type == "rf":
            model = RandomForestClassifier(
                n_estimators=random.choice([50, 100, 150]),
                max_depth=random.choice([5, 10, None])
            )
        else:
            model = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="logloss"
            )

        # -------------------------------
        # Train
        # -------------------------------
        model.fit(X_train, y_train)

        accuracy = model.score(X_test, y_test)

        # -------------------------------
        # ✅ NEW: Predictions for metrics
        # -------------------------------
        y_pred = model.predict(X_test)

        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
        except:
            roc_auc = 0.0

        # -------------------------------
        # MLflow logging
        # -------------------------------
        mlflow.log_param("model_type", model_type)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("fraud_rate", df["label"].mean())

        # ✅ NEW
        mlflow.log_metric("roc_auc", roc_auc)

        # -------------------------------
        # ✅ Confusion Matrix (NEW)
        # -------------------------------
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(cm_path)

        # -------------------------------
        # ✅ SHAP Logging (NEW)
        # -------------------------------
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_train[:50])

            shap.summary_plot(shap_values, X_train[:50], show=False)

            shap_path = "shap_summary.png"
            plt.savefig(shap_path)
            plt.close()

            mlflow.log_artifact(shap_path)

        except Exception as e:
            print("SHAP logging failed:", e)

        # -------------------------------
        # Log model
        # -------------------------------
        model_info = mlflow.sklearn.log_model(model, name="model")

        mlflow.register_model(
            model_info.model_uri,
            "fraud-model"
        )

        print(f"Model used: {model_type}")
        print("Accuracy:", accuracy)

    return model, features


# -------------------------------
# 4. Promote Best Model
# -------------------------------
def promote_best_model():
    from mlflow.tracking import MlflowClient

    client = MlflowClient()

    experiment = client.get_experiment_by_name("fraud-detection")
    runs = client.search_runs(experiment.experiment_id)

    # ✅ NEW: Threshold-based promotion
    THRESHOLD = 0.80

    sorted_runs = sorted(
        runs,
        key=lambda x: x.data.metrics.get("accuracy", 0),
        reverse=True
    )

    best_run = sorted_runs[0]
    best_accuracy = best_run.data.metrics.get("accuracy", 0)

    print("Best run:", best_run.info.run_id)
    print("Best accuracy:", best_accuracy)

    if best_accuracy < THRESHOLD:
        print(f"⚠️ No model meets threshold {THRESHOLD}")
        return

    versions = client.search_model_versions("name='fraud-model'")

    for v in versions:
        if v.run_id == best_run.info.run_id:
            client.transition_model_version_stage(
                name="fraud-model",
                version=v.version,
                stage="Production"
            )
            print(f"Promoted version {v.version} to Production")


# -------------------------------
# 5. Main Execution
# -------------------------------
def main():
    print("Generating data...")
    df = generate_data(2000)

    print("Performing feature engineering...")
    df, encoders = feature_engineering(df)

    print("Training model...")
    model, features = train_model(df)

    print("Promoting best model to Production...")
    promote_best_model()

    artifact = {
        "model": model,
        "features": features,
        "encoders": encoders
    }

    # -------------------------------
    # ✅ Save reference dataset for drift detection
    # -------------------------------
    reference_df = df[features].sample(500)  # small baseline
    joblib.dump(reference_df, "reference_data.pkl")

    print("✅ Reference data saved for drift detection")

    joblib.dump(artifact, "model.pkl")

    print("✅ Model saved as model.pkl")
   # df[features].to_pickle("reference_data.pkl")

if __name__ == "__main__":
    main()