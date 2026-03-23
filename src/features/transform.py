import pandas as pd
import numpy as np

print("🔥 TRANSFORM FILE LOADED FROM:", __file__)

def transform(txn, encoders, features):
    print("🔥 NEW TRANSFORM FUNCTION CALLED")

    df = pd.DataFrame([txn])

    # -------------------------------
    # Time features
    # -------------------------------
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    # -------------------------------
    # Feature engineering
    # -------------------------------
    df["amount_log"] = np.log1p(df["amount"])
    df["amount_deviation"] = df["amount"] - df["historical_avg_amount"]

    # Defaults (since single txn)
    df["txn_velocity"] = 0
    df["txn_count_last_1day"] = 1

    # -------------------------------
    # Safe Label Encoding 
    # -------------------------------
    def safe_label_encode(le, values, col_name):
        encoded_values = []
        for v in values:
            if v in le.classes_:
                encoded_values.append(le.transform([v])[0])
            else:
                print(f"⚠️ Unknown category in {col_name}: {v} → assigning -1")
                encoded_values.append(-1)
        return encoded_values

    for col, le in encoders.items():
        if col in df.columns:
            df[col] = safe_label_encode(le, df[col], col)
        else:
            print(f"⚠️ Missing column during encoding: {col}")
            df[col] = 0

    # -------------------------------
    # Rule-based Risk Score (NEW)
    # -------------------------------
    high_amount = df["amount"] > 5000
    high_deviation = df["amount"] > 3 * df["historical_avg_amount"]
    high_frequency = df["transaction_frequency"] > 10
    new_account = df["account_age"] < 100
    risky_category = df["merchant_category"].isin(["luxury", "electronics"])
    odd_hour = df["hour"] < 6

    df["risk_score_rule"] = (
        high_amount.astype(int) * 2 +
        high_deviation.astype(int) * 2 +
        high_frequency.astype(int) * 1 +
        new_account.astype(int) * 1 +
        risky_category.astype(int) * 1 +
        odd_hour.astype(int) * 1
    )

    # -------------------------------
    # Ensure all required features exist
    # -------------------------------
    for col in features:
        if col not in df.columns:
            df[col] = 0

    return df[features].values[0]