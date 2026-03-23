import numpy as np
import pandas as pd

def build_features(df):
    df = df.copy()

    # -------------------------------
    # Ensure timestamp is datetime
    # -------------------------------
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # -------------------------------
    # Sort for time-based features
    # -------------------------------
    df = df.sort_values(["customer_id", "timestamp"])

    # -------------------------------
    # Transaction velocity (seconds between transactions)
    # -------------------------------
    df["txn_velocity"] = (
        df.groupby("customer_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .fillna(0)
    )

    # -------------------------------
    # Time-based features
    # -------------------------------
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    # -------------------------------
    # Log transformation (stabilize large values)
    # -------------------------------
    df["amount_log"] = np.log1p(df["amount"])

    # -------------------------------
    # Behavioral feature
    # -------------------------------
    df["amount_deviation"] = df["amount"] - df["historical_avg_amount"]

    # -------------------------------
    # Frequency-based feature (rolling count)
    # -------------------------------
    df["txn_count_last_1day"] = (
        df.groupby("customer_id")["timestamp"]
        .transform(lambda x: x.rolling("1D").count())
        .fillna(1)
    )

    return df