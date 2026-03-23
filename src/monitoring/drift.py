import os
import joblib
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

REFERENCE_FILE = "reference_data.pkl"

def run_drift_check(new_data_df):
    try:
        # -------------------------------
        # ✅ AUTO-CREATE reference data if missing
        # -------------------------------
        if not os.path.exists(REFERENCE_FILE):
            print("⚠️ reference_data.pkl not found → creating baseline")
            joblib.dump(new_data_df, REFERENCE_FILE)
            return

        reference = joblib.load(REFERENCE_FILE)

        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference,
            current_data=new_data_df
        )

        report.save_html("drift_report.html")
        print("✅ Drift report generated")

    except Exception as e:
        print("Drift error:", e)