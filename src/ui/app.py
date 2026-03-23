import streamlit as st
import requests

st.title("💳 Fraud Detection System")

amount = st.number_input("Transaction Amount", value=1000)
category = st.selectbox("Merchant Category", ["grocery", "electronics", "travel", "luxury"])
channel = st.selectbox("Channel", ["web", "mobile", "atm"])
region = st.selectbox("Region", ["IN", "US", "EU", "APAC"])

if st.button("Analyze Transaction"):

    payload = {
        "transaction_id": "TXN_UI",
        "customer_id": "CUST_UI",
        "timestamp": "2026-03-22T02:30:00",
        "amount": amount,
        "merchant_category": category,
        "channel": channel,
        "device_id": "DEV_UI",
        "region": region,
        "account_age": 50,
        "transaction_frequency": 12,
        "historical_avg_amount": 500
    }

    res = requests.post("http://localhost:8001/analyze", json=payload)

    result = res.json()

    st.write("### Result")
    st.json(result)