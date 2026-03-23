import requests
import random
from datetime import datetime

URL = "http://127.0.0.1:8001/analyze"

for i in range(10):
    txn = {
        "transaction_id": f"TXN{i}",
        "customer_id": f"CUST{random.randint(1,50)}",
        "timestamp": datetime.now().isoformat(),
        "amount": random.randint(100, 10000),
        "merchant_category": random.choice(["grocery", "luxury", "electronics"]),
        "channel": random.choice(["web", "mobile"]),
        "device_id": f"DEV{random.randint(1,20)}",
        "region": random.choice(["IN", "US", "EU"]),
        "account_age": random.randint(10, 500),
        "transaction_frequency": random.randint(1, 20),
        "historical_avg_amount": random.randint(100, 3000)
    }

    res = requests.post(URL, json=txn)
    print(res.json())