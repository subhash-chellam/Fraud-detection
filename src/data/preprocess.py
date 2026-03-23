import pandas as pd

def preprocess(df):
    df = df.dropna()
    df['txn_time'] = pd.to_datetime(df['txn_time'])
    df = df.sort_values(['user_id', 'txn_time'])
    return df