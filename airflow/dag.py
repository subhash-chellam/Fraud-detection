from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime

def train():
    print("Training model")

dag = DAG("fraud_pipeline", start_date=datetime(2024,1,1))

t1 = PythonOperator(task_id="train", python_callable=train, dag=dag)