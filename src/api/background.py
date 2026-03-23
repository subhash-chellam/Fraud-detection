# src/api/background.py

from src.ai.investigator import investigate
from src.api.store import explanations_store

def generate_and_store_explanation(txn_id, txn, score):
    explanation = investigate(txn, score)
    explanations_store[txn_id] = explanation