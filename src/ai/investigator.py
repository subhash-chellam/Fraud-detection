import logging
import subprocess
import os

logger = logging.getLogger(__name__)

MODEL_NAME = "llama3"

# -------------------------------
# Get Windows host IP from WSL
# -------------------------------
def get_wsl_host_ip():
    try:
        host_ip = subprocess.check_output(
            "ip route show | grep default | awk '{print $3}'",
            shell=True
        ).decode().strip()

        return host_ip if host_ip else "127.0.0.1"

    except Exception:
        return "127.0.0.1"

WINDOWS_HOST = get_wsl_host_ip()

# ✅ FIXED (f-string)
OLLAMA_HOST = f"http://{WINDOWS_HOST}:11434"

# ✅ IMPORTANT: Set environment variable
os.environ["OLLAMA_HOST"] = OLLAMA_HOST

print(f"🔥 Ollama Host Set To: {OLLAMA_HOST}")

import ollama


# -------------------------------
# Prompt builder
# -------------------------------
def build_prompt(txn, score):
    return f"""
You are a banking fraud detection expert.

Analyze the transaction below and explain:
1. Why it might be fraudulent
2. Key risk factors
3. Suggested action

Transaction:
{txn}

Risk Score: {score}

Keep the response concise and structured.
"""

# -------------------------------
# Investigation
# -------------------------------
def investigate(txn, score):
    try:
        prompt = build_prompt(txn, score)

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
        )

        return response["message"]["content"]

    except Exception as e:
        logger.error(f"Ollama error: {e}")
        return "Unable to generate explanation at the moment. Flag for manual review."