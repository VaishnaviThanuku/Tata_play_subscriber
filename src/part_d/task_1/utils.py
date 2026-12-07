# Task 1: fresh start, a one-line message and saving, shared by the four demos
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_client import reset_stats, mock_llm  # noqa: E402

OUT = "outputs"
HELLO = [{"role": "user", "content": "Hello"}]


def fresh():
    mock_llm.reset()
    reset_stats()


def save(name, result):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"llm_demo_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
