# online_learning/feedback_manager.py
import json
from pathlib import Path
from typing import List, Dict

MANUAL_PATH = Path("data/manual_labels.jsonl")
MANUAL_PATH.parent.mkdir(parents=True, exist_ok=True)

def append_examples(examples: List[Dict]) -> int:
    """
    Append examples to data/manual_labels.jsonl (jsonl, UTF-8).
    examples: list of {"text": "...", "intent": "..."}
    Returns number appended.
    """
    count = 0
    with MANUAL_PATH.open("a", encoding="utf-8") as f:
        for ex in examples:
            if not isinstance(ex.get("text"), str):
                ex["text"] = str(ex.get("text") or "")
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            count += 1
    return count
