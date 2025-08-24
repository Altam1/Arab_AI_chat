# online_learning/labeler.py (示例)
from typing import List, Dict
import re

def label_texts(paragraphs: List[str]) -> List[Dict]:
    """
    Very simple rule-based labeller: returns list of {"text":..., "intent":...}
    For news pages, default to "news_request"
    """
    examples = []
    for p in paragraphs:
        text = (p or "").strip()
        if not text:
            continue
        # Optionally more complex checks...
        examples.append({"text": text, "intent": "news_request"})
    return examples
