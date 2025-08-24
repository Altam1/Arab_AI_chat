# metrics/metrics.py
from __future__ import annotations
from pathlib import Path
from typing import Optional, Iterable, Dict, Any
import json, datetime

METRICS_FILE = Path("metrics/metrics.jsonl")
METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

def _append(event: Dict[str, Any]) -> None:
    event["ts"] = datetime.datetime.utcnow().isoformat()
    with METRICS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

def log_examples_added(source_url: str, count: int) -> None:
    _append({"type": "examples_added", "url": source_url, "count": int(count)})

def log_interaction(intent: str, confidence: float, success: bool, feedback: Optional[str] = None) -> None:
    _append({
        "type": "interaction",
        "intent": intent,
        "confidence": float(confidence),
        "success": bool(success),
        "feedback": feedback or ""
    })

def summarize_last_days(days: int = 7) -> Dict[str, Any]:
    cutoff = datetime.datetime.utcnow() - datetime.timedelta(days=days)
    out = {
        "days": days,
        "examples_added": 0,
        "interactions": 0,
        "success_rate": 0.0,
        "positive_feedback": 0,
        "negative_feedback": 0,
    }
    ok = 0
    total = 0
    with METRICS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            ts = ev.get("ts")
            if not ts:
                continue
            try:
                t = datetime.datetime.fromisoformat(ts.replace("Z",""))
            except Exception:
                continue
            if t < cutoff:
                continue
            if ev.get("type") == "examples_added":
                out["examples_added"] += int(ev.get("count") or 0)
            elif ev.get("type") == "interaction":
                total += 1
                if ev.get("success"):
                    ok += 1
                fb = (ev.get("feedback") or "").strip().lower()
                if fb in {"نعم","yes","y","👍","مفيد","تمام","جيد","great","good"}:
                    out["positive_feedback"] += 1
                elif fb in {"لا","no","n","👎","غير مفيد","ضعيف","bad"}:
                    out["negative_feedback"] += 1
    out["interactions"] = total
    out["success_rate"] = (ok / total) if total else 0.0
    return out
