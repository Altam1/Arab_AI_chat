# adaptive_learning.py
"""
Adaptive learning / personalization state manager.

Improvements over a simple JSON approach:
- atomic save (temp file + os.replace)
- optional file locking via portalocker if available
- corruption backup and recovery
- exponential smoothing for emoji probability
- configurable thresholds and limits
- richer API: get_state, set_state, register_feedback, record_interaction_summary, get_metrics, reset_state
- logging for diagnostics
"""

from pathlib import Path
import json
import datetime
import os
import tempfile
import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

# Optional portalocker for cross-platform file locking (install if you want: pip install portalocker)
try:
    import portalocker  # type: ignore
    PORTALOCKER_AVAILABLE = True
except Exception:
    PORTALOCKER_AVAILABLE = False

STATE_FILE = Path("adaptation_state.json")

# Configurable defaults
DEFAULT_STATE: Dict[str, Any] = {
    "verbosity": 2,        # 1 short, 2 normal, 3 detailed
    "proactiveness": True,
    "emoji_prob": 0.4,     # baseline probability to include emoji (0..1)
    # EMA state for smoother updates
    "_emoji_ema": 0.4,
    "_emoji_alpha": 0.12,  # smoothing factor for emoji_prob updates (0..1)
    "history": [],         # list of {"ts":..., "feedback":"yes"/"no", "note":...}
    "interactions": [],    # list of {"ts":..., "intent":..., "confidence":..., "successful":...}
    # housekeeping
    "_last_proactive_change": None,
    "_proactive_cooldown_sec": 300,  # do not flip proactiveness more often than this
    # retention / caps
    "_max_history": 200,
    "_max_interactions": 500
}

# Limits
MIN_VERBOSITY = 1
MAX_VERBOSITY = 3
MIN_EMOJI = 0.0
MAX_EMOJI = 0.95

# Feedback tokens (expandable) - checks by substring matching (case-insensitive)
POSITIVE_TOKENS = ["نعم", "y", "yes", "مفيد", "تمام", "تماماً", "جيد", "good", "great", "👍", "👌", "ممتاز", "رائع"]
NEGATIVE_TOKENS = ["لا", "لايفيد", "غير مفيد", "bad", "ضعيف", "not", "لا يعمل", "خاطئ", "خطأ", "سيء"]


# -------------------- Internal helpers --------------------
def _now_iso() -> str:
    return datetime.datetime.utcnow().isoformat()

def _atomic_write(path: Path, data: str) -> None:
    """
    Safely write data to `path` using a temp file + os.replace (atomic).
    If portalocker is available, we will take an exclusive lock on the target file while writing.
    """
    dirpath = path.parent or Path(".")
    dirpath.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=path.name + ".", dir=str(dirpath))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            tf.write(data)
            tf.flush()
            os.fsync(tf.fileno())
        # Optionally acquire a lock on the final file during replace to avoid races
        if PORTALOCKER_AVAILABLE:
            # Acquire lock on the target (create file if missing)
            with open(path, "a+", encoding="utf-8") as ftarget:
                portalocker.lock(ftarget, portalocker.LockFlags.EXCLUSIVE)
                os.replace(tmp_path, str(path))
                portalocker.unlock(ftarget)
        else:
            os.replace(tmp_path, str(path))
    except Exception:
        # cleanup temporary file if something failed
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise

def _backup_corrupt(path: Path) -> None:
    """
    If the state file is corrupt, move it to a backup with timestamp so we can inspect later.
    """
    try:
        if not path.exists():
            return
        ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_suffix(path.suffix + f".corrupt.{ts}")
        os.replace(str(path), str(backup))
        logger.warning(f"Backed up corrupt state file to {backup}")
    except Exception as e:
        logger.exception(f"Failed to backup corrupt state file: {e}")


# -------------------- State IO --------------------
def load_state() -> Dict[str, Any]:
    """
    Load state from disk. If file missing or corrupt, returns DEFAULT_STATE.copy()
    (and backs up corrupt file).
    """
    try:
        if not STATE_FILE.exists():
            return DEFAULT_STATE.copy()
        # Optional lock during read
        if PORTALOCKER_AVAILABLE:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                portalocker.lock(f, portalocker.LockFlags.SHARED)
                text = f.read()
                portalocker.unlock(f)
        else:
            text = STATE_FILE.read_text(encoding="utf-8")
        data = json.loads(text)
        # Basic validation: ensure keys exist
        for k, v in DEFAULT_STATE.items():
            if k not in data:
                data.setdefault(k, v)
        return data
    except json.JSONDecodeError:
        logger.exception("State file is corrupted or not valid JSON. Backing up and returning defaults.")
        _backup_corrupt(STATE_FILE)
        return DEFAULT_STATE.copy()
    except Exception:
        logger.exception("Unexpected error while loading state; returning defaults.")
        return DEFAULT_STATE.copy()

def save_state(state: Dict[str, Any]) -> None:
    """
    Save state atomically. Validates and normalizes some fields before writing.
    """
    # normalize numeric fields and caps
    state["verbosity"] = int(max(MIN_VERBOSITY, min(MAX_VERBOSITY, int(state.get("verbosity", DEFAULT_STATE["verbosity"])))))
    state["emoji_prob"] = float(max(MIN_EMOJI, min(MAX_EMOJI, float(state.get("emoji_prob", DEFAULT_STATE["emoji_prob"])))))
    state.setdefault("history", [])
    state.setdefault("interactions", [])
    # crop history & interactions
    max_hist = int(state.get("_max_history", DEFAULT_STATE["_max_history"]))
    if len(state["history"]) > max_hist:
        state["history"] = state["history"][-max_hist:]
    max_int = int(state.get("_max_interactions", DEFAULT_STATE["_max_interactions"]))
    if len(state["interactions"]) > max_int:
        state["interactions"] = state["interactions"][-max_int:]

    # write metadata
    state["updated_at"] = _now_iso()
    data = json.dumps(state, ensure_ascii=False, indent=2)
    _atomic_write(STATE_FILE, data)

# -------------------- API --------------------
def get_state() -> Dict[str, Any]:
    """Return the current state (loaded from disk)."""
    return load_state()

def set_state(new_state: Dict[str, Any]) -> None:
    """Overwrite the state on disk (validated)."""
    save_state(new_state)

def reset_state() -> None:
    """Reset state to defaults (backup existing)."""
    if STATE_FILE.exists():
        _backup_corrupt(STATE_FILE)
    save_state(DEFAULT_STATE.copy())

def get_verbosity() -> int:
    """Convenience getter."""
    return int(load_state().get("verbosity", DEFAULT_STATE["verbosity"]))

def get_emoji_prob() -> float:
    """Convenience getter."""
    return float(load_state().get("emoji_prob", DEFAULT_STATE["emoji_prob"]))

def _is_positive_feedback(fb: str) -> bool:
    if not fb:
        return False
    s = fb.lower()
    for t in POSITIVE_TOKENS:
        if t in s:
            return True
    return False

def _is_negative_feedback(fb: str) -> bool:
    if not fb:
        return False
    s = fb.lower()
    for t in NEGATIVE_TOKENS:
        if t in s:
            return True
    return False

def register_feedback(feedback: str, note: Optional[str] = None) -> Dict[str, Any]:
    """
    Register user feedback. `feedback` is free text (e.g., 'نعم', 'لا', 'very useful').
    Returns the updated state dictionary.

    Behavior:
    - Positive feedback nudges verbosity up slightly and raises emoji_prob via EMA
    - Negative feedback nudges verbosity down slightly and reduces emoji_prob via EMA
    - Neutral textual feedback is scored by presence of positive/negative tokens
    """
    s = load_state()

    fb = (feedback or "").strip()
    fb_simple = fb.lower()
    entry = {"ts": _now_iso(), "feedback": fb_simple, "note": note}
    s.setdefault("history", []).append(entry)

    # cap history
    if len(s["history"]) > int(s.get("_max_history", DEFAULT_STATE["_max_history"])):
        s["history"] = s["history"][-int(s.get("_max_history", DEFAULT_STATE["_max_history"])):]

    # sentiment detection (simple)
    if _is_positive_feedback(fb_simple):
        delta_verbosity = 1
        emoji_delta = 0.08
    elif _is_negative_feedback(fb_simple):
        delta_verbosity = -1
        emoji_delta = -0.10
    else:
        # small nudge for neutral or unknown; try to detect praise words
        if any(w in fb_simple for w in ["ممتاز", "رائع", "شكر", "thanks", "good", "great"]):
            delta_verbosity = 1
            emoji_delta = 0.05
        else:
            # no strong signal; small decay toward baseline
            delta_verbosity = 0
            emoji_delta = -0.01

    # Update verbosity smoothly (but keep integer boundaries)
    current_verbosity = int(s.get("verbosity", DEFAULT_STATE["verbosity"]))
    new_verbosity = max(MIN_VERBOSITY, min(MAX_VERBOSITY, current_verbosity + delta_verbosity))
    s["verbosity"] = new_verbosity

    # Update emoji probability via EMA for smoother changes
    # Maintain internal _emoji_ema and alpha
    ema = float(s.get("_emoji_ema", s.get("emoji_prob", DEFAULT_STATE["emoji_prob"])))
    alpha = float(s.get("_emoji_alpha", DEFAULT_STATE["_emoji_alpha"]))
    # compute target (clamped)
    target = max(MIN_EMOJI, min(MAX_EMOJI, ema + emoji_delta))
    new_ema = (alpha * target) + ((1 - alpha) * ema)
    s["_emoji_ema"] = new_ema
    s["emoji_prob"] = round(max(MIN_EMOJI, min(MAX_EMOJI, new_ema)), 3)

    # Save state atomically
    save_state(s)
    logger.info(f"Registered feedback: '{feedback}' -> verbosity={s['verbosity']}, emoji_prob={s['emoji_prob']}")
    return s

def record_interaction_summary(intent: str, confidence: float, successful: bool) -> Dict[str, Any]:
    """
    Record a short interaction summary. This is used to compute recent average confidence
    and decide whether to set proactiveness True.
    """
    s = load_state()
    s.setdefault("interactions", []).append({
        "ts": _now_iso(),
        "intent": intent,
        "confidence": float(confidence),
        "successful": bool(successful)
    })
    # cap interactions
    if len(s["interactions"]) > int(s.get("_max_interactions", DEFAULT_STATE["_max_interactions"])):
        s["interactions"] = s["interactions"][-int(s.get("_max_interactions", DEFAULT_STATE["_max_interactions"])):]

    # compute recent average confidence (last N)
    recent = s["interactions"][-50:]
    if recent:
        avg_conf = sum(i["confidence"] for i in recent) / len(recent)
        # if average confidence is low, enable proactiveness (but respect cooldown)
        now_ts = datetime.datetime.utcnow().timestamp()
        last_change = s.get("_last_proactive_change")
        if avg_conf < 0.60:
            # check cooldown
            cooldown = int(s.get("_proactive_cooldown_sec", DEFAULT_STATE["_proactive_cooldown_sec"]))
            can_change = True
            if last_change:
                try:
                    last_ts = datetime.datetime.fromisoformat(last_change).timestamp()
                    can_change = (now_ts - last_ts) > cooldown
                except Exception:
                    can_change = True
            if can_change:
                s["proactiveness"] = True
                s["_last_proactive_change"] = _now_iso()
        else:
            # if confidence is good, we may reduce proactiveness (respect cooldown)
            cooldown = int(s.get("_proactive_cooldown_sec", DEFAULT_STATE["_proactive_cooldown_sec"]))
            can_change = True
            if last_change:
                try:
                    last_ts = datetime.datetime.fromisoformat(last_change).timestamp()
                    can_change = (now_ts - last_ts) > cooldown
                except Exception:
                    can_change = True
            if can_change and avg_conf >= 0.75:
                s["proactiveness"] = False
                s["_last_proactive_change"] = _now_iso()

    save_state(s)
    logger.debug(f"Recorded interaction for intent={intent}, conf={confidence}, successful={successful}")
    return s

# -------------------- Utility & metrics --------------------
def get_metrics() -> Dict[str, Any]:
    """
    Return quick metrics: counts, avg confidence recent, feedback ratios, etc.
    """
    s = load_state()
    hist = s.get("history", [])
    interactions = s.get("interactions", [])
    metrics = {}
    metrics["n_feedback"] = len(hist)
    metrics["n_interactions"] = len(interactions)
    # feedback breakdown
    positives = sum(1 for h in hist if _is_positive_feedback(h.get("feedback", "")))
    negatives = sum(1 for h in hist if _is_negative_feedback(h.get("feedback", "")))
    metrics["feedback_positive"] = positives
    metrics["feedback_negative"] = negatives
    # avg confidence recent
    recent = interactions[-50:]
    if recent:
        metrics["recent_avg_confidence"] = sum(i["confidence"] for i in recent) / len(recent)
    else:
        metrics["recent_avg_confidence"] = None
    # current behavior
    metrics["verbosity"] = s.get("verbosity")
    metrics["emoji_prob"] = s.get("emoji_prob")
    metrics["proactiveness"] = s.get("proactiveness")
    return metrics

def should_proactively_prompt(min_feedback_count: int = 3) -> bool:
    """
    Heuristic: prompt proactively when:
    - proactiveness flag is True OR
    - we have few feedbacks but many low-confidence interactions
    """
    s = load_state()
    if s.get("proactiveness"):
        return True
    interactions = s.get("interactions", [])
    if len(s.get("history", [])) < min_feedback_count and len(interactions) > 10:
        recent = interactions[-30:]
        avg_conf = sum(i["confidence"] for i in recent) / len(recent)
        return avg_conf < 0.65
    return False
