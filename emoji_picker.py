# emoji_picker.py
"""
Robust emoji picker for adaptive assistant.

Features:
- sentiment normalization (aliases)
- weighted emoji support
- avoid immediate repeats (simple LRU per sentiment)
- injectable RNG (deterministic or default)
- configurable analytic emoji probability
- API to register/override emoji maps and reset history
- optional logger integration
"""

from typing import Optional, List, Dict, Tuple, Union
import random
import logging
from collections import deque, defaultdict

logger = logging.getLogger(__name__)

# Type for emoji entry: either str or (emoji, weight)
EmojiEntry = Union[str, Tuple[str, float]]

# Default emoji map: values can be list[str] or list[(str, weight)]
EMOJI_MAP: Dict[str, List[EmojiEntry]] = {
    "very_positive": ["😄", "😁", "🤩"],
    "positive": ["😊", "🙂"],
    "neutral": ["😐", "🤔","😶"],
    "negative": ["😟", "🙁"],
}

ANALYTIC_EMOJIS: List[str] = ["🧠", "🔎"]

# Default config
DEFAULT_PROB = 0.5            # default probability to include any emoji
ANALYTIC_PROB = 0.35         # default analytic emoji add probability
HISTORY_LEN = 6              # number of recent choices to prefer avoiding
DEFAULT_RNG = random.Random()  # module-level RNG (can be reseeded)

# Sentiment aliasing: map many incoming labels to keys in EMOJI_MAP
SENTIMENT_ALIASES: Dict[str, str] = {
    "very_positive": "very_positive", "verypos": "very_positive", "ecstatic": "very_positive",
    "positive": "positive", "pos": "positive", "good": "positive", "happy": "positive",
    "neutral": "neutral", "none": "neutral",
    "negative": "negative", "neg": "negative", "bad": "negative", "sad": "negative",
}

# Internal pick history to avoid repetition: sentiment -> deque of last picks
_last_used: Dict[str, deque] = defaultdict(lambda: deque(maxlen=HISTORY_LEN))


# ---------------- Helper utilities ----------------
def _normalize_sentiment(sentiment: Optional[str]) -> str:
    if not sentiment:
        return "neutral"
    s = sentiment.strip().lower()
    return SENTIMENT_ALIASES.get(s, s if s in EMOJI_MAP else "neutral")

def _expand_weighted_list(items: List[EmojiEntry]) -> Tuple[List[str], List[float]]:
    """
    Convert emoji entries to parallel lists of values and weights.
    Accepts entries like "😊" or ("😊", 3).
    Returns (values_list, weights_list).
    """
    values = []
    weights = []
    for it in items:
        if isinstance(it, (list, tuple)) and len(it) >= 2:
            values.append(str(it[0]))
            try:
                w = float(it[1])
            except Exception:
                w = 1.0
            weights.append(max(0.0, w))
        else:
            values.append(str(it))
            weights.append(1.0)
    # if sum weights is zero (unlikely), fallback to uniform
    if sum(weights) == 0 and values:
        weights = [1.0] * len(values)
    return values, weights


def _weighted_choice(rng: random.Random, values: List[str], weights: List[float]) -> Optional[str]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    # Use random.choices if available with weights and our rng
    # random.Random.choices exists; map weights to probabilities
    try:
        return rng.choices(values, weights=weights, k=1)[0]
    except Exception:
        # fallback: cumulative distribution
        total = sum(weights)
        if total <= 0:
            return rng.choice(values)
        r = rng.random() * total
        upto = 0.0
        for v, w in zip(values, weights):
            upto += w
            if r <= upto:
                return v
        return values[-1]


# ---------------- Public API ----------------
def set_seed(seed: Optional[int]) -> None:
    """
    Set deterministic seed for the module-wide RNG. Pass None to use system randomness.
    """
    global DEFAULT_RNG
    if seed is None:
        DEFAULT_RNG = random.Random()
    else:
        DEFAULT_RNG = random.Random(seed)
    logger.debug(f"emoji_picker: seed set to {seed}")


def reset_history() -> None:
    """Clear repeat-avoidance history."""
    global _last_used
    _last_used = defaultdict(lambda: deque(maxlen=HISTORY_LEN))
    logger.debug("emoji_picker: history reset")


def register_emojis(sentiment: str, emojis: List[EmojiEntry], replace: bool = True) -> None:
    """
    Register or extend emojis for a given sentiment key.
    sentiment: key e.g., 'positive'
    emojis: list of str or (str, weight)
    replace: if True, override existing; if False, extend
    """
    key = sentiment.strip().lower()
    if replace or key not in EMOJI_MAP:
        EMOJI_MAP[key] = list(emojis)
    else:
        EMOJI_MAP[key].extend(emojis)
    logger.debug(f"emoji_picker: registered emojis for '{key}': {EMOJI_MAP[key]}")


def pick_emoji(sentiment: Optional[str],
               include_analytic: bool = False,
               prob: Optional[float] = None,
               analytic_prob: Optional[float] = None,
               rng: Optional[random.Random] = None,
               avoid_repeat: bool = True,
               as_list: bool = False,
               logger_obj: Optional[logging.Logger] = None) -> Union[str, List[str]]:
    """
    Pick emoji(s) given a sentiment label.

    Parameters
    - sentiment: e.g. 'positive' or 'neg'; will be normalized
    - include_analytic: whether to possibly append an analytic emoji (🧠/🔎)
    - prob: probability to include any emoji (0..1). If None uses DEFAULT_PROB.
    - analytic_prob: probability to include analytic emoji when include_analytic==True.
    - rng: optional random.Random instance to use (for deterministic/testable picks).
    - avoid_repeat: try to avoid recently used emojis for this sentiment
    - as_list: return list[str] if True; otherwise join with space to str

    Returns: str (joined) or List[str]
    """
    log = logger_obj or logger
    rng = rng or DEFAULT_RNG

    # validate & normalize probability
    p = float(prob) if prob is not None else DEFAULT_PROB
    if p <= 0:
        log.debug("emoji_picker: prob <= 0 -> returning empty")
        return [] if as_list else ""
    if p < 0:
        p = 0.0
    if p > 1:
        p = 1.0

    # analytic prob
    aprob = float(analytic_prob) if analytic_prob is not None else ANALYTIC_PROB
    aprob = max(0.0, min(1.0, aprob))

    key = _normalize_sentiment(sentiment)
    items = EMOJI_MAP.get(key, [])

    # if no items and neutral, maybe fallback to positive tiny chance
    if not items and key == "neutral":
        # nothing to show for neutral
        log.debug("emoji_picker: neutral with no emoji -> returning empty")
        return [] if as_list else ""

    # probability check: decide whether to include any emoji
    if rng.random() > p:
        log.debug(f"emoji_picker: rolled no-emoji (p={p})")
        return [] if as_list else ""

    # expand weights
    values, weights = _expand_weighted_list(items)
    if not values:
        return [] if as_list else ""

    chosen = None
    attempts = 0
    max_attempts = max(3, len(values)*2)
    hist = _last_used[key]
    while attempts < max_attempts:
        candidate = _weighted_choice(rng, values, weights)
        attempts += 1
        if not candidate:
            break
        if avoid_repeat and candidate in hist and len(values) > 1:
            # try again to get non-repeated value
            continue
        chosen = candidate
        break

    # fallback to last candidate
    if chosen is None:
        chosen = rng.choice(values)

    # record history
    hist.append(chosen)

    result: List[str] = [chosen]

    # analytic emoji
    if include_analytic and len(ANALYTIC_EMOJIS) > 0 and rng.random() < aprob:
        analytic = rng.choice(ANALYTIC_EMOJIS)
        result.append(analytic)

    if as_list:
        return result
    else:
        return " ".join(result)


def pick_emoji_for_text(text: str,
                        sentiment_score: Optional[float] = None,
                        include_analytic_if_long: bool = True,
                        **kwargs) -> str:
    """
    Convenience helper: choose sentiment from a sentiment_score or simple heuristics on text length.

    sentiment_score: float in [-1,1] where positive means positive sentiment.
    If None, we try to infer from simple keywords; otherwise default to 'neutral'.

    Additional kwargs forwarded to pick_emoji.
    """
    s = None
    if sentiment_score is not None:
        try:
            sc = float(sentiment_score)
            if sc >= 0.6:
                s = "very_positive"
            elif sc >= 0.15:
                s = "positive"
            elif sc <= -0.6:
                s = "negative"
            else:
                s = "neutral"
        except Exception:
            s = "neutral"
    else:
        # keyword fallback (very simple)
        lowered = (text or "").lower()
        if any(w in lowered for w in ("ممتاز", "رائع", "جميل", "great", "excellent", "good")):
            s = "positive"
        elif any(w in lowered for w in ("حزين", "سيء", "bad", "sad", "not good")):
            s = "negative"
        else:
            s = "neutral"

    include_analytic = include_analytic_if_long and (len((text or "").split()) >= 8)
    return pick_emoji(s, include_analytic=include_analytic, **kwargs)
# bottom of emoji_picker.py (replace existing __main__ block)
if __name__ == "__main__":
    import sys
    # configure logger to write to STDOUT so prints and logs appear together
    root = logging.getLogger()
    # remove any existing handlers (to avoid duplicate logs in some IDEs)
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(stream=sys.stdout)  # important: stdout, not stderr
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(levelname)s - %(name)s - %(message)s")
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)

    set_seed(12345)  # deterministic for demo

    logger.info("Positive picks:")
    for _ in range(5):
        logger.info(pick_emoji("positive", prob=0.9))
    logger.info("Neutral (should be empty): %r", pick_emoji("neutral", prob=0.9))
    logger.info("Very positive with analytic: %s", pick_emoji("very_positive", include_analytic=True, prob=1.0, analytic_prob=0.9))
    logger.info("Pick as list: %s", pick_emoji("positive", prob=1.0, as_list=True))
    # register custom weighted emojis
    register_emojis("positive", [("✨", 5), ("👍", 1)], replace=False)
    logger.info("After registering custom: %s", pick_emoji("positive", prob=1.0))


# ---------------- Example / simple tests ----------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    set_seed(12345)  # deterministic for demo

    print("Positive picks:")
    for _ in range(5):
        print(pick_emoji("positive", prob=0.9))

    print("Neutral (should be empty):", pick_emoji("neutral", prob=0.9))
    print("Very positive with analytic:", pick_emoji("very_positive", include_analytic=True, prob=1.0, analytic_prob=0.9))
    print("Pick as list:", pick_emoji("positive", prob=1.0, as_list=True))
    # register custom weighted emojis
    register_emojis("positive", [("✨", 5), ("👍", 1)], replace=False)
    print("After registering custom:", pick_emoji("positive", prob=1.0))
