# nlu_module.py
"""
Robust ArabicNLU module (replacement for original).

Improvements:
- normalized + cached preprocessing
- precompiled patterns (regex vs literal) using the same normalization
- flexible and safe model loading with support for predict_proba, decision_function fallback
- safer manual label persistence using utils.write_log_entry
- normalized gazetteer matching
- thread-safe manual_labels buffer
- detailed logging w/o configuring root logger (app should configure logging)
"""
import json
from typing import Dict, Tuple, List, Optional, Any
import re
import logging
import os
import joblib
import unicodedata
from functools import lru_cache
from threading import Lock
from collections import defaultdict

# Import utils for safe logging/persistence if available
try:
    from utils import write_log_entry
except Exception:
    write_log_entry = None  # fallback if utils missing

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "intent_model.joblib"


def _softmax(scores):
    """Compute softmax for a 1-D list/iterable of scores."""
    import math
    exps = [math.exp(s) for s in scores]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _is_regex_pattern(p: str) -> bool:
    """Heuristic to decide whether a pattern contains regex special characters."""
    # if it contains backslash sequences like \d or any regex metachar, treat as regex
    return bool(re.search(r'[\\\.\^\$\*\+\?\|\(\)\[\]\{\}]', p))


class ArabicNLU:
    def __init__(self,
                 model_path: str = DEFAULT_MODEL_PATH,
                 load_model: bool = True,
                 intent_patterns: Optional[Dict[str, List[str]]] = None,
                 gazetteer_locations: Optional[List[str]] = None,
                 gazetteer_persons: Optional[List[str]] = None):
        """
        model_path: path to saved sklearn pipeline (optional)
        load_model: whether to load classifier at init
        intent_patterns/gazetteers: optional overrides (useful for testing)
        """
        self.model_path = model_path
        self.classifier = None
        self._has_proba = False
        self._has_decision_function = False
        self._model_classes = None

        # default intents & patterns (can be overridden)
        self.intent_classes = [
            "greeting", "farewell", "how_are_you", "time_inquiry", "weather_inquiry",
            "name_inquiry", "joke_request", "news_request", "calculation", "unknown"
        ]

        self._raw_intent_patterns = intent_patterns or {
            "greeting": ["مرحب", "اهلا", "السلام", "مرحبا"],
            "farewell": ["وداع", "مع السلامة", "الى اللقاء", "باي", "سلام"],
            "how_are_you": ["كيف حالك", "كيفك", "اخبارك", "كيف الحال"],
            "time_inquiry": ["كم الساعة", "الساعة كم", "الوقت", "التوقيت"],
            "weather_inquiry": ["الطقس", "الجو", "درجة الحرارة", "كيف الجو"],
            "name_inquiry": ["ما اسمك", "اسمك"],
            "joke_request": ["نكتة", "اضحكني", "قولي نكتة"],
            "news_request": ["اخبار", "مستجدات", "خبر"],
            # calculation pattern: keep a regex that will work with normalized digits
            "calculation": ["احسب", "حساب", "كم يساوي", "ناتج", "حل", r"\d"]
        }

        # compile patterns (normalized literals and regexes) — will be populated in _compile_patterns()
        self._compiled_regex_patterns = defaultdict(list)  # intent -> list[re.Pattern]
        self._literal_patterns = defaultdict(list)  # intent -> list[str] (normalized)

        # Gazetteer (normalized)
        self._raw_gazetteer_locations = gazetteer_locations or ["الرياض", "جدة", "دبي", "القاهرة", "الدار البيضاء", "مكة", "المنامة", "البحرين"]
        self._raw_gazetteer_persons = gazetteer_persons or []
        self._gazetteer_locations_norm = []
        self._gazetteer_persons_norm = []

        # manual labels buffer and lock
        self.manual_labels: List[Dict[str, Any]] = []
        self._manual_lock = Lock()

        # math regex (compiled)
        # Will match expressions containing digits, operators, parentheses and Arabic-Indic digits too
        self._math_full_line_re = re.compile(r'^[\s0-9٠-٩\+\-\*\/\^\%\(\)\.\,×÷]+$')
        self._math_between_nums_re = re.compile(r'[0-9٠-٩]+\s*[\+\-\×\*÷\/\^%]\s*[0-9٠-٩]+')

        # time format detection (ampm) — look for ص/م or am/pm
        self._ampm_re = re.compile(r'\b(?:am|pm|ص|م)\b', flags=re.IGNORECASE)

        # prepare patterns and gazetteer normalized lists
        self._compile_patterns()
        self._compile_gazetteer()

        # load model optionally (lazy)
        if load_model and model_path:
            self.load_model(model_path)

    # ------------------- Text normalization -------------------
    @staticmethod
    @lru_cache(maxsize=4096)
    def preprocess_text(text: Optional[str]) -> str:
        """
        Normalize Arabic text deterministically:
        - NFKC normalization
        - remove tatweel and Arabic diacritics
        - normalize Alef variants to 'ا', convert final 'ى' -> 'ي'
        - replace punctuation with spaces, collapse whitespace, lowercase
        - convert Arabic-Indic digits to Latin digits
        Returns normalized, lowercased string.
        """
        if not text:
            return ""
        s = str(text)
        s = unicodedata.normalize("NFKC", s)
        # remove diacritics ranges used earlier
        s = re.sub(r'[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]', '', s)
        s = s.replace("ـ", "")  # tatweel
        # alef variants -> alef
        s = re.sub(r"[إأآا]", "ا", s)
        s = s.replace("ى", "ي")
        s = s.replace("ؤ", "و").replace("ئ", "ي")
        # punctuation -> space
        s = re.sub(r'[؟?،,؛;.:!()"\[\]{}\-—/\\]', ' ', s)
        # normalize digits
        s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        s = re.sub(r'\s+', ' ', s).strip()
        return s.lower()

    # compile patterns (regex vs literal)
    def _compile_patterns(self):
        self._compiled_regex_patterns.clear()
        self._literal_patterns.clear()
        for intent, patterns in self._raw_intent_patterns.items():
            for p in patterns:
                if _is_regex_pattern(p):
                    try:
                        cre = re.compile(p, flags=re.IGNORECASE)
                        self._compiled_regex_patterns[intent].append(cre)
                    except re.error:
                        # fallback: treat as literal if invalid regex
                        lit = self.preprocess_text(p)
                        if lit:
                            self._literal_patterns[intent].append(lit)
                else:
                    lit = self.preprocess_text(p)
                    if lit:
                        self._literal_patterns[intent].append(lit)

    def _compile_gazetteer(self):
        self._gazetteer_locations_norm = [self.preprocess_text(loc) for loc in self._raw_gazetteer_locations]
        self._gazetteer_persons_norm = [self.preprocess_text(n) for n in (self._raw_gazetteer_persons or [])]

    # ------------------- Model loading & inference -------------------
    def load_model(self, model_path: Optional[str] = None):
        """
        Load a model from joblib. Handles absence gracefully and sets flags.
        Use load_model(None) to skip loading.
        """
        if not model_path:
            return
        if not os.path.exists(model_path):
            logger.info("Model path does not exist: %s", model_path)
            self.classifier = None
            return
        try:
            model = joblib.load(model_path)
            self.classifier = model
            # detect capabilities
            self._has_proba = hasattr(self.classifier, "predict_proba")
            self._has_decision_function = hasattr(self.classifier, "decision_function")
            self._model_classes = getattr(self.classifier, "classes_", None)
            logger.info("Loaded intent model from %s (has_proba=%s, has_decision_function=%s)",
                        model_path, self._has_proba, self._has_decision_function)
        except Exception as e:
            logger.warning("Failed to load model %s: %s", model_path, e)
            self.classifier = None
            self._has_proba = False
            self._has_decision_function = False
            self._model_classes = None

    def _predict_with_confidence(self, processed_text: str) -> Tuple[Optional[str], float]:
        """
        Use classifier to predict intent and confidence in [0,1].
        Returns (intent, confidence) or (None, 0.0) if classifier not usable.
        """
        if not self.classifier:
            return None, 0.0
        # the model might be a pipeline expecting raw text or already preprocessed — try both
        try:
            if self._has_proba:
                proba = self.classifier.predict_proba([processed_text])[0]
                idx = int(proba.argmax())
                intent = self._model_classes[idx] if self._model_classes is not None else None
                confidence = float(proba[idx])
                return intent, confidence
            elif self._has_decision_function:
                scores = self.classifier.decision_function([processed_text])[0]
                # if multiclass, scores can be array; compute softmax
                if hasattr(scores, "__len__"):
                    probs = _softmax(scores)
                    idx = int(max(range(len(probs)), key=lambda i: probs[i]))
                    intent = self._model_classes[idx] if self._model_classes is not None else None
                    return intent, float(probs[idx])
                else:
                    # binary decision_function returns single score
                    import math
                    p = 1.0 / (1.0 + math.exp(-scores))
                    intent = self._model_classes[1] if self._model_classes and len(self._model_classes) > 1 else None
                    return intent, float(p)
            else:
                # fallback to predict (no probabilities)
                pred = self.classifier.predict([processed_text])[0]
                return pred, 1.0
        except Exception as e:
            logger.warning("Classifier inference failed: %s", e)
            return None, 0.0

    # ------------------- Intent detection -------------------
    def detect_intent(self, text: str) -> Tuple[str, float]:
        """
        Return (intent, confidence) where confidence in [0,1].
        Workflow:
          - preprocess text (once)
          - quick math detection
          - classifier if loaded (with graceful fallback)
          - pattern matching fallback (literal patterns first then regex)
          - return 'unknown' with 0.5 confidence if nothing matched
        """
        processed = self.preprocess_text(text)
        if not processed:
            return "unknown", 0.0

        # math detection (use digit-normalized text)
        if self._math_full_line_re.match(processed) or self._math_between_nums_re.search(processed):
            return "calculation", 0.99

        # classifier attempt
        intent, conf = self._predict_with_confidence(processed)
        if intent:
            return intent, conf

        # fallback: literal patterns (fast)
        for intent_key, literals in self._literal_patterns.items():
            for lit in literals:
                if lit and lit in processed:
                    return intent_key, 0.90

        # fallback: regex patterns
        for intent_key, cre_list in self._compiled_regex_patterns.items():
            for cre in cre_list:
                try:
                    if cre.search(processed):
                        return intent_key, 0.90
                except re.error:
                    # if regex fails on processed, skip
                    continue

        return "unknown", 0.50

    # ------------------- Entity extraction -------------------
    def extract_entities(self, text: str, intent: Optional[str] = None) -> Dict[str, str]:
        """
        Extract simple entities (location, period, format, expression, number, person).
        Accepts raw text and normalizes internally. Returns dict of simple strings.
        """
        processed = self.preprocess_text(text)
        entities: Dict[str, str] = {}

        # location — normalized substring matching
        for idx, loc_norm in enumerate(self._gazetteer_locations_norm):
            if loc_norm and loc_norm in processed:
                entities["location"] = self._raw_gazetteer_locations[idx]
                break

        # period for weather
        if intent == "weather_inquiry" or "الطقس" in processed:
            if any(k in processed for k in ("غدا", "بكره", "غداً")):
                entities["period"] = "غداً"
            elif "بعد غد" in processed:
                entities["period"] = "بعد غد"
            else:
                entities["period"] = "اليوم"

        # time format
        if self._ampm_re.search(text or ""):
            entities["format"] = "ampm"
        else:
            entities["format"] = "short"

        # calculation expression extraction: find longest math-like substring
        m = re.search(r'([0-9٠-٩\+\-\*\/\^\%\(\)\.\,×÷\s]+)', processed)
        if m:
            expr = m.group(1).strip()
            # replace × ÷ and Arabic numbers and ^->**
            expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
            expr = expr.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
            # minimal sanity: ensure there is at least one digit and one operator
            if re.search(r'\d', expr) and re.search(r'[\+\-\*\/\^%]', expr):
                entities["expression"] = expr

        # numeric capture with units
        num_m = re.search(r'(\d+(?:\.\d+)?)\s*(درجة(?: مئوية)?|°c|كيلو|كجم|٪|%)?', processed)
        if num_m:
            entities.setdefault("number", num_m.group(1))
            if num_m.group(2):
                entities.setdefault("unit", num_m.group(2))

        # person gazetteer (simple)
        for idx, name_norm in enumerate(self._gazetteer_persons_norm):
            if name_norm and name_norm in processed:
                entities["person"] = self._raw_gazetteer_persons[idx]
                break

        return entities

    # ------------------- Sentiment -------------------
    def analyze_sentiment(self, text: Optional[str]) -> str:
        """
        Lightweight sentiment: lexicon-based fallback. Returns 'positive'|'negative'|'neutral'.
        Intended as a fast fallback; replace by a model if available.
        """
        s = (text or "").lower()
        positives = ["سعيد", "فرح", "رائع", "جميل", "حب", "شكر", "ممتاز", "مبهر"]
        negatives = ["حزين", "غاضب", "سيء", "مشكلة", "كره", "مستاء", "سيئ"]
        for w in positives:
            if w in s:
                return "positive"
        for w in negatives:
            if w in s:
                return "negative"
        return "neutral"

    # ------------------- Manual label recording -------------------
    def record_manual_label(self, text: str, intent: str) -> None:
        """
        Save manual label safely:
          - adds to in-memory buffer (thread-safe)
          - writes an entry to 'manual_labels.jsonl' via utils.write_log_entry if available
        """
        entry = {"ts": __import__("datetime").datetime.utcnow().isoformat(), "text": text, "intent": intent}
        # in-memory buffer
        with self._manual_lock:
            self.manual_labels.append(entry)
            # keep last N
            if len(self.manual_labels) > 10000:
                self.manual_labels = self.manual_labels[-10000:]
        # persist
        try:
            # if write_log_entry available, use it for atomic append (keeps consistent logging style)
            if write_log_entry:
                write_log_entry({"manual_label": entry})
            # also append to manual_labels.jsonl (atomic append)
            path = "data/manual_labels.jsonl"
            line = json.dumps(entry, ensure_ascii=False) + "\n"
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            logger.info("Saved manual label to data/manual_labels.jsonl")
        except Exception as e:
            logger.warning("failed to save manual label: %s", e)

    # ------------------- Gazetter / pattern management -------------------
    def update_gazetteer_locations(self, locations: List[str]) -> None:
        self._raw_gazetteer_locations = locations or []
        self._compile_gazetteer()

    def add_person(self, name: str) -> None:
        self._raw_gazetteer_persons.append(name)
        self._compile_gazetteer()

    # small debugging aid
    def debug_state(self) -> Dict[str, Any]:
        return {
            "model_loaded": bool(self.classifier),
            "has_proba": self._has_proba,
            "has_decision_function": self._has_decision_function,
            "num_manual_labels_buffered": len(self.manual_labels)
        }
