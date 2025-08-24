# ai_core_basics.py
"""
Clean, robust, and self-contained core assistant class (basics01).

Improvements included:
- Consistent preprocessing usage (call NLU preprocess once per turn)
- Bounded history using deque
- Dependency injection for NLU (easier testing)
- Safe logging and error handling
- Temperature-based template sampling to increase "creativity" without external models
- Rate-limited analysis generation
- Optional metrics logging guarded by availability
"""

from __future__ import annotations
import random
import math
import datetime
import logging
import threading
import uuid
from collections import deque
from typing import Any, Dict, Optional, Tuple

# Local project imports (ensure these modules exist)
from nlu_module import ArabicNLU
from utils import safe_eval, write_log_entry
from profile_manager import load_profile, save_profile, ensure_profile_interactive
from emoji_picker import pick_emoji
import adaptive_learning as adapt

# metrics optional (may not be present)
try:
    from metrics.metrics import log_interaction
    _HAS_METRICS = True
except Exception:
    _HAS_METRICS = False

logger = logging.getLogger(__name__)

class basics01:
    """
    Main AI core class.
    - Use basics01(nlu=...) to inject custom NLU for tests.
    """

    def __init__(self, nlu: Optional[ArabicNLU] = None, context_window: int = 10, active_learning_threshold: float = 0.70):
        self.nlu = nlu if nlu is not None else ArabicNLU()
        self.context_window = int(context_window)
        self.active_learning_threshold = float(active_learning_threshold)

        self._lock = threading.Lock()
        # bounded history stored as deque for O(1) pushes and automatic truncation
        self.user_context: Dict[str, Any] = {
            "name": None,
            "location": "الرياض",
            "last_interaction": None,
            "sentiment": "neutral",
            "history": deque(maxlen=self.context_window)
        }

        self.profile = load_profile() or {}
        self.session_id = str(uuid.uuid4())

        self.response_templates = self._initialize_response_templates()

        # small static weather dataset (can be replaced by external API later)
        self.weather_data = {
            "الرياض": {"اليوم": "مشمس، 38°C", "غداً": "مشمس، 37°C"},
            "جدة": {"اليوم": "حار، 42°C", "غداً": "حار، 41°C"},
            "دبي": {"اليوم": "مشمس، 40°C", "غداً": "مشمس جزئياً، 39°C"},
            "القاهرة": {"اليوم": "معتدل، 32°C", "غداً": "معتدل، 31°C"},
            "الدار البيضاء": {"اليوم": "غائم، 28°C", "غداً": "ممطر، 26°C"}
        }

        # minimal state for limiting expensive analysis outputs per session
        self._analysis_count = 0
        self._max_analysis_per_session = 3

    def _initialize_response_templates(self) -> Dict[str, list]:
        return {
            "greeting": ["مرحباً بك! كيف يمكنني مساعدتك اليوم؟", "أهلاً وسهلاً! كيف حالك؟"],
            "farewell": ["وداعاً! أتمنى لك يوماً رائعاً.", "إلى اللقاء!"],
            "how_are_you": ["أنا بخير، شكراً لسؤالك! كيف حالك أنت؟"],
            "time_response": ["الساعة الآن هي {time}", "حالياً الوقت {time}"],
            "weather_response": ["حالة الطقس في {location} {period}: {description}"],
            "name_inquiry": ["أنا روبوت الذكاء الاصطناعي المتحدث بالعربية! يمكنك تسميتي كما تشاء."],
            "joke_response": ["لماذا ذهب الكمبيوتر إلى الطبيب؟ لأنه كان لديه فيروس!", "مرة واحد سأل الكمبيوتر: لماذا؟ قال: لأني معطّل!"],
            "news_response": ["التقارير تشير إلى تقدم في مفاوضات السلام بالمنطقة"],
            "calculation_response": ["نتيجة {expression} هي: {result}"],
            "unknown": ["أعتذر، لم أفهم سؤالك بالكامل. هل يمكنك إعادة صياغته؟"]
        }

    # ----------------- utility / profile -----------------
    def ensure_profile_prompt(self, prompt_fn):
        profile = ensure_profile_interactive(prompt_fn)
        if profile:
            with self._lock:
                self.profile.update(profile)
                if profile.get("_persist_confirmed"):
                    try:
                        save_profile(self.profile)
                    except Exception:
                        logger.exception("Failed to save profile")

    def get_display_name(self) -> str:
        return self.profile.get("name") or self.user_context.get("name") or "صديقي"

    # ----------------- time & weather helpers -----------------
    def get_current_time(self, format_type: str = "full") -> str:
        now = datetime.datetime.now()
        fmts = {"full": "%H:%M:%S", "short": "%H:%M", "ampm": "%I:%M %p"}
        return now.strftime(fmts.get(format_type, fmts["full"]))

    def get_weather(self, location: Optional[str] = None, period: str = "اليوم") -> str:
        loc = location or self.user_context.get("location", "الرياض")
        period = "اليوم" if period not in ["اليوم", "غداً", "بعد غد"] else period
        weather = self.weather_data.get(loc, self.weather_data.get("الرياض"))
        return weather.get(period, "غير معروف")

    # ----------------- context update (single source) -----------------
    def update_context(self, text: str, role: str = "user", processed_text: Optional[str] = None):
        """
        Update context using preprocessed text when available (avoid double normalization).
        This updates last_interaction, sentiment, history, and tries to update location.
        """
        ts = datetime.datetime.utcnow().isoformat()
        processed = processed_text if processed_text is not None else self.nlu.preprocess_text(text)
        sentiment = self.nlu.analyze_sentiment(processed)
        with self._lock:
            self.user_context["last_interaction"] = ts
            self.user_context["sentiment"] = sentiment
            self.user_context["history"].append({"role": role, "text": processed, "ts": ts})
        # try to get location from NLU entities or by substring
        try:
            ents = self.nlu.extract_entities(processed, intent="")
            if isinstance(ents, dict) and ents.get("location"):
                self.user_context["location"] = ents.get("location")
            else:
                for location in self.weather_data.keys():
                    if location in processed:
                        self.user_context["location"] = location
                        break
        except Exception:
            logger.debug("Location extraction failed (nonfatal)")

    # ----------------- small temperature sampler for templates -----------------
    def _sample_with_temperature(self, items: list, temperature: float = 0.8) -> str:
        """
        Choose an item from `items` using softmax-like weighting based on item 'score' (length here).
        Lower temperature -> more deterministic. Higher -> more variety.
        This is a lightweight way to add variety without a heavy generative model.
        """
        if not items:
            return ""
        # compute simple scores (use length as a proxy)
        scores = [max(1.0, float(len(s))) for s in items]
        # scale by temperature
        try:
            scaled = [math.exp((s) / max(1e-6, temperature * 10.0)) for s in scores]
        except OverflowError:
            scaled = [1.0 for _ in scores]
        total = sum(scaled)
        probs = [s / total for s in scaled]
        r = random.random()
        acc = 0.0
        for item, p in zip(items, probs):
            acc += p
            if r <= acc:
                return item
        return items[-1]

    # ----------------- response generators -----------------
    def _generate_time_response(self, entities: Dict[str, Any]) -> str:
        fmt = entities.get("format", "short")
        return self._sample_with_temperature(self.response_templates["time_response"], temperature=0.6).format(time=self.get_current_time(fmt))

    def _generate_weather_response(self, entities: Dict[str, Any]) -> str:
        location = entities.get("location", self.user_context.get("location"))
        period = entities.get("period", "اليوم")
        desc = self.get_weather(location, period)
        return self._sample_with_temperature(self.response_templates["weather_response"], temperature=0.6).format(location=location, period=period, description=desc)

    def _generate_calculation_response(self, entities: Dict[str, Any]) -> str:
        expr = entities.get("expression", "")
        if expr:
            try:
                result = safe_eval(expr)
                return self._sample_with_temperature(self.response_templates["calculation_response"], temperature=0.7).format(expression=expr, result=result)
            except Exception as e:
                logger.debug("safe_eval failed: %s", e)
                return "عذراً، لا أستطيع حل هذه المسألة: لا يبدو التعبير صالحًا"
        return "لم أتمكن من العثور على تعبير رياضي في سؤالك"

    def _generate_joke_response(self) -> str:
        # Use sampler to pick a joke template (avoids AttributeError)
        return self._sample_with_temperature(self.response_templates.get("joke_response", ["آسف، لا توجد نكات."]), temperature=0.85)

    def _generate_news_response(self) -> str:
        return self._sample_with_temperature(self.response_templates.get("news_response", ["لا توجد أخبار حالياً."]), temperature=0.7)

    def _generate_unknown_response(self) -> str:
        return self._sample_with_temperature(self.response_templates.get("unknown", ["أعتذر، لم أفهم."]), temperature=0.6)

    # ----------------- optional detailed analysis (rate-limited) -----------------
    def _maybe_generate_analysis(self, input_text: str, intent: str, entities: Dict[str, Any], meta: Dict[str, Any]) -> Optional[str]:
        verbosity = adapt.get_verbosity()
        if verbosity < 2:
            return None
        if meta.get("confidence", 1.0) >= 0.85 and verbosity == 2:
            return None
        if self._analysis_count >= self._max_analysis_per_session:
            return None
        self._analysis_count += 1

        parts = [
            "التحليل المنطقي:",
            f"- النية المتوقعة: {intent} (ثقة {meta.get('confidence', 0):.2f})",
        ]
        if entities:
            parts.append(f"- الكيانات: {entities}")
        else:
            parts.append("- لم تُكتشف كيانات مهمة.")
        age = self.profile.get("age")
        if age:
            parts.append(f"- ملاحظة: عمرك مسجل كـ {age} — سأحاول تكييف الشرح.")
        if adapt.get_verbosity() >= 3:
            parts.append("خطوات قابلة للتنفيذ: راجع data/manual_labels.jsonl و أعد التدريب بعد جمع أمثلة.")
        return "\n".join(parts)

    # ----------------- main respond -----------------
    def respond(self, input_text: str, ask_feedback: bool = True) -> Tuple[str, Dict[str, Any]]:
        """
        Main handler that returns (response_text, meta).
        meta includes intent, confidence, entities, active_learning flag.
        """
        ts = datetime.datetime.utcnow().isoformat()
        # preprocess once and keep consistency
        processed = self.nlu.preprocess_text(input_text)
        self.update_context(input_text, role="user", processed_text=processed)

        # detect intent (some NLU may want raw text, so fallback)
        try:
            intent, confidence = self.nlu.detect_intent(processed)
        except TypeError:
            intent, confidence = self.nlu.detect_intent(input_text)
        confidence = float(confidence or 0.0)
        confidence = max(0.0, min(1.0, confidence))

        entities = self.nlu.extract_entities(processed, intent)
        meta: Dict[str, Any] = {
            "ts": ts,
            "session_id": self.session_id,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "active_learning": False
        }

        # dispatch to generators
        try:
            if intent == "greeting":
                response = self._sample_with_temperature(self.response_templates["greeting"], temperature=0.7)
            elif intent == "farewell":
                response = self._sample_with_temperature(self.response_templates["farewell"], temperature=0.7)
            elif intent == "how_are_you":
                response = self._sample_with_temperature(self.response_templates["how_are_you"], temperature=0.6)
            elif intent == "time_inquiry":
                response = self._generate_time_response(entities)
            elif intent == "weather_inquiry":
                response = self._generate_weather_response(entities)
            elif intent == "name_inquiry":
                response = f"أنا روبوت مساعدك. وسأتعرف عليك أيضًا — أنت {self.get_display_name()}."
            elif intent == "joke_request":
                response = self._generate_joke_response()
            elif intent == "news_request":
                response = self._generate_news_response()
            elif intent == "calculation":
                response = self._generate_calculation_response(entities)
            else:
                response = self._generate_unknown_response()
        except Exception as e:
            logger.exception("Exception while generating response")
            response = "عذراً، حدث خطأ أثناء توليد الرد."

        # append bot response to context
        self.update_context(response, role="bot", processed_text=self.nlu.preprocess_text(response))

        # structured log entry
        log_entry = {
            "ts": ts,
            "session_id": self.session_id,
            "user_text": input_text,
            "processed_text": processed,
            "bot_text": response,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "context_snapshot": list(self.user_context["history"])
        }
        try:
            write_log_entry(log_entry)
        except Exception:
            logger.debug("Failed to write conversation log (nonfatal)")

        # set active learning flag if low confidence
        if confidence < self.active_learning_threshold:
            meta["active_learning"] = True

        # maybe attach analysis
        analysis = self._maybe_generate_analysis(input_text, intent, entities, meta)
        final_response = response
        if analysis:
            final_response = f"{response}\n\n{analysis}"

        # pick emoji using sentiment (emoji_picker handles neutral)
        try:
            sentiment = self.user_context.get("sentiment", "neutral")
            emoji_prob = adapt.get_emoji_prob()
            emoji = pick_emoji(sentiment, include_analytic=(adapt.get_verbosity() >= 3), prob=emoji_prob)
            if emoji:
                final_response = f"{final_response} {emoji}"
        except Exception:
            logger.debug("emoji picking failed (nonfatal)")

        # metrics logging (optional)
        if _HAS_METRICS:
            try:
                success = confidence >= 0.7
                log_interaction(intent, confidence, success, feedback=None)
            except Exception:
                logger.debug("metric logging failed (nonfatal)")

        return final_response, meta
