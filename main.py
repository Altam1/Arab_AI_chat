# main.py
"""
Cleaned & fixed main for ArabicAI
- Organized imports
- Fixed misplaced continue (the previous syntax error)
- Moved backup & online-fetch commands INSIDE REPL loop
- Defensive imports: if optional modules missing, commands are disabled
- Clear Arabic comments for maintainability
- Logging, graceful shutdown, CLI preserved
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import signal
import sys
from pathlib import Path
from typing import Iterable, List, Optional

# core modules (required)
from ai_core_basics import basics01
from profile_manager import ensure_profile_interactive, load_profile
import adaptive_learning as adapt
import re
from static_analyzer import analyze_files, print_report
from utils import append_feedback_to_last_log, prompt_input

# utility backup (created earlier in guide)
from backup_utils import timestamped_backup
from utils import normalize_arabic_text

# Optional features: online learning & metrics
# If those modules are not available, we disable related commands gracefully.
_has_online = True
_has_metrics = True
try:
    from online_learning.online_fetcher import fetch_paragraphs
    from online_learning.labeler import label_texts
    from online_learning.feedback_manager import append_examples
except Exception:
    _has_online = False

try:
    from metrics.metrics import log_examples_added, log_interaction
except Exception:
    _has_metrics = False

# default files for static analysis
DEFAULT_FILES = [
    "main.py",
    "ai_core_basics.py",
    "nlu_module.py",
    "utils.py",
    "retrain_intent.py",
]

# i18n-ready messages (you can expand)
MESSAGES = {
    "greeting_age": "مرحباً {name}! عمرك مُسجّل كـ {age}. سأكون مبادراً في الأسئلة وسأعطيك تحليلات منطقية.",
    "greeting_no_age": "مرحباً {name}! يمكنك لاحقاً إعطاءي عمرك لأخصص الردود أكثر.",
    "startup": "جاري تحميل نموذج اللغة العربية (offline)...\nالنموذج جاهز! يمكنك البدء في المحادثة.",
    "help_header": "\nالأوامر المتاحة:",
}

logger = logging.getLogger("assistant")


def configure_logging(level: int = logging.INFO, logfile: Optional[Path] = None) -> None:
    """Configure logger: console + rotating file (if logfile provided)."""
    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if logfile:
        fh = logging.handlers.RotatingFileHandler(str(logfile), maxBytes=5 * 1024 * 1024, backupCount=3)
        fh.setFormatter(formatter)
        logger.addHandler(fh)


def resolve_files(file_list: Iterable[str]) -> List[str]:
    """Return only existing files from file_list to avoid analyzer errors."""
    paths: List[str] = []
    for f in file_list:
        p = Path(f)
        if p.exists():
            paths.append(str(p))
        else:
            logger.debug("Skipping missing file: %s", f)
    return paths


def analyze_project(files: Iterable[str]) -> None:
    """Run static analyzer after validating files exist."""
    files_to_check = resolve_files(files)
    if not files_to_check:
        logger.warning("No files found to analyze. Check file list or current working directory.")
        return
    try:
        report = analyze_files(files_to_check)
        print_report(report)
    except FileNotFoundError as e:
        logger.exception("Static analyzer required files not found: %s", e)
    except Exception:
        logger.exception("Static analyzer failed")


class GracefulExit(SystemExit):
    """Used to trigger graceful shutdown from signal handler."""
    pass


def _signal_handler(signum, frame) -> None:  # pragma: no cover - platform-specific
    logger.info("Received signal %s, exiting...", signum)
    raise GracefulExit


def interactive_loop(ai, files_for_analysis: Iterable[str]) -> None:
    """
    Main REPL loop.
    - All commands handled here.
    - 'backup' and 'fetch_online' handled inside the loop (fixed placement).
    """
    print("=" * 60)
    name = ai.get_display_name()
    age = ai.profile.get("age")
    if age:
        print(MESSAGES["greeting_age"].format(name=name, age=age))
    else:
        print(MESSAGES["greeting_no_age"].format(name=name))
    print("اكتب 'مساعدة' لرؤية الأوامر، أو 'حلل المشروع' لتشغيل المُحلّل الثابت.")
    print("=" * 60)
    print(MESSAGES["startup"])

    # REPL
    while True:
        try:
            user_input = prompt_input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+D / Ctrl+C
            print("\nتم إيقاف البرنامج بواسطة المستخدم")
            break

        if not user_input:
            continue

        cmd = user_input.strip()
        lower_cmd = cmd.lower()

        # 1) Exit commands
        if lower_cmd in {"خروج", "وداعاً", "مع السلامة", "bye", "quit"}:
            try:
                # ask AI to respond to goodbye (ask_feedback False so it won't prompt)
                response, meta = ai.respond(user_input, ask_feedback=False)
            except Exception:
                logger.exception("Error while generating exit response")
                response, meta = "", {}

            if response:
                print("\nروبوت:", response)

            # short feedback on exit
            try:
                feedback = prompt_input("هل كان الرد مفيداً؟ (نعم/لا) [اضغط Enter لتخطي]: ").strip()
                if feedback:
                    append_feedback_to_last_log(feedback)
                    adapt.register_feedback(feedback)
            except Exception:
                logger.exception("Failed to register feedback during exit flow")

            print("إلى اللقاء!")
            break

        # 2) Help
        if cmd == "مساعدة":
            print(MESSAGES["help_header"])
            print("- الوقت: معرفة الوقت الحالي")
            print("- الطقس [المدينة]: معرفة حالة الطقس")
            print("- نكتة: الحصول على نكتة مضحكة")
            print("- أخبار: الحصول على آخر الأخبار")
            print("- احسب [تعبير]: حل مسألة رياضية")
            print("- حلل المشروع: شغّل static analyzer على الملفات المحددة")
            print("- تعلم من الويب: جلب أمثلة تلقائيًا من رابط محدد (إن كان متاحًا)")
            print("- backup (نسخ احتياطي): عمل نسخة احتياطية من بيانات التدريب المحلية")
            print("- كيف حالك | ما اسمك | خروج")
            continue

        # 3) Static analysis command
        if cmd == "حلل المشروع":
            analyze_project(files_for_analysis)
            continue

        # 4) Backup command (timestamped copy of manual labels & conversations)
        if cmd in {"backup", "نسخ احتياطي"}:
            ml_path = "data/manual_labels.jsonl"
            conv_path = "data/conversations.jsonl"
            made = []
            for p in (ml_path, conv_path):
                dst = timestamped_backup(p, "backups")
                if dst:
                    made.append(dst)
            if made:
                print("✅ Backup created:\n- " + "\n- ".join(made))
            else:
                print("ℹ️ Nothing to back up yet (files not found).")
            continue

        # 5) Online fetch & learn (optional feature)
        if cmd in {"تعلم من الويب", "fetch_online"}:
            if not _has_online:
                print("ميزة التعلم من الويب غير مُفعَّلة (الملفات المطلوبة غير موجودة).")
                continue
            url = prompt_input("ضع الرابط (URL) الذي تريد التعلم منه: ").strip()
            if not url:
                print("URL is required.")
                continue
            try:
                print("⏳ Fetching…")
                texts = fetch_paragraphs(url)
                examples = label_texts(texts)
                added = append_examples(examples)
                if _has_metrics:
                    try:
                        log_examples_added(url, added)
                    except Exception:
                        logger.debug("metric logging failed for examples_added")
                print(f"✅ Added {added} examples to data/manual_labels.jsonl")
                # backup immediately after
                dst = timestamped_backup("data/manual_labels.jsonl", "backups")
                if dst:
                    print(f"🗂  Backup saved: {dst}")
            except Exception as e:
                logger.exception("fetch_online failed")
                print(f"❌ Failed: {e}")
            continue

        # 6) Default: ask AI to respond
        try:
            response, meta = ai.respond(user_input, ask_feedback=False)
        except Exception:
            logger.exception("AI respond failed for input: %s", user_input)
            print("عذراً، حدث خطأ أثناء توليد الرد. حاول مرة أخرى.")
            continue

        print("\n:> ", response)

        # immediate short feedback that affects adaptive behavior
        try:
            fb = prompt_input("هل كان الرد مفيداً؟ (نعم/لا) [اضغط Enter لتخطي]: ").strip()
            if fb:
                append_feedback_to_last_log(fb)
                adapt.register_feedback(fb)
        except Exception:
            logger.exception("Failed to handle feedback")

        # 7) active learning: ask for correction if needed
        try:
            if bool(meta.get("active_learning", False)):
                print("يبدو أنني غير واثق من نيتك (ثقة منخفضة).")
                correction = prompt_input(
                    "إن كان التوقع غير صحيحا، اكتب النية الصحيحة (مثال: weather_inquiry) أو اضغط Enter لتخطي: "
                ).strip()
                if correction:
                    ai.nlu.record_manual_label(user_input, correction)
                    print("شكراً! سأنقح توقعاتي لاحقًا عند إعادة التدريب.")
        except Exception:
            logger.exception("Active learning correction flow failed")


def main(argv: Optional[List[str]] = None) -> int:
    """Entrypoint for the application. Returns an exit code."""
    parser = argparse.ArgumentParser(description="Interactive Arabic language assistant")
    parser.add_argument("--analyze", action="store_true", help="Run static analysis and exit")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES, help="Files to analyze")
    parser.add_argument("--logfile", default="assistant.log", help="Log file path")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)

    configure_logging(logging.DEBUG if args.debug else logging.INFO, logfile=Path(args.logfile))

    # graceful shutdown signals
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _signal_handler)
        except Exception:
            logger.debug("Could not register handler for %s", sig)

    # instantiate AI
    try:
        ai = basics01()
    except Exception:
        logger.exception("Failed to initialize AI core")
        return 2

    # profile setup (interactive)
    try:
        ensure_profile_interactive(prompt_input)
        profile = load_profile() or {}
        if not isinstance(profile, dict):
            logger.warning("Profile loader returned unexpected type: %s", type(profile))
            profile = {}
        ai.profile.update(profile)
    except Exception:
        logger.exception("Profile setup failed")

    # if only analysis requested
    if args.analyze:
        analyze_project(args.files)
        return 0

    # run REPL
    try:
        interactive_loop(ai, args.files)
    except GracefulExit:
        logger.info("Graceful exit triggered")
    except Exception:
        logger.exception("Unhandled exception in main loop")
        # try to produce additional static analysis info to help debug
        try:
            analyze_project(args.files)
        except Exception:
            logger.debug("Ignoring analyzer failure while handling main exception")
        return 1
    finally:
        # optional cleanup
        try:
            close_fn = getattr(ai, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            logger.exception("Error while closing AI instance")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
