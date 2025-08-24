# profile_manager.py
"""
Profile manager for the ArabicAI project.

- Safe read/write (UTF-8)
- Atomic save (write temp -> replace)
- Uses timezone-aware ISO timestamps
- Interactive prompt helper to fill name/age with optional silent defaults
"""

from __future__ import annotations

from pathlib import Path
import json
from datetime import datetime, timezone
from typing import Callable, Dict, Optional, Any

PROFILE_FILE = Path("user_profile.json")  # or "data/user_profile.json" if you prefer subfolder


def _now_iso() -> str:
    """Return current UTC timestamp as ISO string."""
    return datetime.now(timezone.utc).isoformat()


def load_profile() -> Dict[str, Any]:
    """Load profile JSON (returns empty dict on error or missing file)."""
    try:
        if PROFILE_FILE.exists():
            text = PROFILE_FILE.read_text(encoding="utf-8")
            if not text.strip():
                return {}
            return json.loads(text)
    except Exception:
        # Fail softly: return empty profile
        return {}
    return {}


def save_profile(profile: Dict[str, Any], *, backup: bool = False) -> None:
    """
    Save profile dict to PROFILE_FILE atomically (UTF-8).
    If backup=True, create a timestamped backup alongside the file.
    """
    try:
        PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
        p = dict(profile)  # copy to avoid mutating caller
        p["updated_at"] = _now_iso()
        # write to temp then replace to be atomic
        tmp = PROFILE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(PROFILE_FILE)
        if backup:
            # optional tiny backup (filename contains timestamp)
            bak = PROFILE_FILE.with_name(PROFILE_FILE.stem + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + PROFILE_FILE.suffix)
            bak.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        # Do not raise in production flow — caller can log the exception.
        raise


def ensure_profile_interactive(prompt_fn: Callable[[str], str], silent_defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Ensure profile contains at least name/age.
    prompt_fn: function(prompt_text) -> str (e.g., utils.prompt_input)
    silent_defaults: optional dict of defaults to apply without prompting.
    Returns the profile (possibly updated).
    """
    profile = load_profile() or {}
    if silent_defaults:
        for k, v in silent_defaults.items():
            profile.setdefault(k, v)

    # ask name if missing
    if not profile.get("name"):
        try:
            name = prompt_fn("مرحباً — ما اسمك؟ (أدخل الاسم أو اضغط Enter لتخطي): ").strip()
            if name:
                profile["name"] = name
        except Exception:
            # If prompt_fn fails (e.g., in non-interactive environment), skip
            pass

    # ask age if missing
    if not profile.get("age"):
        try:
            age_raw = prompt_fn("كم عمرك؟ (أدخل رقماً أو اضغط Enter لتخطي): ").strip()
            if age_raw:
                # allow integer conversion, otherwise keep original string
                if age_raw.isdigit():
                    profile["age"] = int(age_raw)
                else:
                    try:
                        # try float -> int
                        v = int(float(age_raw))
                        profile["age"] = v
                    except Exception:
                        profile["age"] = age_raw
        except Exception:
            pass

    # Confirm persist
    try:
        if profile and not profile.get("_persist_confirmed"):
            c = prompt_fn("هل تريد حفظ هذه البيانات محلياً بحيث أتعرف عليك في المرات القادمة؟ (نعم/لا) [نعم]: ").strip().lower()
            if c in ("", "نعم", "y", "yes"):
                profile["_persist_confirmed"] = True
                # Save (raise any file errors to caller)
                try:
                    save_profile(profile, backup=False)
                except Exception:
                    # If save fails, still return profile to in-memory use
                    pass
    except Exception:
        # if prompt_fn fails, just return whatever we have (nonfatal)
        pass

    return profile
