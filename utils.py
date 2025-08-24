# utils.py
"""
Improved utils module.

- safe_eval(expr): safe arithmetic evaluation with AST validation, node count limit,
  exponent/result magnitude limits, Arabic-Indic digit support and symbol normalization.
- write_log_entry(entry): atomic append (with fsync) and optional portalocker-based lock.
- append_feedback_to_last_log(feedback): robust, atomic update of last JSONL line; on corrupt
  last-line the whole log is backed up and no destructive change is made.
- prompt_input(prompt_text): wrapped input with exception handling.

Optional: install portalocker for cross-process locking:
    pip install portalocker
"""
 # utils.py
import re

import ast
import operator as op
import json
import datetime
import os
from pathlib import Path
import tempfile
import logging
from typing import Any, Tuple, Optional
from datetime import datetime, timezone
from datetime import datetime, timezone
datetime.now(timezone.utc).isoformat()
logger = logging.getLogger(__name__)

# Try optional portalocker for file locking
try:
    import portalocker  # type: ignore
    PORTALOCKER_AVAILABLE = True
except Exception:
    PORTALOCKER_AVAILABLE = False

LOG_FILE = "conversations.jsonl"

# ---------------- Safe eval configuration ----------------
SAFE_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}

# Limits to avoid DoS / huge numeric results
MAX_AST_NODES = 300            # maximum number of AST nodes allowed
MAX_EXPONENT_ABS = 20          # disallow huge exponents like 2**100000
MAX_RESULT_ABS = 1e12          # arbitrary cap for numeric results magnitude


# ------------------ AST evaluation helpers ------------------
def _count_ast_nodes(node: ast.AST) -> int:
    """Count nodes in AST subtree (defensive)."""
    count = 1
    for child in ast.iter_child_nodes(node):
        count += _count_ast_nodes(child)
    return count

def normalize_arabic_text(text: str) -> str:
    if not text:
        return ""
    s = text
    s = re.sub(r"[إأآا]", "ا", s)
    s = s.replace("ى", "ي")
    s = re.sub(r"ـ+", "", s)
    s = re.sub(r'[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]', '', s)
    s = re.sub(r'[؟?،,.;:!()\[\]{}"\']', ' ', s)
    return " ".join(s.split()).strip()

def _eval_ast(node: ast.AST) -> float:
    """
    Recursively evaluate allowed AST nodes. Raise ValueError for disallowed nodes.
    Allowed nodes: Expression, BinOp, UnaryOp, Constant/Num.
    """
    # Constants (Python 3.8+)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Unsupported constant type in expression")

    # Older Python numeric node: avoid referencing ast.Num directly to silence deprecation warnings
    if node.__class__.__name__ == "Num":  # fallback for older AST node type
        return getattr(node, "n", None)

    if isinstance(node, ast.BinOp):
        # left and right
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError("Unsupported operator")
        # Extra safety for exponent operator:
        if op_type is ast.Pow:
            # right must be reasonably small
            if abs(right) > MAX_EXPONENT_ABS:
                raise ValueError("exponent too large")
        result = SAFE_OPERATORS[op_type](left, right)
        # check magnitude
        if abs(result) > MAX_RESULT_ABS:
            raise ValueError("result magnitude too large")
        return result

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError("Unsupported unary operator")
        val = _eval_ast(node.operand)
        result = SAFE_OPERATORS[op_type](val)
        if abs(result) > MAX_RESULT_ABS:
            raise ValueError("result magnitude too large")
        return result

    # Disallow names, calls, attributes, comprehensions, etc.
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _normalize_expression(expr: str) -> str:
    """Normalize common unicode symbols and Arabic-Indic digits and whitespace."""
    if not isinstance(expr, str):
        raise ValueError("expression must be a string")
    s = expr.strip()
    # common symbol replacements
    s = s.replace("×", "*").replace("×", "*").replace("÷", "/").replace(",", ".")
    s = s.replace("^", "**")  # allow caret as power
    # Arabic-Indic digits
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    # collapse multiple spaces
    s = " ".join(s.split())
    return s


def safe_eval(expr: str) -> float:
    """
    Safely evaluate a numeric expression (supports + - * / ** % parentheses).
    Raises ValueError on invalid/malicious input or resource-limit triggers.

    Examples:
        safe_eval("5 * (3 + 2)")
        safe_eval("٥ × ٤ + ٢")  # Arabic-Indic digits supported
    """
    s = _normalize_expression(expr)

    # quick allowed-by-regex check -> optional but helps early rejection
    # Accept digits, operators, parentheses, decimal dot, whitespace
    import re
    if not re.match(r'^[0-9\.\+\-\*\/\%\(\)\s\*]+$', s):
        raise ValueError("expression contains invalid characters")

    try:
        node = ast.parse(s, mode='eval').body
    except SyntaxError as e:
        raise ValueError("invalid expression syntax")

    # Node count limit
    node_count = _count_ast_nodes(node)
    if node_count > MAX_AST_NODES:
        raise ValueError("expression too complex")

    # Walk AST to ensure there are no name or call nodes
    for n in ast.walk(node):
        if isinstance(n, (ast.Call, ast.Name, ast.Attribute, ast.Subscript, ast.Lambda, ast.DictComp, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            raise ValueError("expression contains disallowed constructs")

    # Evaluate using the safe evaluator
    try:
        val = _eval_ast(node)
        return val
    except ValueError as e:
        # propagate friendly message
        raise ValueError(str(e))
    except Exception as e:
        # log full internal error and give generic message
        logger.exception("Unexpected error evaluating expression")
        raise ValueError("failed to evaluate expression")


# ------------------ Logging utilities ------------------
def _ensure_log_parent(path: Path) -> None:
    parent = path.parent
    if parent and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)


def write_log_entry(entry: dict) -> None:
    """
    Append a JSON line atomically to LOG_FILE.
    Uses fsync to reduce risk of partial writes. If portalocker available,
    obtains an exclusive lock while writing.
    """
    path = Path(LOG_FILE)
    _ensure_log_parent(path)
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    try:
        # Open in binary to control fsync reliably
        with open(path, "ab") as f:
            if PORTALOCKER_AVAILABLE:
                portalocker.lock(f, portalocker.LockFlags.EXCLUSIVE)
            f.write(line.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
            if PORTALOCKER_AVAILABLE:
                portalocker.unlock(f)
    except Exception:
        logger.exception("Failed to write log entry; entry may not be recorded.")


def _read_last_line_bytes(path: Path, tail_size: int = 65536) -> Optional[bytes]:
    """
    Efficiently read the last line bytes of a file.
    Returns None if file is empty.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            filesize = f.tell()
            if filesize == 0:
                return None
            read_size = min(tail_size, filesize)
            # seek to near end and read
            f.seek(filesize - read_size)
            data = f.read(read_size)
            # find last newline
            idx = data.rstrip(b"\n").rfind(b"\n")
            if idx == -1:
                # whole chunk is last line
                last = data
            else:
                last = data[idx+1:]
            return last
    except Exception:
        logger.exception("Failed to read last line bytes")
        return None


def _backup_corrupt_log(path: Path) -> Optional[Path]:
    """Move current log to a timestamped corrupt backup."""
    try:
        ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_name(f"{path.name}.corrupt.{ts}")
        os.replace(str(path), str(backup))
        logger.warning(f"Backed up corrupt log to {backup}")
        return backup
    except Exception:
        logger.exception("Failed to backup corrupt log")
        return None


def append_feedback_to_last_log(feedback: str) -> bool:
    """
    Append 'feedback' and 'feedback_ts' to the last JSON line of the log file.
    Returns True on success, False if nothing changed (e.g., file missing or corrupt).
    Behavior:
      - If last line decodes as JSON, merges feedback into that object and writes atomically.
      - If last line is not valid JSON, the function backs up the entire log file and does NOT alter it.
    This avoids destroying existing data.
    """
    path = Path(LOG_FILE)
    if not path.exists():
        logger.warning("Log file does not exist; cannot append feedback.")
        return False

    # read last line bytes efficiently
    last_bytes = _read_last_line_bytes(path)
    if not last_bytes:
        logger.warning("Log file empty or unreadable; nothing to append.")
        return False

    try:
        last_line = last_bytes.decode("utf-8").rstrip("\n")
    except Exception:
        logger.exception("Failed to decode last line; backing up log and skipping feedback append.")
        _backup_corrupt_log(path)
        return False

    try:
        last_obj = json.loads(last_line)
    except Exception:
        # corrupt JSON last-line -> backup and do not modify
        logger.warning("Last log line is not valid JSON; backing up file and skipping modification.")
        _backup_corrupt_log(path)
        return False

    # modify last object
    last_obj["feedback"] = feedback
    last_obj["feedback_ts"] = datetime.now(timezone.utc).isoformat()
    new_last_line = json.dumps(last_obj, ensure_ascii=False) + "\n"

    # Now do an atomic replace: create temp file and copy everything except last line, then append new last line.
    try:
        # If portalocker available, lock file during read/replace
        if PORTALOCKER_AVAILABLE:
            # Read entire file while holding a shared lock, then write temp while holding exclusive lock
            with open(path, "rb+") as f:
                portalocker.lock(f, portalocker.LockFlags.EXCLUSIVE)
                # Rewind and get file size
                f.seek(0, os.SEEK_END)
                filesize = f.tell()
                # find where last line starts (search from end)
                # We will scan backwards in chunks to find the last newline
                chunk_size = 8192
                pos = filesize
                start_of_last = 0
                while pos > 0:
                    read_len = min(chunk_size, pos)
                    pos -= read_len
                    f.seek(pos)
                    chunk = f.read(read_len)
                    idx = chunk.rstrip(b"\n").rfind(b"\n")
                    if idx != -1:
                        start_of_last = pos + idx + 1
                        break
                # If not found, start_of_last remains 0 (whole file is last line)
                # create temp file in same directory
                dirpath = path.parent or Path(".")
                fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(dirpath))
                try:
                    with os.fdopen(fd, "wb") as tf:
                        # copy up to start_of_last
                        f.seek(0)
                        bytes_to_copy = start_of_last
                        while bytes_to_copy > 0:
                            chunk = f.read(min(8192, bytes_to_copy))
                            if not chunk:
                                break
                            tf.write(chunk)
                            bytes_to_copy -= len(chunk)
                        # write new last line
                        tf.write(new_last_line.encode("utf-8"))
                        tf.flush()
                        os.fsync(tf.fileno())
                    # replace
                    os.replace(tmp, str(path))
                finally:
                    try:
                        if os.path.exists(tmp):
                            os.remove(tmp)
                    except Exception:
                        pass
                portalocker.unlock(f)
                return True
        else:
            # Without portalocker: read+write temp (best-effort). Risk of race if concurrent writer exists.
            # We'll read the file in streaming mode to avoid memory blow for large files.
            dirpath = path.parent or Path(".")
            fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(dirpath))
            try:
                with open(path, "rb") as rf, os.fdopen(fd, "wb") as wf:
                    # find start of last line by scanning from end in chunks
                    rf.seek(0, os.SEEK_END)
                    filesize = rf.tell()
                    pos = filesize
                    start_of_last = 0
                    chunk_size = 8192
                    while pos > 0:
                        read_len = min(chunk_size, pos)
                        pos -= read_len
                        rf.seek(pos)
                        chunk = rf.read(read_len)
                        idx = chunk.rstrip(b"\n").rfind(b"\n")
                        if idx != -1:
                            start_of_last = pos + idx + 1
                            break
                    # copy everything before last line
                    rf.seek(0)
                    bytes_to_copy = start_of_last
                    while bytes_to_copy > 0:
                        chunk = rf.read(min(8192, bytes_to_copy))
                        if not chunk:
                            break
                        wf.write(chunk)
                        bytes_to_copy -= len(chunk)
                    # append new last line
                    wf.write(new_last_line.encode("utf-8"))
                    wf.flush()
                    os.fsync(wf.fileno())
                os.replace(tmp, str(path))
                return True
            finally:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except Exception:
                    pass
    except Exception:
        logger.exception("Failed to append feedback to last log line")
        return False


def prompt_input(prompt_text: str) -> str:
    """
    Wrapper around input() with safe fallback and logging.
    """
    try:
        return input(prompt_text)
    except EOFError:
        logger.info("prompt_input: EOFError, returning empty string")
        return ""
    except KeyboardInterrupt:
        logger.info("prompt_input: KeyboardInterrupt")
        raise
    except Exception:
        logger.exception("prompt_input: unexpected exception")
        return ""

# ------------------ Quick tests / examples ------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    # safe_eval tests
    print("safe_eval('5*3+2') ->", safe_eval("5*3+2"))
    print("safe_eval('٥ × ٤ + ٢') ->", safe_eval("٥ × ٤ + ٢"))
    try:
        print("safe_eval('2**10000') ->", safe_eval("2**10000"))
    except Exception as e:
        print("expected failure for huge exponent:", e)

    # write_log_entry and append_feedback demo
    entry = {"ts": datetime.now(timezone.utc).isoformat(), "user_text": "hello", "bot_text": "hi", "intent": "greeting", "confidence": 0.9}
    write_log_entry(entry)
    print("Wrote log entry; attempting to append feedback...")
    ok = append_feedback_to_last_log("نعم")
    print("append_feedback_to_last_log returned:", ok)

