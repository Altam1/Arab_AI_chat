# static_analyzer.py
"""
Static analyzer (improved replacement for a minimal stub).

Features:
- analyze_files(paths): accepts paths, globs, directories; returns list of file reports (dicts)
- checks: existence, readable, encoding, size, line counts, blank/comment/code lines,
  trailing-whitespace, long-lines, TODO/FIXME, syntax_ok (ast.parse), syntax_error message,
  number of functions/classes/imports, basic unused-import detection, simple complexity score
- print_report(report, pretty=True, json=False): prints human-friendly summary or JSON
- CLI: analyze paths (supports globs), output JSON with --json
- No external dependencies (pure stdlib). Optional nicer checks can be plugged later.
"""
from typing import List, Dict, Any, Iterable, Optional, Tuple
from pathlib import Path
import ast
import sys
import io
import json
import re
import os

# Configuration
DEFAULT_MAX_LINE_LENGTH = 120
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB: skip huge files by default
TEXT_SAMPLE_BYTES = 4096

# Helper regex
_RE_TODO = re.compile(r'\b(TODO|FIXME|XXX)\b', re.IGNORECASE)
_RE_SHEBANG = re.compile(r'^#!')
_RE_CODING = re.compile(r'coding[:=]\s*([-\w.]+)')

# ----------------------- Core analysis functions -----------------------
def _read_text_file(path: Path) -> Tuple[Optional[str], Optional[str]]:
    """
    Attempt to read a file as text. Try utf-8 first, then latin-1 fallback.
    Returns (text, used_encoding) or (None, None) if file can't be read as text.
    """
    try:
        b = path.read_bytes()
    except Exception as e:
        return None, f"read_error:{e}"

    # Quick binary detection: look for null bytes
    if b'\x00' in b[:TEXT_SAMPLE_BYTES]:
        return None, "binary"

    for enc in ("utf-8", "latin-1"):
        try:
            text = b.decode(enc)
            return text, enc
        except Exception:
            continue
    return None, "undecodable"

def _analyze_ast_metrics(text: str) -> Dict[str, Any]:
    """
    Parse AST and collect basic metrics: syntax_ok, syntax_error, n_functions, n_async_functions,
    n_classes, imports list, used_names, unused_imports (approx), complexity_by_function.
    """
    out: Dict[str, Any] = {
        "syntax_ok": True,
        "syntax_error": None,
        "n_functions": 0,
        "n_async_functions": 0,
        "n_classes": 0,
        "imports": [],  # list of imported names
        "unused_imports": [],  # approximate
        "complexity_by_function": {},  # name -> simple complexity int
    }
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        out["syntax_ok"] = False
        out["syntax_error"] = {"msg": e.msg, "lineno": e.lineno, "offset": e.offset}
        return out
    # visitors
    class Analyzer(ast.NodeVisitor):
        def __init__(self):
            self.imported = set()
            self.used = set()
            self.func_complex = {}
            self.current_func = None

        def visit_Import(self, node):
            for n in node.names:
                # take top-level name
                name = n.asname or n.name.split('.')[0]
                self.imported.add(name)
            self.generic_visit(node)

        def visit_ImportFrom(self, node):
            for n in node.names:
                name = n.asname or n.name
                self.imported.add(name)
            self.generic_visit(node)

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load):
                self.used.add(node.id)
            self.generic_visit(node)

        def visit_FunctionDef(self, node):
            self.func_complex[node.name] = 1  # baseline complexity
            prev = self.current_func
            self.current_func = node.name
            # count complexity by traversing inner nodes
            for child in ast.walk(node):
                if isinstance(child, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.And, ast.Or, ast.BoolOp)):
                    self.func_complex[node.name] += 1
            self.current_func = prev

        def visit_AsyncFunctionDef(self, node):
            self.func_complex[node.name] = 1
            prev = self.current_func
            self.current_func = node.name
            for child in ast.walk(node):
                if isinstance(child, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.And, ast.Or, ast.BoolOp)):
                    self.func_complex[node.name] += 1
            self.current_func = prev

        def visit_ClassDef(self, node):
            self.generic_visit(node)

    a = Analyzer()
    a.visit(tree)

    out["n_functions"] = sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    out["n_async_functions"] = sum(1 for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef))
    out["n_classes"] = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
    out["imports"] = sorted(list(a.imported))
    # approximate unused imports: imported names not present in used set
    out["unused_imports"] = sorted([n for n in a.imported if n not in a.used])
    out["complexity_by_function"] = a.func_complex
    # simple avg complexity metric
    complexities = list(a.func_complex.values())
    out["avg_function_complexity"] = (sum(complexities) / len(complexities)) if complexities else 0.0
    return out

def analyze_single_file(path: Path, max_line_length: int = DEFAULT_MAX_LINE_LENGTH, max_file_bytes: int = MAX_FILE_BYTES) -> Dict[str, Any]:
    """
    Analyze a single file and return a report dict.
    """
    report: Dict[str, Any] = {"file": str(path)}
    if not path.exists():
        report["ok"] = False
        report["issue"] = "file_missing"
        return report
    if not path.is_file():
        report["ok"] = False
        report["issue"] = "not_a_file"
        return report

    try:
        size = path.stat().st_size
    except Exception as e:
        report.update({"ok": False, "issue": "stat_error", "stat_error": str(e)})
        return report
    report["size_bytes"] = size
    if size > max_file_bytes:
        report.update({"ok": True, "skipped": True, "reason": "file_too_large"})
        return report

    text, enc = _read_text_file(path)
    if text is None:
        report.update({"ok": False, "issue": "binary_or_unreadable", "detail": enc})
        return report

    report["encoding"] = enc
    lines = text.splitlines()
    report["n_lines"] = len(lines)
    blank = 0
    comment = 0
    todo_fixme = 0
    trailing_whitespace = 0
    long_lines = 0
    long_line_examples: List[Tuple[int, int, str]] = []
    # examine lines
    for i, ln in enumerate(lines, start=1):
        s = ln.strip()
        if not s:
            blank += 1
        if s.startswith("#"):
            comment += 1
        if _RE_TODO.search(ln):
            todo_fixme += 1
        if ln.rstrip("\n").rstrip("\r") != ln:
            # unlikely, but handle CRLF etc.
            pass
        if ln.endswith(" ") or ln.endswith("\t"):
            trailing_whitespace += 1
        if len(ln) > max_line_length:
            long_lines += 1
            if len(long_line_examples) < 3:
                # store (line_no, len, snippet)
                long_line_examples.append((i, len(ln), ln[:200]))

    report.update({
        "blank_lines": blank,
        "comment_lines": comment,
        "todo_fixme_count": todo_fixme,
        "trailing_whitespace_count": trailing_whitespace,
        "long_lines_count": long_lines,
        "long_line_examples": long_line_examples,
        "shebang": bool(lines and _RE_SHEBANG.match(lines[0])),
    })

    # check for coding cookie per PEP263 in first two lines
    coding = None
    for ln in lines[:2]:
        m = _RE_CODING.search(ln)
        if m:
            coding = m.group(1)
            break
    if coding:
        report["coding_cookie"] = coding

    # AST-based metrics + syntax check (only for .py)
    if path.suffix == ".py":
        ast_metrics = _analyze_ast_metrics(text)
        report.update(ast_metrics)
    else:
        report["syntax_ok"] = None

    report["ok"] = True
    return report

# analyze_files: accepts a sequence of paths or globs and returns aggregated report list
def analyze_files(file_paths: Iterable[str], max_line_length: int = DEFAULT_MAX_LINE_LENGTH, max_file_bytes: int = MAX_FILE_BYTES) -> List[Dict[str, Any]]:
    resolved_files: List[Path] = []
    for fp in file_paths:
        # expand globs
        p = Path(fp)
        if any(ch in fp for ch in "*?[]{}"):
            resolved_files.extend([p2 for p2 in Path(".").glob(fp)])
        elif p.is_dir():
            # walk directory for .py files by default
            for p2 in p.rglob("*.py"):
                resolved_files.append(p2)
        else:
            resolved_files.append(p)

    # deduplicate and preserve order
    seen = set()
    unique = []
    for p in resolved_files:
        sp = str(p)
        if sp not in seen:
            seen.add(sp)
            unique.append(p)

    reports: List[Dict[str, Any]] = []
    for p in unique:
        reports.append(analyze_single_file(p, max_line_length=max_line_length, max_file_bytes=max_file_bytes))
    return reports

# Pretty printing / reporting
def print_report(report: List[Dict[str, Any]], pretty: bool = True, json_out: bool = False, summary: bool = True) -> None:
    """
    Print the report list to stdout. If json_out True prints JSON and returns.
    pretty: human friendly text output
    summary: include aggregated counts
    """
    if json_out:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    # pretty output
    total = len(report)
    missing = sum(1 for r in report if r.get("issue") == "file_missing")
    skipped = sum(1 for r in report if r.get("skipped"))
    syntax_errors = sum(1 for r in report if r.get("syntax_ok") is False)
    unused_imports_total = sum(len(r.get("unused_imports", [])) for r in report if r.get("unused_imports"))

    for r in report:
        fname = r.get("file")
        if r.get("issue"):
            print(f"File: {fname}: ISSUE={r['issue']}")
            continue
        if r.get("skipped"):
            print(f"File: {fname}: SKIPPED ({r.get('reason')}) size={r.get('size_bytes')}")
            continue
        # concise one-line summary
        parts = [f"File: {fname}", f"lines={r.get('n_lines', '?')}", f"size={r.get('size_bytes', '?')}B"]
        if r.get("syntax_ok") is False:
            parts.append("SYNTAX_ERROR")
        if r.get("trailing_whitespace_count", 0):
            parts.append(f"trailing_ws={r['trailing_whitespace_count']}")
        if r.get("long_lines_count", 0):
            parts.append(f"long_lines={r['long_lines_count']}")
        if r.get("todo_fixme_count", 0):
            parts.append(f"todos={r['todo_fixme_count']}")
        if r.get("unused_imports"):
            parts.append(f"unused_imports={len(r['unused_imports'])}")
        print(", ".join(parts))
        # optional details
        if pretty:
            if r.get("long_line_examples"):
                for ln, l, snippet in r["long_line_examples"]:
                    print(f"  Long line {ln} len={l}: {snippet!r}")
            if r.get("syntax_ok") is False:
                print(f"  Syntax error: {r.get('syntax_error')}")
            if r.get("unused_imports"):
                print(f"  Unused imports (approx): {r.get('unused_imports')}")
    if summary:
        print("\nSummary:")
        print(f"  files analyzed: {total}")
        print(f"  missing: {missing}")
        print(f"  skipped (large/binary): {skipped}")
        print(f"  syntax errors: {syntax_errors}")
        print(f"  total unused imports (approx): {unused_imports_total}")

# -------------------- CLI --------------------
def _cli_main(argv: Optional[List[str]] = None):
    import argparse
    parser = argparse.ArgumentParser(description="Static analyzer for Python files (simple, no external deps).")
    print("##############################################################")
    parser.add_argument(
        "paths",
        nargs="*",
        default=[r"D:\Python\PythonProject\ArabicAI"],
        help="Files, directories, or globs to analyze (default: current directory)"
    )
    print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
    parser.add_argument("--max-line", type=int, default=DEFAULT_MAX_LINE_LENGTH, help="Max allowed line length")
    parser.add_argument("--max-bytes", type=int, default=MAX_FILE_BYTES, help="Skip files larger than this many bytes")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args(argv)

    report = analyze_files(args.paths, max_line_length=args.max_line, max_file_bytes=args.max_bytes)
    print_report(report, pretty=True, json_out=args.json)

if __name__ == "__main__":
    _cli_main()
