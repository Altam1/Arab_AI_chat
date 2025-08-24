# online_learning/online_fetcher.py
from typing import List, Optional
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import logging

logger = logging.getLogger(__name__)

def _session_with_retries(total_retries=3, backoff=0.3, verify=True, proxies: Optional[dict]=None):
    s = requests.Session()
    retries = Retry(total=total_retries, backoff_factor=backoff,
                    status_forcelist=[429,500,502,503,504],
                    allowed_methods=frozenset(['GET','POST']))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.headers.update({"User-Agent": "Mozilla/5.0 (compatible; ArabicAI/1.0)"})
    if proxies:
        s.proxies.update(proxies)
    s.verify = verify
    return s

def _looks_like_mojibake(s: str) -> bool:
    """Heuristic: many sequences like 'Ø' 'Ù' 'Â' typically indicate UTF-8 decoded as latin-1."""
    if not s:
        return False
    cnt = s.count("Ø") + s.count("Ù") + s.count("Â")
    # if there are several such chars or proportion is significant
    return cnt >= 2 or (cnt > 0 and cnt / max(1, len(s)) > 0.02)

def _repair_mojibake(s: str) -> str:
    """
    Try to repair common mojibake patterns:
      1) assume s was bytes UTF-8 decoded as latin-1 -> do encode latin-1 -> decode utf-8
      2) fallback: try cp1256 (Windows Arabic) decode
      3) if still fails, return original with errors replaced
    """
    try:
        # primary attempt: latin-1 -> utf-8
        repaired = s.encode("latin-1").decode("utf-8")
        # quick sanity: repaired should contain Arabic letters (Unicode range)
        if any('\u0600' <= ch <= '\u06FF' for ch in repaired):
            return repaired
    except Exception:
        pass
    try:
        # cp1256 fallback
        repaired = s.encode("latin-1").decode("cp1256")
        if any('\u0600' <= ch <= '\u06FF' for ch in repaired):
            return repaired
    except Exception:
        pass
    # last resort: return replacing errors (so file remains valid UTF-8)
    return s

def fetch_paragraphs(url: str, timeout: int = 12, verify: bool = True, proxies: Optional[dict]=None) -> List[str]:
    """
    Robust fetch: returns list of paragraph strings (Unicode).
    Will attempt to repair mojibake in extracted paragraphs.
    """
    sess = _session_with_retries(verify=verify, proxies=proxies)
    try:
        resp = sess.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.exceptions.SSLError as e:
        logger.error("SSL error fetching %s: %s", url, e)
        raise
    except requests.RequestException as e:
        logger.error("Request failed for %s: %s", url, e)
        raise

    # Try best-effort sequence of parsing strategies
    paragraphs: List[str] = []

    # Strategy A: try decode as utf-8 strictly then parse
    try:
        text_utf8 = resp.content.decode("utf-8")
        soup = BeautifulSoup(text_utf8, "html.parser")
    except Exception:
        # Strategy B: let BeautifulSoup try with detected encoding
        encoding = resp.encoding or resp.apparent_encoding or 'utf-8'
        try:
            soup = BeautifulSoup(resp.content, "html.parser", from_encoding=encoding)
        except Exception:
            # fallback: replace errors
            text_fallback = resp.content.decode('utf-8', errors='replace')
            soup = BeautifulSoup(text_fallback, "html.parser")

    for p in soup.find_all("p"):
        t = (p.get_text() or "").strip()
        if len(t) < 20:
            continue
        t = t.replace('\xa0', ' ').strip()
        if not t:
            continue
        # If it **looks** like mojibake, attempt repair
        if _looks_like_mojibake(t):
            repaired = _repair_mojibake(t)
            if repaired and repaired != t:
                t = repaired
        paragraphs.append(t)
    return paragraphs
