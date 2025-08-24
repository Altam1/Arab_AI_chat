# tools/test_fetch.py (replace existing)
from online_learning.online_fetcher import fetch_paragraphs
from online_learning.feedback_manager import append_examples

def simple_labeler(paragraphs):
    return [{"text": p, "intent": "news_request"} for p in paragraphs]

url = input("URL to fetch: ").strip()
proxies = None
# example to test proxies (uncomment and edit if you have local proxy):
# proxies = {"http":"socks5h://127.0.0.1:1080","https":"socks5h://127.0.0.1:1080"}

try:
    paras = fetch_paragraphs(url, proxies=proxies)
    print("Paragraphs fetched:", len(paras))
    if paras:
        print("Sample (raw):", paras[0])           # print actual string
        print("Sample (repr):", repr(paras[0])[:400])  # print repr to inspect encoding escapes
    examples = simple_labeler(paras)
    n = append_examples(examples)
    print("Appended to data/manual_labels.jsonl:", n)
except Exception as e:
    print("Fetch failed:", repr(e))
