# metrics/report_metrics.py
from __future__ import annotations
from metrics import summarize_last_days

if __name__ == "__main__":
    summary = summarize_last_days(7)
    print("=== Last 7 days ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
"""
如果想Run it:需要下列：

python -m metrics.report_metrics
"""