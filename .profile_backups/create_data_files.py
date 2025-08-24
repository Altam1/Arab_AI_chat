# create_data_files.py
from pathlib import Path

for p in ("data/manual_labels.jsonl", "data/conversations.jsonl"):
    path = Path(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("", encoding="utf-8")
        print(f"Created {p}")
    else:
        print(f"Already exists: {p}")
