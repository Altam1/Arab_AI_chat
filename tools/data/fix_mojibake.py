# tools/fix_mojibake.py
from pathlib import Path
import json

src = Path("data/manual_labels.jsonl")
bak = Path("backups/manual_labels_manual_repair_bak.jsonl")
if src.exists():
    bak.parent.mkdir(parents=True, exist_ok=True)
    src.replace(bak)
    out_lines = []
    with bak.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line=line.rstrip("\n")
            if not line: continue
            try:
                obj = json.loads(line)
                txt = obj.get("text","")
                if any(ch in txt for ch in ("Ø","Ù","Â")):
                    try:
                        obj["text"] = txt.encode("latin-1").decode("utf-8")
                    except Exception:
                        try:
                            obj["text"] = txt.encode("latin-1").decode("cp1256")
                        except Exception:
                            pass
                out_lines.append(json.dumps(obj, ensure_ascii=False))
            except Exception:
                try:
                    fixed = line.encode("latin-1").decode("utf-8")
                except Exception:
                    fixed = line
                out_lines.append(fixed)
    src.parent.mkdir(parents=True, exist_ok=True)
    with src.open("w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("Repaired written to:", src, "backup at:", bak)
else:
    print("No manual_labels.jsonl found at", src)
