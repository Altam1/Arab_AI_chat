# backup_utils.py
from __future__ import annotations
from pathlib import Path
import shutil
import datetime

def timestamped_backup(src_path: str, backup_dir: str = "backups") -> str:
    """
    Make a timestamped copy of src_path into backup_dir.
    Returns the destination path (string). Returns "" if src doesn't exist.
    """
    src = Path(src_path)
    if not src.exists():
        return ""
    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    dst = out_dir / f"{src.stem}-{ts}{src.suffix}"
    shutil.copy2(src, dst)
    return str(dst)
