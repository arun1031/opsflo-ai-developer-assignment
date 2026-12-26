"""Append every question, its chunks and the answer to a JSON file."""
import json
from datetime import datetime

from config import LOG_FILE


def read_logs():
    if not LOG_FILE.exists():
        return []
    return json.loads(LOG_FILE.read_text(encoding="utf-8") or "[]")


def write_log(entry):
    LOG_FILE.parent.mkdir(exist_ok=True)
    logs = read_logs()
    logs.append({"time": datetime.now().isoformat(timespec="seconds"), **entry})
    LOG_FILE.write_text(json.dumps(logs, indent=2, ensure_ascii=False), encoding="utf-8")
