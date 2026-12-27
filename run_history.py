"""One JSON line per crawler run, used by the count check and the weekly report."""

import json
from datetime import datetime, timezone
from pathlib import Path

STATE_DIR = Path(__file__).parent / "state"

# Below this share of the last good run, the crawl most likely broke.
MINIMUM_SHARE_OF_LAST_RUN = 0.7


def is_safe_to_replace(new_count, last_good):
    return new_count > 0 and new_count >= last_good * MINIMUM_SHARE_OF_LAST_RUN


def read_runs(name):
    path = STATE_DIR / f"{name}.jsonl"

    if not path.exists():
        return []

    return [json.loads(line) for line in path.read_text().splitlines()]


def last_good_count(name):
    good_runs = [run for run in read_runs(name) if run["status"] == "ok"]
    return good_runs[-1]["chunks"] if good_runs else None


def record_run(name, status, chunks, detail=""):
    STATE_DIR.mkdir(exist_ok=True)
    run = {
        "at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "chunks": chunks,
        "detail": detail,
    }

    with open(STATE_DIR / f"{name}.jsonl", "a") as history:
        history.write(json.dumps(run) + "\n")
