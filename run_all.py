"""Run every crawler in ~/.config/web-crawlers, a few at a time.

--midnight-only: do nothing unless it is the midnight hour in Los Angeles.
--dry-run: crawl but upload nothing and record nothing.
Names after the flags limit the run to those crawlers.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from run_history import STATE_DIR, record_run

PROJECT = Path(__file__).parent
CONFIG_DIR = Path.home() / ".config/web-crawlers"
TIMEOUT_SECONDS = 2 * 60 * 60
MAX_ATTEMPTS = 3
CRAWLERS_AT_ONCE = 3


def run_attempt(env_file, is_dry_run, is_last_attempt):
    name = env_file.stem
    env = {**os.environ, **dotenv_values(env_file), "CRAWLER_NAME": name}
    env["IS_LAST_ATTEMPT"] = "yes" if is_last_attempt else "no"
    env["OUTPUT_DIR"] = str(STATE_DIR / f"dry-run-{name}")
    command = [sys.executable, "orchestrator.py"]

    if is_dry_run:
        command.append("--dry-run")

    log_path = PROJECT / "logs" / f"{name}.log"

    with open(log_path, "a") as log:
        try:
            result = subprocess.run(
                command, cwd=PROJECT, env=env, stdout=log, stderr=log, timeout=TIMEOUT_SECONDS
            )
        except subprocess.TimeoutExpired:
            if not is_dry_run and is_last_attempt:
                record_run(name, "failed", 0, "timed out after 2 hours")
            return False

    return result.returncode == 0


def run_crawler(env_file, is_dry_run):
    (PROJECT / "logs" / f"{env_file.stem}.log").unlink(missing_ok=True)

    # The browser sometimes crashes partway; a fresh start usually works.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if run_attempt(env_file, is_dry_run, attempt == MAX_ATTEMPTS):
            print(f"{env_file.stem} ok on attempt {attempt}", flush=True)
            return

    print(f"{env_file.stem} failed {MAX_ATTEMPTS} times", flush=True)


def main():
    arguments = sys.argv[1:]

    # launchd runs on local time, so it fires at both possible hours and this picks one.
    if "--midnight-only" in arguments and datetime.now(ZoneInfo("America/Los_Angeles")).hour != 0:
        return

    names = [argument for argument in arguments if not argument.startswith("--")]
    STATE_DIR.mkdir(exist_ok=True)
    (PROJECT / "logs").mkdir(exist_ok=True)

    env_files = [
        env_file
        for env_file in sorted(CONFIG_DIR.glob("*.env"))
        if not names or env_file.stem in names
    ]

    with ThreadPoolExecutor(CRAWLERS_AT_ONCE) as pool:
        list(pool.map(lambda env_file: run_crawler(env_file, "--dry-run" in arguments), env_files))


if __name__ == "__main__":
    main()
