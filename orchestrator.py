"""Crawl one company's site and update its search index. Settings come from the environment.

Exit codes: 0 done, 1 failed, 2 held back because the crawl found far too little.
"""

import argparse
import asyncio
import json
import os
import sys
import time

from dotenv import load_dotenv

from run_history import STATE_DIR, is_safe_to_replace, last_good_count, record_run
from sitecrawl.chunk import chunk_pages
from sitecrawl.clean import read_page
from sitecrawl.fetch import fetch_pages
from sitecrawl.settings import read_settings
from sitecrawl.store import open_index, sync

# Callers read this output live, so it must not sit in a buffer.
sys.stdout.reconfigure(line_buffering=True)

GONE_STATUSES = (404, 410)


def update_missing(name, gone_urls):
    """Remember pages that are gone, and return those gone for the first time.

    A page that vanishes for one night is usually the site's mistake.
    """
    path = STATE_DIR / f"{name}.missing.json"
    known = set(json.loads(path.read_text())) if path.exists() else set()
    path.write_text(json.dumps(sorted(gone_urls)))

    return gone_urls - known


def crawl():
    settings = read_settings()
    html_by_url, failures = asyncio.run(fetch_pages(settings))
    pages = [read_page(url, html) for url, html in html_by_url.items()]
    chunks = chunk_pages([page for page in pages if page is not None])
    print(f"{len(html_by_url)} pages, {len(failures)} failed, {len(chunks)} chunks")

    return settings, chunks, set(html_by_url), failures


def publish(name, settings, chunks, fetched_urls, failures):
    index = open_index()
    snapshot_path = STATE_DIR / f"{name}.chunks.json"
    previous_urls = set()

    if snapshot_path.exists():
        previous_urls = {chunk["url"] for chunk in json.loads(snapshot_path.read_text())}

    unlinked = previous_urls - fetched_urls - set(failures) - {"site-wide"}
    gone = {url for url, reason in failures.items() if reason in GONE_STATUSES} | unlinked
    unreachable = set(failures) - gone
    added, deleted = sync(
        index, settings.namespace, chunks, keep_urls=unreachable | update_missing(name, gone)
    )
    snapshot_path.write_text(json.dumps([vars(chunk) for chunk in chunks]))

    return f"{added} added, {deleted} removed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Save chunks locally, upload nothing")
    parser.add_argument("--accept", action="store_true", help="Publish even if the site shrank a lot")
    options = parser.parse_args()

    load_dotenv()
    started_at = time.time()
    name = os.environ.get("CRAWLER_NAME") or os.environ.get("UPSTASH_NAMESPACE") or "manual"
    # The report should not list a failure that a retry fixed.
    is_last_attempt = os.environ.get("IS_LAST_ATTEMPT", "yes") == "yes"
    STATE_DIR.mkdir(exist_ok=True)

    try:
        settings, chunks, fetched_urls, failures = crawl()

        if options.dry_run:
            path = STATE_DIR / f"{name}.dry-run.json"
            path.write_text(json.dumps([vars(chunk) for chunk in chunks], indent=1))
            print(f"Saved to {path} in {time.time() - started_at:.0f}s")
            sys.exit(0 if chunks else 1)

        if not settings.namespace:
            raise ValueError("UPSTASH_NAMESPACE must be set")

        last_good = last_good_count(name) or 0

        if not chunks or not (options.accept or is_safe_to_replace(len(chunks), last_good)):
            detail = f"last good run had {last_good}; old data kept"
            print(f"Held: only {len(chunks)} chunks, {detail}")

            if is_last_attempt:
                record_run(name, "held", len(chunks), detail)

            sys.exit(2)

        detail = publish(name, settings, chunks, fetched_urls, failures)
        record_run(name, "ok", len(chunks), detail)
        print(f"Published {name}: {detail} in {time.time() - started_at:.0f}s")
    except Exception as error:
        print(f"Failed after {time.time() - started_at:.0f}s: {error}")

        if is_last_attempt and not options.dry_run:
            record_run(name, "failed", 0, str(error)[:300])

        sys.exit(1)


if __name__ == "__main__":
    main()
