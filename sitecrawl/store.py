"""Keep a company's namespace in Upstash in step with its site."""

import hashlib
import os
from datetime import datetime, timezone

from upstash_vector import Index
from upstash_vector.types import Data

ID_PREFIX = "web_crawl"
BATCH_SIZE = 50


def open_index():
    return Index(
        url=os.environ["UPSTASH_VECTOR_REST_URL"], token=os.environ["UPSTASH_VECTOR_REST_TOKEN"]
    )


def short_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def chunk_id(chunk):
    """Same page and same text give the same id, so unchanged chunks need no upload."""
    return f"{ID_PREFIX}_{short_hash(chunk.url)}_{short_hash(chunk.text)}"


def read_stored(index, namespace):
    """Return {id: url} for every crawled record."""
    stored, cursor = {}, ""

    while True:
        page = index.range(
            cursor=cursor, prefix=ID_PREFIX, limit=500, include_metadata=True, namespace=namespace
        )
        stored |= {vector.id: (vector.metadata or {}).get("url", "") for vector in page.vectors}
        cursor = page.next_cursor

        if not cursor:
            return stored


def sync(index, namespace, chunks, keep_urls):
    """Upload what is new, then delete what is gone.

    keep_urls: pages that failed to load this time; their old records stay.
    """
    wanted = {chunk_id(chunk): chunk for chunk in chunks}
    stored = read_stored(index, namespace)
    new_ids = [record_id for record_id in wanted if record_id not in stored]
    now = datetime.now(timezone.utc).isoformat()

    for start in range(0, len(new_ids), BATCH_SIZE):
        batch = new_ids[start : start + BATCH_SIZE]
        records = [
            Data(id=record_id, data=wanted[record_id].text, metadata={"url": wanted[record_id].url, "upload_timestamp": now})
            for record_id in batch
        ]
        index.upsert(vectors=records, namespace=namespace)

    # Deleting comes last, so a failed upload never leaves a company with less than it had.
    old_ids = [
        record_id for record_id, url in stored.items() if record_id not in wanted and url not in keep_urls
    ]

    for start in range(0, len(old_ids), BATCH_SIZE):
        index.delete(ids=old_ids[start : start + BATCH_SIZE], namespace=namespace)

    return len(new_ids), len(old_ids)
