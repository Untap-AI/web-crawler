"""Split pages at their headings, and keep text shared by many pages only once."""

import re
from collections import Counter
from dataclasses import dataclass

MAX_CHARACTERS = 1600
# A new heading starts a new chunk only once the current one is worth keeping alone.
MIN_CHARACTERS = 600
SHARED_PAGE_SHARE = 0.2
SHARED_PAGE_MINIMUM = 3
# On fewer pages than this, a short notice is about those pages: "in-person sales only" on wines.
SITE_WIDE_SHARE = 0.6
MAXIMUM_SECTION_NOTICE_WORDS = 30
SHARED_URL = "site-wide"
HEADING = re.compile(r"(#{1,6}) +(.+)")
MINIMUM_WORDS = 15
MINIMUM_NOTICE_WORDS = 6
MAXIMUM_NOTICE_WORDS = 120
# Short text still matters when it holds a price, phone number, email or opening time.
FACT = re.compile(
    r"\$\s?\d|\d{3}[)\-. ]+\d{3}[-. ]\d{4}|\S+@\S+\.\w+|\b\d{1,2}(:\d\d)?\s?[ap]\.?m\b", re.IGNORECASE
)


@dataclass
class Chunk:
    url: str
    text: str


def find_shared_blocks(pages):
    """Headers, footers and banners: blocks that appear on many pages, in page order."""
    page_count = Counter(block for page in pages for block in set(page.blocks))
    limit = max(SHARED_PAGE_MINIMUM, len(pages) * SHARED_PAGE_SHARE)
    ordered = dict.fromkeys(block for page in pages for block in page.blocks)

    def is_section_notice(block):
        is_short_notice = MINIMUM_NOTICE_WORDS <= len(block.split()) <= MAXIMUM_SECTION_NOTICE_WORDS
        is_everywhere = page_count[block] >= len(pages) * SITE_WIDE_SHARE

        return is_short_notice and not is_everywhere and not HEADING.match(block)

    return [block for block in ordered if page_count[block] > limit and not is_section_notice(block)]


def split_long(block):
    return [block[start : start + MAX_CHARACTERS] for start in range(0, len(block), MAX_CHARACTERS)]


def is_worth_keeping(body):
    """Headings alone, "Start now" buttons and slider stubs answer nothing."""
    text = " ".join(block for block in body if not HEADING.match(block))
    return len(text.split()) >= MINIMUM_WORDS or FACT.search(text) is not None


def chunk_blocks(url, title, blocks):
    chunks = []
    headings, chunk_headings = {}, []
    body, size = [], 0

    def close():
        nonlocal body, size
        text = "\n\n".join(body)

        if is_worth_keeping(body):
            label = " > ".join([title, *chunk_headings])
            chunks.append(Chunk(url=url, text=f"{label}\n\n{text}"))

        body, size = [], 0

    for block in blocks:
        heading = HEADING.match(block)
        starts_section = heading is not None and size >= MIN_CHARACTERS
        is_full = size + len(block) > MAX_CHARACTERS

        if body and (starts_section or is_full):
            close()

        if heading is not None:
            level = len(heading[1])
            headings = {depth: text for depth, text in headings.items() if depth < level}
            headings[level] = heading[2][:80]

        if not body:
            chunk_headings = [headings[depth] for depth in sorted(headings)]

        for piece in split_long(block):
            if body and size + len(piece) > MAX_CHARACTERS:
                close()

            body.append(piece)
            size += len(piece)

    if body:
        close()

    return chunks


def chunk_shared(site_name, blocks):
    """Give each site-wide notice its own chunk, so "in-person sales only" is not buried."""
    label = f"{site_name} (shown on every page)"
    notices = [
        block
        for block in blocks
        if not HEADING.match(block) and MINIMUM_NOTICE_WORDS <= len(block.split()) <= MAXIMUM_NOTICE_WORDS
    ]
    rest = [block for block in blocks if block not in notices]

    return [Chunk(url=SHARED_URL, text=f"{label}\n\n{notice}") for notice in notices] + chunk_blocks(
        SHARED_URL, label, rest
    )


def chunk_pages(pages):
    shared = find_shared_blocks(pages)
    shared_set = set(shared)
    chunks = []

    for page in pages:
        own_blocks = [block for block in page.blocks if block not in shared_set]
        chunks += chunk_blocks(page.url, page.title, own_blocks)

    if shared:
        chunks += chunk_shared(pages[0].title, shared)

    # The same page is often served at two addresses.
    unique = {}

    for chunk in chunks:
        unique.setdefault(chunk.text, chunk)

    return list(unique.values())
