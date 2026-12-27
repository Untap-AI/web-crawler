"""Settings for one crawl, read from the environment."""

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    start_urls: list[str]
    namespace: str
    max_pages: int = 1000
    excluded_paths: list[str] = field(default_factory=list)
    proxy: str = ""


def split_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def read_settings():
    start_urls = split_list(os.environ.get("START_URLS", ""))

    if not start_urls:
        raise ValueError("START_URLS must be set")

    return Settings(
        start_urls=start_urls,
        namespace=os.environ.get("UPSTASH_NAMESPACE", ""),
        max_pages=int(float(os.environ.get("MAX_PAGES") or 1000)),
        excluded_paths=split_list(os.environ.get("EXCLUDED_PATHS", "")),
        proxy=os.environ.get("PROXY_SERVER", ""),
    )
