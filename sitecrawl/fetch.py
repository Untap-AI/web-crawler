"""Find and download a site's pages. A browser is used only where HTTP gets nothing."""

import asyncio
import re
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup
from curl_cffi.requests import AsyncSession

REQUESTS_PER_SITE = 4
LINK_ROUNDS = 4
MINIMUM_WORDS = 40
MAX_BROWSER_PAGES = 40

# Archive, shop-session and system pages repeat other pages or say nothing.
SKIPPED_PATHS = re.compile(
    r"/(tag|author|slider|category|feed|cart|checkout|my-account|login|wp-[a-z]+|_api|cdn-cgi)(/|$)"
    r"|\.(jpe?g|png|gif|webp|svg|pdf|zip|mp4|mp3|xml|json|css|js|ico)$",
    re.IGNORECASE,
)
SITEMAP_LOCATION = re.compile(r"<loc>\s*(?:<!\[CDATA\[)?\s*(.*?)\s*(?:\]\]>)?\s*</loc>")


def normalize(url):
    return urldefrag(url)[0].split("?")[0].rstrip("/")


def host_of(url):
    return urlparse(url).netloc.lower().removeprefix("www.")


def count_words(html):
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    return len(soup.get_text(" ").split())


class SiteFetcher:
    """Downloads one site, a few requests at a time."""

    def __init__(self, session, root, settings):
        self.session = session
        self.root = root
        self.settings = settings
        self.gate = asyncio.Semaphore(REQUESTS_PER_SITE)

    async def get(self, url):
        async with self.gate:
            response = None

            for attempt in range(3):
                try:
                    # Without a real browser's TLS fingerprint some firewalls answer 403.
                    response = await self.session.get(
                        url, impersonate="chrome", timeout=25, proxy=self.settings.proxy or None
                    )
                except Exception as error:
                    print(f"Request failed for {url}: {error}")

                should_retry = response is None or response.status_code == 429 or response.status_code >= 500

                if not should_retry:
                    return response

                await asyncio.sleep(1 + 2 * attempt)

            return response

    def is_wanted(self, url):
        path = urlparse(url).path
        is_same_site = host_of(url) == host_of(self.root)
        is_excluded = any(excluded in path + "/" for excluded in self.settings.excluded_paths)

        return is_same_site and not is_excluded and not SKIPPED_PATHS.search(path)

    async def read_sitemap(self, url, depth=0):
        response = await self.get(url)

        if response is None or response.status_code != 200:
            return []

        locations = SITEMAP_LOCATION.findall(response.text)

        if "<sitemapindex" not in response.text or depth >= 2:
            return locations

        nested = await asyncio.gather(*(self.read_sitemap(item, depth + 1) for item in locations))
        return [location for group in nested for location in group]

    async def find_sitemap_pages(self):
        origin = f"{urlparse(self.root).scheme}://{urlparse(self.root).netloc}"
        robots = await self.get(f"{origin}/robots.txt")
        robots_text = robots.text if robots is not None and robots.status_code == 200 else ""
        sitemaps = re.findall(r"(?im)^sitemap:\s*(\S+)", robots_text) or [f"{origin}/sitemap.xml"]
        groups = await asyncio.gather(*(self.read_sitemap(sitemap) for sitemap in sitemaps))

        return {normalize(url) for group in groups for url in group if self.is_wanted(url)}

    def find_links(self, page_url, html):
        links = set()

        for href in re.findall(r'<a\s[^>]*?href=["\']([^"\'#]+)', html):
            # Some sites print broken hrefs that urljoin refuses to parse.
            try:
                link = normalize(urljoin(page_url + "/" if page_url == self.root else page_url, href))
            except ValueError:
                continue

            if link.startswith("http") and self.is_wanted(link):
                links.add(link)

        return links

    async def fetch_all(self):
        """Return {url: html} plus the URLs that failed, with the reason."""
        # Sitemaps often miss pages, so links on every page are followed too.
        found = await self.find_sitemap_pages() | {self.root}
        pages, failures, visited = {}, {}, set()

        for _ in range(LINK_ROUNDS):
            room = self.settings.max_pages - len(visited)
            batch = sorted(found - visited, key=lambda url: (url.count("/"), url))[: max(0, room)]

            if not batch:
                break

            visited |= set(batch)
            responses = await asyncio.gather(*(self.get(url) for url in batch))

            for url, response in zip(batch, responses):
                if response is None or response.status_code != 200:
                    failures[url] = response.status_code if response is not None else "no answer"
                elif "html" in response.headers.get("content-type", ""):
                    pages[url] = response.text
                    found |= self.find_links(url, response.text)

        return pages, failures


async def render_pages(urls):
    """Load pages in a real browser, for sites that build their text with JavaScript."""
    from playwright.async_api import async_playwright

    rendered = {}

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()

        for url in urls:
            page = await browser.new_page()

            try:
                await page.goto(url, timeout=30_000, wait_until="domcontentloaded")
                await page.wait_for_timeout(4_000)
                rendered[url] = await page.content()
            except Exception as error:
                print(f"Browser could not load {url}: {error}")
            finally:
                await page.close()

        await browser.close()

    return rendered


async def fetch_site(session, root, settings):
    fetcher = SiteFetcher(session, normalize(root), settings)
    pages, failures = await fetcher.fetch_all()

    blocked = [url for url, reason in failures.items() if reason in (401, 403, 503, "no answer")]
    empty = [url for url, html in pages.items() if count_words(html) < MINIMUM_WORDS]
    needs_browser = (blocked + empty)[:MAX_BROWSER_PAGES]

    if needs_browser:
        print(f"Trying {len(needs_browser)} blocked or empty pages in a browser")

        for url, html in (await render_pages(needs_browser)).items():
            if count_words(html) >= MINIMUM_WORDS:
                pages[url] = html
                failures.pop(url, None)

    return pages, failures


async def fetch_pages(settings):
    async with AsyncSession() as session:
        results = await asyncio.gather(
            *(fetch_site(session, root, settings) for root in settings.start_urls)
        )

    pages, failures = {}, {}

    for site_pages, site_failures in results:
        pages |= site_pages
        failures |= site_failures

    return pages, failures
