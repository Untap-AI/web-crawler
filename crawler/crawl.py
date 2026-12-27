import asyncio
import os
import re
import sys
import requests
from urllib.parse import urlparse, urlunparse
from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CrawlerRunConfig,
    LLMContentFilter,
    LLMConfig,
    DefaultMarkdownGenerator,
)
from crawl4ai.async_configs import ProxyConfig
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
from crawler.sanitize_filename import sanitize_filename
from crawler.clean_markdown import process_markdown_results
from crawler.config import CrawlerConfig
from crawler.custom_markdown import create_custom_markdown_generator


def build_proxy_config(config):
    """Build a crawl4ai ProxyConfig from CrawlerConfig, or None.

    Returns None when no PROXY_SERVER is set so the crawler connects directly.
    Username/password are attached only when provided (open proxies need none).

    Must be a ProxyConfig object, NOT a dict: BrowserConfig accepts a dict
    without complaint but stores it as-is, and browser_manager then reads
    ``proxy_config.username`` — attribute access a dict can't answer. The
    AttributeError surfaces as a browser that never launches, i.e. every page
    coming back with status None and no HTML, which reads like a bot block
    rather than a config bug.
    """
    if not getattr(config, "proxy_server", ""):
        return None
    return ProxyConfig(
        server=config.proxy_server,
        username=getattr(config, "proxy_username", "") or None,
        password=getattr(config, "proxy_password", "") or None,
    )


def _proxy_url(config):
    """Build a requests-style proxy URL (auth embedded) for the IP probe.

    crawl4ai takes server/username/password as separate fields, but the
    ``requests`` library wants them inside the URL: scheme://user:pass@host:port.
    """
    server = config.proxy_server
    scheme, sep, rest = server.partition("://")
    if not sep:  # no scheme in the server string; default to http
        scheme, rest = "http", server
    user = getattr(config, "proxy_username", "")
    pwd = getattr(config, "proxy_password", "")
    if user:
        auth = f"{user}:{pwd}@" if pwd else f"{user}@"
        return f"{scheme}://{auth}{rest}"
    return f"{scheme}://{rest}"


# Resource types worth blocking on a text-only crawl. Images/media are the bulk
# of a rendered ecommerce page's bytes; fonts are pure decoration for our
# purposes. Stylesheets/scripts are kept — some sites need JS to render content
# and to clear the anti-bot challenge.
_BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}


class _BandwidthTracker:
    """Accumulates approximate over-the-wire bytes so a crawl can report what it
    will cost on a per-GB residential proxy. Counts Content-Length on responses
    that were actually fetched; blocked requests never produce a response, so
    they correctly contribute zero."""

    def __init__(self):
        self.total_bytes = 0
        self.blocked_requests = 0

    def make_context_hook(self, block_media):
        # crawl4ai invokes this as hook(page, context=context, config=config) —
        # page positional, context by keyword. Naming the first parameter
        # anything but `page` makes Python bind the positional page to it and
        # then collide with the context keyword ("got multiple values for
        # argument 'context'"). execute_hook doesn't catch that, so the page
        # context dies and every URL comes back with status None and no HTML.
        async def on_page_context_created(page, context=None, **kwargs):
            if block_media and context is not None:
                async def _route(route):
                    try:
                        if route.request.resource_type in _BLOCKED_RESOURCE_TYPES:
                            self.blocked_requests += 1
                            await route.abort()
                        else:
                            await route.continue_()
                    except Exception:
                        # Never let a routing error abort the whole page.
                        try:
                            await route.continue_()
                        except Exception:
                            pass

                await context.route("**/*", _route)

            def _on_response(response):
                try:
                    cl = response.headers.get("content-length")
                    if cl and cl.isdigit():
                        self.total_bytes += int(cl)
                except Exception:
                    pass

            if page is not None:
                page.on("response", _on_response)

        return on_page_context_created

    def report(self, page_count):
        """Print a bandwidth + projected-cost summary for the run."""
        mb = self.total_bytes / (1024 * 1024)
        print("\n📊 Bandwidth this crawl:")
        print(
            f"   {mb:.1f} MB across {page_count} page(s)"
            + (f", {self.blocked_requests} image/media/font requests blocked"
               if self.blocked_requests else "")
        )
        if page_count > 0:
            per_page_kb = (self.total_bytes / page_count) / 1024
            print(f"   ~{per_page_kb:.0f} KB/page")
        # Project a weekly (x4/month) cadence across common residential price
        # points so the operator can pick a plan. content-length misses chunked
        # responses, so treat this as a floor, not an exact bill.
        monthly_gb = (self.total_bytes * 4) / (1024 ** 3)
        print(
            f"   Projected monthly (weekly re-crawl, ~this size): "
            f"{monthly_gb:.2f} GB"
        )
        for label, price in (("PacketStream ~$1/GB", 1.0),
                             ("IPRoyal ~$3.5/GB", 3.5),
                             ("IPRoyal entry ~$7/GB", 7.0)):
            print(f"     {label}: ~${monthly_gb * price:.2f}/mo")
        print(
            "   (Content-Length only — chunked responses aren't counted, so "
            "real usage runs somewhat higher.)\n"
        )


async def crawl(config: CrawlerConfig = None):
    """
    Crawl websites based on provided configuration, process content,
    and return processed results.

    Args:
        config (CrawlerConfig, optional): Configuration object. If None,
                                         load from environment.

    Returns:
        list: Processed content results with duplicates removed.
    """
    # Safety check for max_depth
    if config.max_depth > 3:
        print(
            f"Warning: max_depth of {config.max_depth} is quite high and may cause recursion issues."
        )
        print("Consider reducing max_depth to 2-3 for better stability.")
        sys.setrecursionlimit(10000)

    deep_crawl = BFSDeepCrawlStrategy(
        max_depth=config.max_depth,
        max_pages=config.max_pages,
        include_external=config.include_external,
    )

    crawler_link_config = CrawlerRunConfig(
        deep_crawl_strategy=deep_crawl,
        exclude_external_links=True,
        exclude_social_media_links=True,
        exclude_external_images=True,
        verbose=config.verbose,
        # Longer wait on the root fetch so a JS anti-bot challenge can solve,
        # set its clearance cookie, and reload to the real page before capture.
        delay_before_return_html=config.challenge_wait,
        magic=config.magic,
        simulate_user=config.simulate_user,
        override_navigator=config.override_navigator,
        user_agent=config.user_agent,
        process_iframes=True,  # Process content within iframes
        remove_overlay_elements=True,  # Remove popups/overlays that block scrolling
        js_code=[
            get_progressive_scroll_js(),  # Progressive scrolling for lazy-loaded content
            get_captcha_detection_js(),  # Detect captcha elements
            get_ip_check_js(),  # Check IP address
        ],
        # Use a simpler markdown generator for link extraction
        markdown_generator=None,  # Use default simple markdown
    )

    openai_config = LLMConfig(
        provider=config.llm_provider,
        api_token=os.environ.get("OPENAI_API_KEY"),
    )

    content_filter = LLMContentFilter(
        llm_config=openai_config,
        instruction=config.llm_instruction,
        # Without these, LLMContentFilter defaults to chunk_token_threshold=1e9
        # (the whole page sent as one prompt) and no per-call timeout — a
        # single slow/rate-limited response then blocks the entire batch with
        # no way out, since filter_content() runs synchronously inside
        # crawl4ai's async pipeline (see crawl_url below).
        chunk_token_threshold=config.chunk_token_threshold,
        overlap_rate=config.overlap_rate,
        extra_args={
            "timeout": config.llm_timeout,
            "extra_body": {"reasoning_effort": "none"},
        },
        verbose=config.verbose,
    )

    md_generator = DefaultMarkdownGenerator(content_filter=content_filter)

    crawler_config = CrawlerRunConfig(
        markdown_generator=md_generator,
        excluded_tags=config.excluded_tags,
        exclude_external_links=True,
        exclude_social_media_links=True,
        exclude_external_images=True,
        verbose=config.verbose,
        # These are subpages, not the root — the anti-bot challenge (if any)
        # already cleared during the link-collection fetch above, which used
        # config.challenge_wait. Paying that same wait again on every one of
        # up to max_pages subpages is dead weight (mirrors the fix already
        # applied to the shallow scrape in scrape_page.py).
        delay_before_return_html=config.subpage_wait,
        magic=config.magic,
        simulate_user=config.simulate_user,
        override_navigator=config.override_navigator,
        user_agent=config.user_agent,
        process_iframes=True,  # Process content within iframes
        remove_overlay_elements=True,  # Remove popups/overlays that block scrolling
        js_code=[
            get_progressive_scroll_js(),  # Progressive scrolling for lazy-loaded content
            get_captcha_detection_js(),  # Detect captcha elements
            config.exclude_hidden_elements and get_hidden_elements_removal_js() or None,
            get_dialogue_foundry_removal_js(),
            get_universal_structure_fix_js(),
        ],
    )

    # Crawler config for repeated elements to crawl once
    crawler_config_repeated_elements = CrawlerRunConfig(
        target_elements=config.excluded_tags,
        markdown_generator=md_generator,
        exclude_external_links=True,
        exclude_social_media_links=True,
        exclude_external_images=True,
        verbose=config.verbose,
        delay_before_return_html=config.subpage_wait,
        magic=config.magic,
        simulate_user=config.simulate_user,
        override_navigator=config.override_navigator,
        user_agent=config.user_agent,
        process_iframes=True,  # Process content within iframes
        remove_overlay_elements=True,  # Remove popups/overlays that block scrolling
        js_code=[
            get_progressive_scroll_js(),  # Progressive scrolling for lazy-loaded content
            get_captcha_detection_js(),  # Detect captcha elements
            config.exclude_hidden_elements and get_hidden_elements_removal_js() or None,
            get_dialogue_foundry_removal_js(),
            get_universal_structure_fix_js(),
        ],
    )

    unique_links = set()
    all_results = []

    proxy_config = build_proxy_config(config)
    browser_config = BrowserConfig(
        browser_type=config.browser_type,
        chrome_channel=config.browser_channel,
        channel=config.browser_channel,
        headless=config.headless,
        light_mode=config.light_mode,
        text_mode=config.text_mode,
        ignore_https_errors=config.ignore_https_errors,
        user_agent=config.user_agent,
        proxy_config=proxy_config,
    )
    # crawl4ai 0.6.x defaults chrome_channel="chromium" which Playwright
    # treats as a channel lookup and falls back to system Chrome. Clear it
    # so Playwright uses the managed playwright-chromium instead.
    browser_config.chrome_channel = ""

    start_urls = config.start_urls

    # Check outbound IP address for debugging. When a proxy is configured,
    # route this probe through it too, so the logged IP is the one the target
    # site actually sees — a direct probe would report the datacenter IP even
    # though the browser is proxied, which is misleading.
    if proxy_config:
        print(f"🛡️  Proxy enabled: {proxy_config.server}")
        ip_probe_proxies = {"http": _proxy_url(config), "https": _proxy_url(config)}
    else:
        print("🛡️  No proxy configured — crawling from the direct outbound IP.")
        ip_probe_proxies = None
    try:
        ip_response = requests.get(
            'https://api.ipify.org?format=json', timeout=10, proxies=ip_probe_proxies
        )
        current_ip = ip_response.json().get('ip', 'Unknown')
        label = "outbound IP via proxy" if proxy_config else "Current outbound IP address"
        print(f"🌐 {label}: {current_ip}")
        print(f"   Make sure this IP is whitelisted on the target site!")
    except Exception as e:
        print(f"⚠️  Could not determine outbound IP: {e}")
        if proxy_config:
            print(f"   ⚠️  Proxy probe failed — the proxy may be down or "
                  f"misconfigured; the crawl will likely still be blocked.")

    bandwidth = _BandwidthTracker()

    async with AsyncWebCrawler(config=browser_config) as crawler:
        # Block image/media/font requests (bandwidth) and tally response bytes
        # so the crawl can report its per-GB proxy cost. Set on the strategy
        # after the crawler exists; the hook fires for every page context.
        crawler.crawler_strategy.set_hook(
            "on_page_context_created",
            bandwidth.make_context_hook(config.block_media),
        )
        if config.block_media:
            print("🪶 Media blocking ON — images/media/fonts won't be downloaded.")

        # If no specific start URLs are provided, use a default
        if not config.start_urls:
            raise ValueError("No start URLs provided in configuration")
        else:
            start_urls = config.start_urls

        # First, crawl to collect all links
        for start_url in start_urls:
            print(f"Starting crawl from: {start_url}")
            response = await crawler.arun(
                start_url,
                config=crawler_link_config,
            )
            for results in response:
                for r in results:
                    # Check for captcha indicators
                    check_captcha_indicators(r, start_url)
                    # Debug: Print all link types found
                    print(f"Debug: All links found: {r.links}")

                    internal_links = r.links.get("internal", [])
                    print(f"Found {len(internal_links)} internal links")

                    # If no links found via markdown, try extracting from HTML directly
                    if len(internal_links) == 0 and len(r.html) > 0:
                        print(
                            "Debug: No links found in markdown, extracting from HTML..."
                        )
                        html_links = extract_links_from_html(r.html, start_url)
                        print(f"Debug: Found {len(html_links)} links in HTML")

                        # Convert HTML links to the expected format
                        internal_links = [{"href": link} for link in html_links]
                        print(
                            f"Debug: Converted to {len(internal_links)} internal links"
                        )

                    # Debug: Print first few internal links if any
                    if internal_links:
                        print(f"Sample internal links: {internal_links[:5]}")

                    for link in internal_links:
                        normalized_link = normalize_url(link["href"])
                        print(
                            f"Debug: Processing link {link['href']} -> "
                            f"{normalized_link}"
                        )

                        if not is_file_url(normalized_link):
                            print(f"Debug: Not a file URL: {normalized_link}")
                            if is_valid_web_url(normalized_link):
                                if should_exclude_path(
                                    normalized_link, config.excluded_paths
                                ):
                                    print(f"Debug: Excluding path: {normalized_link}")
                                else:
                                    print(
                                        f"Debug: Valid web URL, adding: "
                                        f"{normalized_link}"
                                    )
                                    unique_links.add(normalized_link)
                            else:
                                print(
                                    f"Debug: Invalid web URL, skipping: "
                                    f"{normalized_link}"
                                )
                        else:
                            print(f"Debug: File URL, skipping: {normalized_link}")

        print(f"Found {len(unique_links)} unique links.")

        # Define a helper function to crawl a single URL
        async def crawl_url(url):
            try:
                results = await crawler.arun(url, config=crawler_config)
                # Check for captcha on each page
                if results:
                    for result in results:
                        check_captcha_indicators(result, url)
                print(f"Completed: {url}")
                return results
            except Exception as e:
                print(f"Error crawling {url}: {e}")
                return []

        # Process URLs in batches. unique_links is every internal link found
        # across all pages visited in the link-discovery phase above — on a
        # site with a large nav/footer this can be far larger than max_pages,
        # even though that phase itself was correctly bounded to max_pages.
        # Cap here too so content-fetch work stays within the same budget.
        batch_size = config.batch_size
        url_list = list(unique_links)
        if len(url_list) > config.max_pages:
            print(
                f"Capping content crawl to {config.max_pages} of "
                f"{len(url_list)} unique links found (MAX_PAGES)"
            )
            url_list = url_list[: int(config.max_pages)]
        total_batches = (len(url_list) + batch_size - 1) // batch_size

        print(f"Processing URLs in {total_batches} batches of {batch_size}")

        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(url_list))
            batch_urls = url_list[start_idx:end_idx]

            print(
                f"Processing batch {batch_num + 1}/{total_batches} "
                f"with {len(batch_urls)} URLs"
            )

            # Use asyncio.gather to process batch of URLs in parallel
            tasks = [crawl_url(url) for url in batch_urls]
            results_list = await asyncio.gather(*tasks)

            all_results.extend(results_list)

            print(f"Completed batch {batch_num + 1}/{total_batches}")

        for start_url in start_urls:
            results = await crawler.arun(
                start_url, config=crawler_config_repeated_elements
            )
            # Check for captcha
            if results:
                for result in results:
                    check_captcha_indicators(result, start_url)
            results.url = "repeated_elements"
            all_results.append(results)

    print(f"Crawling complete. Retrieved {len(all_results)} results.")

    # A crashed browser fails every later page, which looks like an empty site.
    unloaded_count = sum(
        getattr(result, "status_code", None) is None for result in all_results
    )
    if unloaded_count > len(all_results) * 0.1:
        raise RuntimeError(
            f"{unloaded_count} of {len(all_results)} pages never loaded"
        )

    # Debug: Check status codes of all results
    print("Debug: Status codes of all results:")
    for i, res in enumerate(all_results):
        status = getattr(res, "status_code", "NO_STATUS_CODE")
        url = getattr(res, "url", "NO_URL")
        print(f"  Result {i}: URL={url}, Status={status}")

    # Accept all 2xx/301 success codes, OR pages that carry real content despite
    # an anomalous status. Some anti-bot WAFs (e.g. SiteGround) serve the real
    # page with a 403/202 after the JS challenge clears — keep those, but still
    # reject genuine block/challenge pages.
    valid_pages = []
    dropped_block_urls = []
    for res in all_results:
        status = getattr(res, "status_code", None)
        if status is None:
            continue
        if 200 <= status <= 301:
            # Bot walls often serve their challenge page with a 200 (seen on
            # gefonline-sales.com), so a passing status alone doesn't mean the
            # content is real — without this check the interstitial would get
            # chunked and embedded as if it were the page. Require both
            # signals (challenge phrase + small body) before dropping, so a
            # real page that merely mentions a marker phrase is spared.
            html = getattr(res, "html", "") or ""
            if is_block_page(html) and visible_text_length(html) < MIN_REAL_TEXT_CHARS:
                url = getattr(res, "url", "?")
                dropped_block_urls.append(url)
                print(
                    f"🚫 Dropping challenge/block page served with status "
                    f"{status}: {url} ({len(html)} bytes)"
                )
                continue
            valid_pages.append(res)
        elif has_real_content(res):
            print(
                f"⚠️  Keeping {getattr(res, 'url', '?')} despite status {status}: "
                f"real content detected (anti-bot WAF likely)"
            )
            valid_pages.append(res)
    if dropped_block_urls:
        print(
            f"\n🚫 {len(dropped_block_urls)} page(s) were bot-challenge "
            f"interstitials and were NOT indexed. The crawler is being "
            f"blocked on these URLs:"
        )
        for url in dropped_block_urls:
            print(f"   {url}")
        print()
    print(f"Debug: After status filtering: {len(valid_pages)} valid pages")

    print("Post-processing results to remove links...")
    processed_pages = process_markdown_results(valid_pages)
    print(
        f"Debug: After process_markdown_results: "
        f"{len(processed_pages)} processed pages"
    )

    # Debug: Check if processed pages have markdown content
    print("Debug: Checking markdown content of processed pages:")
    for i, res in enumerate(processed_pages):
        url = getattr(res, "url", "NO_URL")
        markdown = getattr(res, "markdown", None)
        markdown_len = len(markdown) if markdown else 0
        print(f"  Processed {i}: URL={url}, Markdown len={markdown_len}")

    # Filter out empty content
    final_results = []
    custom_generator = create_custom_markdown_generator()

    for res in processed_pages:
        try:
            # Check if markdown generation failed (empty or just whitespace)
            if (
                not res.markdown
                or res.markdown.isspace()
                or len(res.markdown.strip()) <= 1
            ):
                print(
                    f"Markdown generation failed for {res.url}, trying custom generator..."
                )

                # Try custom markdown generator as fallback
                if hasattr(res, "html") and res.html:
                    custom_markdown = custom_generator.generate_markdown(
                        res.html, res.url
                    )
                    if custom_markdown and len(custom_markdown.strip()) > 10:
                        res.markdown = custom_markdown
                        print(f"✅ Custom markdown generation succeeded for {res.url}")
                    else:
                        print(
                            f"❌ Custom markdown generation also failed for {res.url}"
                        )
                        continue
                else:
                    print(f"❌ No HTML available for custom processing: {res.url}")
                    continue

            # Add metadata to the result object
            res.page_path = sanitize_filename(res.url)

            final_results.append(res)

        except Exception as e:
            print(f"❌ Failed to process page {res.url} due to: {e}")
            continue

    print(f"✅ Crawling complete! Processed {len(final_results)} unique pages")

    bandwidth.report(len(final_results))

    return final_results  # Return the processed results


BLOCK_PAGE_MARKERS = [
    "sgchallenge",
    "robot challenge",
    ".well-known/captcha",
    "checking your browser",
    "just a moment",
    "attention required",
    "access denied",
    "you have been blocked",
    "ddos protection",
    "verify you are human",
    # Challenge walls that come back with a 200 status (seen on
    # gefonline-sales.com): the page IS the interstitial, so these phrases
    # never appear as incidental script references on a real page.
    "you might be a robot",
    "prove you're a human",
    "complete the captcha",
    "403 - forbidden",
]

# Minimum amount of human-readable text for a page to count as real content.
# Deliberately measured on text, not raw HTML: a WAF block page can be huge and
# still say nothing. SiteGround's 403 wall is ~80KB of inline CSS and decorative
# SVG wrapped around 65 characters ("Access to this page is forbidden.") — a
# raw-byte threshold waves it straight through into the index.
MIN_REAL_TEXT_CHARS = 500

_NON_TEXT_TAGS_RE = re.compile(r"(?is)<(script|style|svg|noscript|template)\b.*?</\1>")
_HTML_COMMENT_RE = re.compile(r"(?s)<!--.*?-->")
_HTML_TAG_RE = re.compile(r"(?s)<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def visible_text_length(html):
    """Length of the human-readable text in ``html``, ignoring markup and assets."""
    if not html:
        return 0
    text = _NON_TEXT_TAGS_RE.sub(" ", html)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    return len(_WHITESPACE_RE.sub(" ", text).strip())


def is_block_page(html):
    """Return True if the HTML looks like an anti-bot challenge or block page."""
    low = (html or "").lower()
    return any(marker in low for marker in BLOCK_PAGE_MARKERS)


def has_real_content(result):
    """Return True if a result carries substantial real content (not a block page).

    Used to keep pages that an anti-bot WAF serves with an anomalous status code
    (e.g. 403/202) after a JS challenge has cleared.
    """
    html = getattr(result, "html", "") or ""
    return visible_text_length(html) >= MIN_REAL_TEXT_CHARS and not is_block_page(html)


def check_captcha_indicators(result, url):
    """
    Check HTML content for captcha indicators and log warnings.
    
    Args:
        result: Crawler result object
        url: URL that was crawled
    """
    html = result.html if hasattr(result, 'html') and result.html else ""
    status_code = getattr(result, 'status_code', None)

    if not html:
        # crawl4ai swallows launch/navigation exceptions into a failed result,
        # so error_message is the only place a browser-level fault (bad proxy,
        # DNS, TLS) is visible — without it every such fault looks like a block.
        error = getattr(result, 'error_message', None)
        print(f"⚠️  No HTML content for {url} (Status: {status_code})")
        if error:
            print(f"   ↳ crawl4ai error: {error}")
        return

    html_lower = html.lower()

    # A page that merely *references* a captcha library is not blocked. Modern
    # stacks (Shopify, WordPress) load invisible reCAPTCHA v3 on every page to
    # protect their forms, so "recaptcha"/"hcaptcha"/"captcha" appear in a
    # <script> tag on a perfectly readable 200-OK page. Warning on those buries
    # real blocks under hundreds of false positives (Bend Soap: 562 warnings, 0
    # actual blocks). We only warn on a real block *symptom*:
    #
    #   1. a challenge-wall phrase — copy that only renders when the page IS the
    #      interstitial, never as an incidental script reference (the shared
    #      BLOCK_PAGE_MARKERS list, same one the status filter drops on), or
    #   2. a blocking HTTP status (403/429/503), or
    #   3. a suspiciously empty body on a 200 (the classic stripped block page).
    found_phrases = [p for p in BLOCK_PAGE_MARKERS if p in html_lower]
    is_error_status = status_code in (403, 429, 503)
    is_tiny = len(html) < 5000 and status_code == 200

    if found_phrases or is_error_status or is_tiny:
        print(f"\n🚨 CAPTCHA/BLOCK WARNING for {url}:")
        print(f"   Status code: {status_code}")
        if found_phrases:
            print(f"   Challenge phrases: {', '.join(found_phrases)}")
        print(f"   HTML length: {len(html)} bytes")

        if "recaptcha" in html_lower:
            print(f"   ⚠️  reCAPTCHA present on page")
        if "hcaptcha" in html_lower:
            print(f"   ⚠️  hCaptcha present on page")
        if "cloudflare" in html_lower:
            print(f"   ⚠️  Cloudflare protection detected!")
        if is_tiny:
            print(f"   ⚠️  Body suspiciously small — likely a stripped block page")

        preview = html[:500].replace('\n', ' ').strip()
        print(f"   HTML preview: {preview}...")
        print()

    # Explain the specific error status when one of the blocking codes fired.
    if status_code in [403, 429, 503]:
        print(f"⚠️  HTTP ERROR for {url}:")
        print(f"   Status code: {status_code}")
        if status_code == 403:
            print(f"   This usually means access forbidden - check IP whitelisting")
        elif status_code == 429:
            print(f"   Rate limit exceeded - try reducing batch_size or adding delays")
        elif status_code == 503:
            print(f"   Service unavailable - might be blocking bots")
        print()


def get_captcha_detection_js():
    """Return JavaScript code that detects captcha elements and logs them."""
    return """
    (async () => {
        // Common captcha indicators
        const captchaSelectors = [
            '#captcha',
            '.captcha',
            '[id*="captcha"]',
            '[class*="captcha"]',
            '[id*="recaptcha"]',
            '[class*="recaptcha"]',
            '[id*="hcaptcha"]',
            '[class*="hcaptcha"]',
            'iframe[src*="recaptcha"]',
            'iframe[src*="hcaptcha"]',
            '[data-sitekey]', // reCAPTCHA sitekey
        ];
        
        const captchaElements = [];
        captchaSelectors.forEach(selector => {
            try {
                const elements = document.querySelectorAll(selector);
                elements.forEach(el => {
                    const style = window.getComputedStyle(el);
                    captchaElements.push({
                        selector: selector,
                        tagName: el.tagName,
                        id: el.id,
                        className: el.className,
                        visible: style.display !== 'none' && style.visibility !== 'hidden',
                        text: el.textContent?.substring(0, 100) || ''
                    });
                });
            } catch (e) {
                // Ignore selector errors
            }
        });
        
        // Check page title and body text for captcha keywords
        const pageText = document.body?.textContent?.toLowerCase() || '';
        const captchaKeywords = [
            'captcha', 
            'verify you are human', 
            'robot', 
            'challenge',
            'checking your browser',
            'just a moment',
            'ddos protection'
        ];
        const foundKeywords = captchaKeywords.filter(keyword => pageText.includes(keyword));
        
        // Log findings
        if (captchaElements.length > 0 || foundKeywords.length > 0) {
            console.log('🚨 CAPTCHA DETECTED:', {
                elements: captchaElements,
                keywords: foundKeywords,
                pageTitle: document.title,
                url: window.location.href
            });
        }
        
        return {
            captchaFound: captchaElements.length > 0 || foundKeywords.length > 0,
            elements: captchaElements,
            keywords: foundKeywords
        };
    })();
    """


def get_ip_check_js():
    """Return JavaScript code that checks the IP address the site sees."""
    return """
    (async () => {
        try {
            // Try to get IP from a service
            const response = await fetch('https://api.ipify.org?format=json');
            const data = await response.json();
            console.log('🌐 Browser-detected IP:', data.ip);
            return data.ip;
        } catch (e) {
            console.log('Could not detect IP:', e);
            return null;
        }
    })();
    """


def get_progressive_scroll_js():
    """Return JavaScript code that progressively scrolls the page to load lazy content.
    
    This script scrolls the page in increments, waiting for content to load at each step.
    It's more effective than scan_full_page for sites with lazy-loaded content.
    """
    return """
    (async () => {
        const scrollDelay = 250; // Wait 250ms between scrolls
        const maxScrolls = 6; // Maximum number of scroll attempts — RAG cares
        // about a page's real (usually server-rendered) body text, not content
        // buried behind an infinite-scroll carousel. Sites with a lazy widget
        // that never "settles" (recommended products, reviews) used to burn
        // the full budget here — up to 10s/page at the old 20 x 500ms ceiling.

        let lastHeight = document.body.scrollHeight;
        let scrollCount = 0;
        let stableReads = 0;

        while (scrollCount < maxScrolls) {
            // Scroll to bottom
            window.scrollTo(0, document.body.scrollHeight);

            // Wait for content to load
            await new Promise(resolve => setTimeout(resolve, scrollDelay));

            // Check if new content loaded
            let newHeight = document.body.scrollHeight;
            if (newHeight === lastHeight) {
                // No new content — stop as soon as it's stable once, rather
                // than waiting for 3 back-to-back unchanged reads.
                stableReads++;
                if (stableReads >= 1) break;
            } else {
                stableReads = 0;
            }

            lastHeight = newHeight;
            scrollCount++;
        }

        // Scroll back to top for complete capture
        window.scrollTo(0, 0);
        await new Promise(resolve => setTimeout(resolve, 200));
    })();
    """


def get_hidden_elements_removal_js():
    """Return JavaScript code that removes hidden elements from the DOM.

    This script runs in the browser context and removes elements that are
    hidden via CSS or HTML attributes to clean up the page before scraping.
    """
    return """
    (async () => {
        function isElementHidden(el) {
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || 
                style.visibility === 'hidden') {
                return true;
            }
            if (el.getAttribute('hidden') !== null || 
                el.getAttribute('aria-hidden') === 'true') {
                return true;
            }
            return false;
        }

        if (document.body) {
            const elements = document.body.querySelectorAll('*');
            for (let el of elements) {
                if (isElementHidden(el)) {
                    el.remove();
                }
            }
        }
    })();
    """


def get_universal_structure_fix_js():
    """Return JavaScript that detects and fixes inverted content structures across various site builders.

    This script runs in the browser context to identify and reorder elements where content appears before its logical heading - a common issue in sites built with visual builders
    like Wix, Squarespace, etc.
    """
    return """
    (async () => {
        const baseTextSize = document.documentElement.style.fontSize;
        const baseTextSizePx = parseFloat(baseTextSize);
        
        function isLikelyHeading(el) {
            if (!el) return false;
            const text = el.textContent.trim();
            if (!text || text.length > 120) return false;

            if (el.querySelector('h1,h2,h3,h4,h5,h6')) return true;

            const style = window.getComputedStyle(el);
            const fontSize = parseFloat(style.fontSize);
            const fontWeight = parseInt(style.fontWeight);

            return (fontSize >= baseTextSizePx * 1.2 || fontWeight >= 600);
        }

        function isLikelyContent(el) {
            if (!el) return false;
            const text = el.textContent.trim();
            if (text.length > 150) return true;
            if (el.querySelectorAll('p, ul, ol, li').length >= 3) return true;

            return false;
        }

        // Go through all containers
        document.querySelectorAll('div, section, article').forEach(container => {
            const children = Array.from(container.children);
            for (let i = 0; i < children.length - 1; i++) {
                const current = children[i];
                const next = children[i + 1];

                if (
                    isLikelyContent(current) &&
                    isLikelyHeading(next) &&
                    !(i > 0 && isLikelyHeading(children[i - 1]))
                ) {
                    try {
                        container.insertBefore(next, current);
                    } catch (e) {
                        // fallback in case insertBefore fails
                        const temp = next.cloneNode(true);
                        container.insertBefore(temp, current);
                        next.remove();
                    }
                }
            }
        });
    })();
    """


def get_dialogue_foundry_removal_js():
    """Return JavaScript code that removes Dialogue Foundry app elements from the DOM.

    This script removes elements with ID 'dialogue-foundry-app' which can
    interfere with content extraction.
    """
    return """
    (async () => {
        // Find and remove elements with ID 'dialogue-foundry-app'
        const dialogueElements = document.querySelectorAll('#dialogue-foundry-app');
        
        if (dialogueElements.length > 0) {
            console.log(`Found ${dialogueElements.length} dialogue-foundry elements`);
            
            dialogueElements.forEach(el => {
                el.remove();
            });
        }
    })();
    """


def normalize_url(url):
    """
    Normalize a URL by removing query parameters and fragments.

    Args:
        url (str): The URL to normalize

    Returns:
        str: Normalized URL with only scheme, netloc, and path
    """
    parsed = urlparse(url)
    # Keep only scheme, netloc, and path components
    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip("/") or "/",  # Keep slash only for root
            "",  # Remove params
            "",  # Remove query
            "",  # Remove fragment
        )
    )
    return normalized


def should_exclude_path(url, excluded_paths):
    """
    Check if a URL should be excluded based on excluded paths.

    Args:
        url (str): The URL to check
        excluded_paths (List[str]): List of path patterns to exclude

    Returns:
        bool: True if URL should be excluded, False otherwise
    """
    if not excluded_paths:
        return False

    for excluded_path in excluded_paths:
        if excluded_path in url:
            return True
    return False


# Extensions that are genuinely downloadable assets rather than crawlable pages.
# Anything else is followed — crucially including .html/.php/.aspx, which ARE
# pages. Treating every dotted path as a file meant a site whose links end in
# .html (e.g. /dinner/index.html) had its entire link graph discarded and only
# the start URL was ever indexed.
NON_PAGE_EXTENSIONS = frozenset(
    [
        # images
        "jpg", "jpeg", "png", "gif", "svg", "webp", "ico", "bmp", "tiff", "avif",
        # documents
        "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "csv",
        # archives / binaries
        "zip", "gz", "tar", "rar", "7z", "dmg", "exe", "pkg",
        # media
        "mp3", "mp4", "avi", "mov", "wmv", "webm", "wav", "ogg", "m4a",
        # assets / feeds
        "css", "js", "json", "xml", "rss", "woff", "woff2", "ttf", "eot",
    ]
)


def is_file_url(url):
    """Check if a URL points to a non-page asset that shouldn't be crawled.

    Args:
        url (str): The URL to check

    Returns:
        bool: True if the URL points to a downloadable asset, False if it's a
              page worth crawling (including extensionless and .html URLs).
    """
    path = urlparse(url).path.lower()
    if "." not in path:
        return False

    return path.rpartition(".")[2] in NON_PAGE_EXTENSIONS


def is_valid_web_url(url):
    """Check if a URL is a valid web link with HTTPS.

    Args:
        url (str): The URL to check

    Returns:
        bool: True if the URL is a valid HTTPS web link, False otherwise
    """
    try:
        parsed_url = urlparse(url)
        return (
            parsed_url.scheme in ("http", "https")
            and parsed_url.netloc  # Ensures there's a domain
            and "." in parsed_url.netloc  # Basic domain validation
        )
    except Exception:
        return False


def extract_links_from_html(html, base_url):
    """Extract internal links directly from HTML when markdown conversion fails.

    Args:
        html (str): The HTML content to extract links from
        base_url (str): The base URL to determine internal vs external links

    Returns:
        list: List of internal link URLs
    """
    import re
    from urllib.parse import urljoin, urlparse

    # Extract all href attributes from anchor tags
    href_pattern = r'<a[^>]*href=["\']([^"\']*)["\'][^>]*>'
    all_links = re.findall(href_pattern, html)

    # Parse base URL to get domain
    base_domain = urlparse(base_url).netloc.lower()

    internal_links = []
    for link in all_links:
        # Skip empty links, fragments, and javascript
        if not link or link.startswith("#") or link.startswith("javascript:"):
            continue

        # Convert relative URLs to absolute
        absolute_url = urljoin(base_url, link)
        parsed_link = urlparse(absolute_url)

        # Check if it's an internal link (same domain)
        if parsed_link.netloc.lower() == base_domain:
            internal_links.append(absolute_url)

    return internal_links
