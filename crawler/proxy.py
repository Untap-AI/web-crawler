from crawl4ai.async_configs import ProxyConfig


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
