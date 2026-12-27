# Web crawler

Crawls each company's website and keeps its Upstash search index in step, so its chatbot answers from the current site.

## How a crawl works

1. `sitecrawl/fetch.py` finds pages from the sitemap and from links, over plain HTTP. A browser opens only pages that come back blocked or empty.
2. `sitecrawl/clean.py` removes menus, forms and widget text by rule, and skips events that are over.
3. `sitecrawl/chunk.py` splits pages at their headings and stores text shared by most pages once.
4. `sitecrawl/store.py` uploads new or changed chunks, then deletes the ones that are gone.

No AI is used during a crawl. If a crawl finds under 70% of the last good run's chunks, nothing is changed.

## Commands

```bash
venv/bin/python run_all.py                       # crawl every company
venv/bin/python run_all.py --dry-run NAME        # crawl one, upload nothing
venv/bin/python weekly_report.py --print         # show the weekly report
```

If a site really did shrink, publish it once with `orchestrator.py --accept`, with that company's settings in the environment.

## Setup

Each company has a settings file, `~/.config/web-crawlers/NAME.env`, holding `START_URLS`, `UPSTASH_NAMESPACE`, `UPSTASH_VECTOR_REST_URL`, `UPSTASH_VECTOR_REST_TOKEN`, `OPENAI_API_KEY` (weekly score only) and `SENDGRID_API_KEY`. `EXCLUDED_PATHS` is optional.

`launchd/` holds the two schedules: every night at midnight Pacific, and the report email on Monday at 9:00 local time. The nightly job is set to 16:00 and 17:00, which are midnight Pacific in Japan. **Change those hours if the Mac's time zone changes.**

`scrape_page.py` is separate: demo-setup uses it to read a site's brand.
