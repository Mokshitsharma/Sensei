# External data sources: access decisions (checked 2026-11-28)

Rule: respect each site's terms of service and robots.txt; skip any source that forbids automated access. Every decision below is enforced by `config/external_sources.json` (`enabled`), read by `scripts/collect_external.py`.

| source | what | robots.txt | terms of use | decision |
|---|---|---|---|---|
| NSE archives `nsearchives.nseindia.com/content/equities/bulk.csv`, `block.csv` | daily bulk and block deals (official public files) | no robots.txt served (the host returns an HTML 404 page) | not read: the terms page timed out from the fetch tool | **enabled**, same basis as the bhavcopy files Sensei already downloads; one request per file per day; owner to confirm the terms |
| NSE website APIs `www.nseindia.com/api/...` (corporate announcements, insider trading / PIT) | announcements, insider trades | robots.txt not readable (site returns 403 to scripts) | not read | **skipped**: the API sits behind bot protection that needs browser cookies; getting around it would bypass an access control |
| Google News RSS `news.google.com/rss/...` | headlines | `User-agent: *  Disallow: /` (only the home page, topics, stories and similar pages are allowed; `/rss/` is not) | – | **off everywhere** (2026-11-28): not used by the new collector; `scripts/news_rss.py` removed from the active pipeline (steps commented out in `scripts/daily_forward.cmd`, header note in the script); the live headline fetch of the older app (`src/data/news.py fetch_news`, used by `api/compute.py` and `app.py`) returns nothing unless `SENSEI_GOOGLE_NEWS=1`. News features are not a default input of any model |
| Google Trends | search interest | `Disallow: /explore?`, `/trends/explore?`; unofficial libraries call internal endpoints | Google's terms bar automated access outside its published APIs | **skipped** |
| Reddit | mention counts | the site blocks scripts and asks for registered developer credentials | Reddit Data API terms (OAuth app required) | **skipped** until the owner registers a free API app; then it can be added |
| Economic Times RSS (`/markets/stocks/rssfeeds/2146842.cms`) | headlines | `User-agent: *` allows the feed path | read 2026-11-28 (below) | **keep off** |
| Moneycontrol RSS (`/rss/buzzingstocks.xml`) | headlines | `User-Agent: *` does not disallow `/rss/` | could not be read: `/terms-use` and `/rss/` return HTTP 503 to scripts (bot protection) | **keep off** until the owner reads the terms in a browser |
| Business Standard RSS (`/rss/markets-106.rss`) | headlines | `User-agent: *` allows `/` | read 2026-11-28 (below) | **keep off** |
| Livemint RSS (`/rss/markets`) | headlines | `User-agent: *` allows `/` except listed pages | read 2026-11-28 (below) | **keep off** |

To enable a publisher feed after reading its terms: set `"enabled": true` and fill `"tos_checked"` (date and the clause relied on) in `config/external_sources.json`. The collector stores only the headline, link, publisher and timestamps, never article text.

Point-in-time rules (all sources): every row carries `collected_at` (UTC). A headline counts as a call only if it was collected within 2 days of its publication time, so feeds that return old items never create backdated calls. These rows become model features only after 6 to 12 months of collected history; nothing is backfilled.

## Publisher terms of use (read 2026-11-28)

robots.txt allows all four feed paths, but robots.txt is only a crawling convention; the terms decide what may be done
with the content. Pages were downloaded once each and read; quotes are from those pages.

| source | what the terms allow | recommendation |
|---|---|---|
| Economic Times (`/rss.cms` RSS terms; `/termsofuse.cms`) | RSS "is a free service offered by TIL to individuals for personal, non-commercial use"; "TIL forbids you from any attempts at displaying, hosting, aggregating, reselling or putting to commercial use … TIL's RSS feeds". Site terms: "You may not (whether directly or through the use of any software program) create a database … by regularly or systematically downloading and storing all or any part of the pages". | **keep off**: a daily stored headline table is a systematic database and Sensei's analyst table would display/aggregate it |
| Business Standard (`/terms-conditions`) | Prohibits using "robots, spiders, scripts … designed to data mine or scrape the Content, data or information from the Services, or otherwise … collect the Content … using automated means", and says its "robots.txt notice does not constitute BSPL's prior written consent". | **keep off** |
| Mint / HT Media (`/terms-of-use`) | Licence "strictly for personal, non-commercial use"; "you must not use robots, spiders, crawlers, scrapers, or similar tools to access, copy, cache, archive, or index the Services"; "Automated scraping/crawling/bulk downloading is prohibited"; feeds "may be subject to separate terms". | **keep off** |
| Moneycontrol (`/terms-use`) | Not readable by script (HTTP 503); content unknown. | **keep off** until the owner reads the terms in a browser |

Consequence: the "Sensei vs analysts" table stays empty unless a source that licenses automated use is found
(a paid content licence would, but is outside the free-only rule; an exchange or broker feed whose terms allow automated use is the other route).
The collector code stays (disabled in `config/external_sources.json`).
