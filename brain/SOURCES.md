# External data sources: access decisions (checked 2026-11-28)

Rule: respect each site's terms of service and robots.txt; skip any source that forbids automated access. Every decision below is enforced by `config/external_sources.json` (`enabled`), read by `scripts/collect_external.py`.

| source | what | robots.txt | terms of use | decision |
|---|---|---|---|---|
| NSE archives `nsearchives.nseindia.com/content/equities/bulk.csv`, `block.csv` | daily bulk and block deals (official public files) | no robots.txt served (the host returns an HTML 404 page) | not read: the terms page timed out from the fetch tool | **enabled**, same basis as the bhavcopy files Sensei already downloads; one request per file per day; owner to confirm the terms |
| NSE website APIs `www.nseindia.com/api/...` (corporate announcements, insider trading / PIT) | announcements, insider trades | robots.txt not readable (site returns 403 to scripts) | not read | **skipped**: the API sits behind bot protection that needs browser cookies; getting around it would bypass an access control |
| Google News RSS `news.google.com/rss/...` | headlines for broker calls | `User-agent: *  Disallow: /` (only the home page, topics, stories and similar pages are allowed; `/rss/` is not) | – | **skipped** for the new collector. Note: the existing `scripts/news_rss.py` (built before this phase) reads the same feeds; the owner should decide whether to keep it |
| Google Trends | search interest | `Disallow: /explore?`, `/trends/explore?`; unofficial libraries call internal endpoints | Google's terms bar automated access outside its published APIs | **skipped** |
| Reddit | mention counts | the site blocks scripts and asks for registered developer credentials | Reddit Data API terms (OAuth app required) | **skipped** until the owner registers a free API app; then it can be added |
| Economic Times RSS (`/markets/stocks/rssfeeds/2146842.cms`) | headlines | `User-agent: *` allows the feed path (only `/*rssarticleshow*` and ad/feed widgets are disallowed) | not read (the fetch tool is refused by the host) | **disabled, pending owner review of the terms** |
| Moneycontrol RSS (`/rss/buzzingstocks.xml`) | headlines | `User-Agent: *` does not disallow `/rss/` | not read (fetch refused) | **disabled, pending owner review** |
| Business Standard RSS (`/rss/markets-106.rss`) | headlines | `User-agent: *` allows `/` (disallows `/api/`, `/search?` and assets) | not read (HTTP 403 to the fetch tool) | **disabled, pending owner review** |
| Livemint RSS (`/rss/markets`) | headlines | `User-agent: *` allows `/` except listed pages | not read (fetch refused) | **disabled, pending owner review** |

To enable a publisher feed after reading its terms: set `"enabled": true` and fill `"tos_checked"` (date and the clause relied on) in `config/external_sources.json`. The collector stores only the headline, link, publisher and timestamps, never article text.

Point-in-time rules (all sources): every row carries `collected_at` (UTC). A headline counts as a call only if it was collected within 2 days of its publication time, so feeds that return old items never create backdated calls. These rows become model features only after 6 to 12 months of collected history; nothing is backfilled.
