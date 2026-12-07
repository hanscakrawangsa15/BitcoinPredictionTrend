"""
Backfill the thin 2018-2020 Bitcoin news gap using GDELT's DOC 2.0 API.

Why GDELT: it's a free, no-signup, official (Google-hosted) global news index
covering full-text articles from ~Feb 2017 onward, with real article
title+url+date we can verify and merge into news_bitcoin_clean.csv the same
way as the other verified sources (cryptocompare / crypto_parsed_2013_2017).

IMPORTANT - rate limiting: GDELT enforces roughly 1 request / 5 seconds per
IP, and this can trip into a longer 429 cooldown if the IP is shared (CGNAT)
or was recently over quota. This script is deliberately sequential (no
threads), waits MIN_INTERVAL between requests, and retries 429s with
increasing backoff (up to MAX_RETRIES). If a day is still blocked after that,
the script does NOT give up - it sleeps COOLDOWN_SECONDS and retries the
SAME day, forever, since this network's block has been observed to come and
go unpredictably over hours. This makes the script safe to leave running
unattended for a long time (background/nohup) - it will simply make no
progress during blocked stretches and resume automatically once GDELT allows
requests again. Do NOT shorten MIN_INTERVAL/COOLDOWN_SECONDS to "speed it
up" - that makes the block worse/longer.

Resumable: processed days are tracked in data/gdelt_progress.log (one date
per line) and skipped on restart. Results are appended to
data/news_gdelt_gap.csv as they come in.

Coverage: daily windows across 2018-01-01..2020-12-31 (the real gap; 2013-2017
and 2021+ are already well covered in news_bitcoin_clean.csv). GDELT's DOC API
caps each query at 250 records - for global "bitcoin" coverage in 2018-2020
that's normally enough per day, but a WARNING is logged for any day that
returns exactly 250 (possible truncation) so it can be re-split into two
half-day windows later if needed.

Usage:
    python3 scripts/fetch_gdelt_gap.py
Re-run any time to resume; safe to Ctrl-C.
"""
import csv
import os
import time
from datetime import date, timedelta

import requests

API = "https://api.gdeltproject.org/api/v2/doc/doc"
OUT_CSV = "data/news_gdelt_gap.csv"
PROGRESS = "data/gdelt_progress.log"

START = date(2018, 1, 1)
END = date(2020, 12, 31)

QUERY = "bitcoin sourcelang:english"
MAXRECORDS = 250
MIN_INTERVAL = 6.0  # seconds between requests, deliberately above GDELT's stated 5s minimum
MAX_RETRIES = 5
BACKOFF_BASE = 15  # seconds; doubles each retry (15, 30, 60, 120, 240)
COOLDOWN_SECONDS = 900  # when a day stays blocked after MAX_RETRIES, sleep this long and retry
                         # the SAME day instead of giving up - meant for unattended multi-hour runs

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def daterange(d0, d1):
    d = d0
    while d <= d1:
        yield d
        d += timedelta(days=1)


def fetch_day(d):
    start = d.strftime("%Y%m%d000000")
    end = d.strftime("%Y%m%d235959")
    params = {
        "query": QUERY,
        "mode": "artlist",
        "format": "json",
        "maxrecords": str(MAXRECORDS),
        "startdatetime": start,
        "enddatetime": end,
    }
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        except requests.exceptions.RequestException as e:
            print(f"  [{d}] network error {type(e).__name__}, retry {attempt+1}/{MAX_RETRIES}")
            time.sleep(BACKOFF_BASE * (2 ** attempt))
            continue

        if r.status_code == 429:
            wait = BACKOFF_BASE * (2 ** attempt)
            print(f"  [{d}] 429 rate-limited, backing off {wait}s (attempt {attempt+1}/{MAX_RETRIES})")
            time.sleep(wait)
            continue
        if r.status_code != 200:
            print(f"  [{d}] HTTP {r.status_code}, giving up on this day: {r.text[:200]}")
            return None
        try:
            data = r.json()
        except ValueError:
            print(f"  [{d}] non-JSON response, giving up on this day: {r.text[:200]}")
            return None
        return data.get("articles", [])

    print(f"  [{d}] still rate-limited after {MAX_RETRIES} retries - GDELT is likely blocking "
          f"this IP right now. Stop and re-run this script later (try again in a few hours).")
    return "BLOCKED"


def main():
    done_days = set()
    if os.path.exists(PROGRESS):
        with open(PROGRESS) as f:
            done_days = {line.strip() for line in f if line.strip()}

    write_header = not os.path.exists(OUT_CSV) or os.path.getsize(OUT_CSV) == 0
    out_f = open(OUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.writer(out_f)
    if write_header:
        writer.writerow(["date", "title", "source", "url", "source_db"])
        out_f.flush()

    all_days = list(daterange(START, END))
    todo = [d for d in all_days if d.isoformat() not in done_days]
    print(f"Total days: {len(all_days)}, already done: {len(done_days)}, todo: {len(todo)}")

    progress_f = open(PROGRESS, "a")
    total_articles = 0
    t0 = time.time()

    i = 0
    while i < len(todo):
        d = todo[i]
        req_start = time.time()
        articles = fetch_day(d)

        if articles == "BLOCKED":
            print(f"  [{d}] still blocked - cooling down {COOLDOWN_SECONDS}s then retrying "
                  f"the same day (not giving up, this is meant to run unattended)", flush=True)
            time.sleep(COOLDOWN_SECONDS)
            continue  # retry the same day, don't advance i

        if articles is not None:
            for a in articles:
                title = (a.get("title") or "").strip()
                url = a.get("url") or ""
                if not title or not url:
                    continue
                seendate = a.get("seendate", "")
                article_date = seendate[:8]
                article_date = f"{article_date[0:4]}-{article_date[4:6]}-{article_date[6:8]}" if len(article_date) == 8 else d.isoformat()
                domain = a.get("domain", "")
                writer.writerow([article_date, title, domain, url, "gdelt"])
            out_f.flush()
            total_articles += len(articles)
            if len(articles) >= MAXRECORDS:
                print(f"  [{d}] WARNING: hit the {MAXRECORDS}-record cap, this day may be truncated", flush=True)

        progress_f.write(d.isoformat() + "\n")
        progress_f.flush()

        if (i + 1) % 20 == 0 or i == len(todo) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta_min = (len(todo) - i - 1) / rate / 60 if rate > 0 else float("inf")
            print(f"[{i+1}/{len(todo)}] {d} done, {total_articles} articles so far, "
                  f"eta={eta_min:.1f}min", flush=True)

        elapsed_req = time.time() - req_start
        if elapsed_req < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - elapsed_req)

        i += 1

    progress_f.close()
    out_f.close()
    print(f"DONE (or paused). {total_articles} raw articles written to {OUT_CSV}")
    print("Next: run scripts/clean_gdelt_gap.py to filter to Bitcoin-primary, non-spam rows "
          "and merge into news_bitcoin_clean.csv.")


if __name__ == "__main__":
    main()
