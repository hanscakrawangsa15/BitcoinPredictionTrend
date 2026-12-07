"""
Stage 2: live-check every URL in data/news_bitcoin_stage1.csv.

Design goals (per user's request: remove links that are truly "page not found" /
"page removed", but do NOT punish sites that just rate-limit or bot-block us):

- Per-domain concurrency cap + minimum delay between requests (be polite, avoid
  triggering more blocking than we already see).
- Retries with backoff for transient signals (429, 5xx, timeouts, connection
  errors) - these are NOT considered dead.
- Only classified as 'dead' when we get a real 404/410 after retries, or a 200
  response whose body clearly says the article/page was removed (soft-404).
- 403/401/451 and still-unreachable-after-retries are classified as
  'unverified' and KEPT in the dataset (we cannot prove they are dead).
- Resumable: results are appended to data/linkcheck_results.csv as they land,
  and already-checked URLs are skipped on restart.
"""
import csv
import os
import re
import threading
import time
from collections import defaultdict
from urllib.parse import urlparse

import pandas as pd
import requests

STAGE1 = "data/news_bitcoin_stage1.csv"
RESULTS = "data/linkcheck_results.csv"
LOG = "data/linkcheck_progress.log"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TRANSIENT_STATUS = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526}
MAX_RETRIES = 2
BACKOFF = [4, 10]  # seconds, indexed by retry attempt
TIMEOUT = 10
GLOBAL_WORKERS = 50
PER_DOMAIN_CONCURRENCY = 4
PER_DOMAIN_MIN_INTERVAL = 0.5  # seconds between request starts, same domain

SOFT_404_PATTERNS = re.compile(
    r"page not found|content not found|article not found|"
    r"this page (doesn.t|does not) exist|"
    r"we couldn.t find|could not be found|no longer (available|exists)|"
    r"page (has been )?removed|has been deleted|"
    r"404[ -]?(error|not found)|oops.{0,20}(not found|doesn.t exist)",
    re.IGNORECASE,
)

domain_locks = defaultdict(lambda: threading.Semaphore(PER_DOMAIN_CONCURRENCY))
domain_last_time = defaultdict(float)
domain_time_lock = threading.Lock()
results_lock = threading.Lock()
progress_lock = threading.Lock()
counters = defaultdict(int)


def domain_of(url):
    try:
        return urlparse(url).netloc
    except Exception:
        return "unknown"


def throttle(domain):
    with domain_time_lock:
        last = domain_last_time[domain]
        now = time.time()
        wait = last + PER_DOMAIN_MIN_INTERVAL - now
        if wait > 0:
            domain_last_time[domain] = last + PER_DOMAIN_MIN_INTERVAL
        else:
            domain_last_time[domain] = now
    if wait > 0:
        time.sleep(wait)


def check_one(url):
    domain = domain_of(url)
    sess = requests.Session()
    sess.headers.update(HEADERS)

    last_status = None
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        with domain_locks[domain]:
            throttle(domain)
            try:
                r = sess.get(url, timeout=TIMEOUT, allow_redirects=True)
                last_status = r.status_code
                if r.status_code in (404, 410):
                    return url, r.status_code, "dead"
                if r.status_code in TRANSIENT_STATUS:
                    last_err = None
                elif 200 <= r.status_code < 300:
                    body = r.text[:20000] if r.text else ""
                    if SOFT_404_PATTERNS.search(body):
                        return url, r.status_code, "dead_soft404"
                    return url, r.status_code, "alive"
                elif r.status_code in (401, 403, 451):
                    return url, r.status_code, "unverified_blocked"
                else:
                    return url, r.status_code, "unverified_other"
            except requests.exceptions.RequestException as e:
                last_err = type(e).__name__
                last_status = None
        if attempt < MAX_RETRIES:
            time.sleep(BACKOFF[attempt])

    if last_status in TRANSIENT_STATUS:
        return url, last_status, "unverified_ratelimited"
    return url, (last_status or f"ERR:{last_err}"), "unverified_unreachable"


def main():
    df = pd.read_csv(STAGE1, low_memory=False)
    all_urls = df["url"].tolist()

    done = set()
    if os.path.exists(RESULTS):
        with open(RESULTS, newline="") as f:
            for row in csv.DictReader(f):
                done.add(row["url"])

    todo = [u for u in all_urls if u not in done]

    write_header = not os.path.exists(RESULTS) or os.path.getsize(RESULTS) == 0
    results_file = open(RESULTS, "a", newline="")
    writer = csv.writer(results_file)
    if write_header:
        writer.writerow(["url", "status", "classification", "checked_at"])
        results_file.flush()

    total = len(all_urls)
    start_done = len(done)
    print(f"Total URLs: {total}, already done: {start_done}, todo: {len(todo)}", flush=True)

    import concurrent.futures

    processed = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=GLOBAL_WORKERS) as ex:
        futures = {ex.submit(check_one, u): u for u in todo}
        for fut in concurrent.futures.as_completed(futures):
            url = futures[fut]
            try:
                url, status, cls = fut.result()
            except Exception as e:
                status, cls = f"ERR:{type(e).__name__}", "unverified_unreachable"
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            with results_lock:
                writer.writerow([url, status, cls, ts])
                results_file.flush()
            with progress_lock:
                processed += 1
                counters[cls] += 1
                if processed % 100 == 0 or processed == len(todo):
                    elapsed = time.time() - t0
                    rate = processed / elapsed if elapsed > 0 else 0
                    remaining = len(todo) - processed
                    eta_min = (remaining / rate / 60) if rate > 0 else float("inf")
                    msg = (
                        f"[{processed}/{len(todo)}] done={start_done + processed}/{total} "
                        f"rate={rate:.2f}/s eta={eta_min:.1f}min "
                        f"counts={dict(counters)}"
                    )
                    print(msg, flush=True)
                    with open(LOG, "a") as lf:
                        lf.write(msg + "\n")

    results_file.close()
    print("DONE", flush=True)
    with open(LOG, "a") as lf:
        lf.write("DONE\n")


if __name__ == "__main__":
    main()
