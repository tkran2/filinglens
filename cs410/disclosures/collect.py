"""Download dated 10-K metadata, filing HTML and adjusted daily closes."""

import argparse
import csv
import gzip
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

lock = threading.Lock()
next_start = 0.0


def fetch(url, agent):
    global next_start
    for attempt in range(3):
        with lock:
            time.sleep(max(0, next_start - time.monotonic()))
            next_start = time.monotonic() + 0.27
        try:
            with urlopen(
                Request(url, headers={"User-Agent": agent}), timeout=25
            ) as resp:
                return resp.read()
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
            time.sleep(max(2**attempt, int(exc.headers.get("Retry-After", "0") or 0)))
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def cache_file(path, producer):
    if path.exists():
        return path.read_bytes()
    content = producer()
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(path)
    return content


def manifest(symbol, cik, start, end, root, agent):
    base = "https://data.sec.gov/submissions/"

    def get(name):
        return json.loads(
            cache_file(root / "meta" / name, lambda: fetch(base + name, agent))
        )

    data = get(f"CIK{int(cik):010}.json")["filings"]
    blocks = [data["recent"]]
    for part in data["files"]:
        if part["filingFrom"] <= end and part["filingTo"] >= start:
            blocks.append(get(part["name"]))
    rows = {}
    for block in blocks:
        for i, form in enumerate(block["form"]):
            filed = block["filingDate"][i]
            if form != "10-K" or not start <= filed <= end:
                continue
            acc = block["accessionNumber"][i]
            doc = block["primaryDocument"][i]
            rows[acc] = dict(
                ticker=symbol,
                cik=int(cik),
                accession=acc,
                filed=filed,
                period=block["reportDate"][i],
                url=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}",
            )
    return sorted(rows.values(), key=lambda x: x["filed"])


def get_prices(symbol, start, end, root, agent):
    def stamp(day):
        return int(datetime.combine(day, datetime.min.time(), timezone.utc).timestamp())

    a = stamp(date.fromisoformat(start) - timedelta(days=115))
    b = stamp(date.fromisoformat(end) + timedelta(days=1))
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={a}&period2={b}&interval=1d&events=history"

    def download():
        result = json.loads(fetch(url, agent))["chart"]["result"][0]
        prices = result["indicators"]["adjclose"][0]["adjclose"]
        values = ["date,adj_close"]
        for ts, price in zip(result["timestamp"], prices, strict=True):
            if price and price > 0:
                day = datetime.fromtimestamp(ts, timezone.utc).date()
                values.append(f"{day},{price:.8f}")
        if len(values) < 2:
            raise ValueError("Empty price series")
        return ("\n".join(values) + "\n").encode()

    return cache_file(root / "prices" / f"{symbol}_{start}_{end}.csv", download)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2026-12-10")
    p.add_argument("--agent", default=os.getenv("SEC_USER_AGENT"))
    p.add_argument("--tickers", nargs="+")
    args = p.parse_args()
    if not args.agent or "@" not in args.agent:
        p.error("Set SEC_USER_AGENT to your name and contact email.")
    universe = list(csv.DictReader(Path("data/universe.csv").open()))
    if args.tickers:
        universe = [r for r in universe if r["ticker"] in args.tickers]
    root = args.cache
    root.mkdir(parents=True, exist_ok=True)
    failures, filings = [], []

    def collect_company(row):
        symbol = row["ticker"]
        try:
            rows = manifest(symbol, row["cik"], args.start, args.end, root, args.agent)
        except Exception as exc:
            failures.append([symbol, "metadata", str(exc)])
            return
        for item in rows:
            try:
                path = root / "html" / (item["accession"] + ".html.gz")
                cache_file(
                    path, lambda: gzip.compress(fetch(item["url"], args.agent), mtime=0)
                )
                item["downloaded"] = True
            except Exception as exc:
                item["downloaded"] = False
                failures.append([symbol, item["accession"], str(exc)])
            filings.append(item)
        print(symbol, len(rows), flush=True)

    def prices(symbol):
        try:
            get_prices(symbol, args.start, args.end, root, args.agent)
        except Exception as exc:
            failures.append([symbol, "prices", str(exc)])

    with ThreadPoolExecutor(max_workers=5) as workers:
        list(workers.map(prices, ["SPY"] + [r["ticker"] for r in universe]))
        list(workers.map(collect_company, universe))
    (root / "manifest.json").write_text(
        json.dumps(sorted(filings, key=lambda v: (v["ticker"], v["filed"])), indent=1)
    )
    (root / "download_errors.json").write_text(json.dumps(failures, indent=1))
    print(f"{len(filings)} filings listed, {len(failures)} download errors.")


if __name__ == "__main__":
    main()
