"""Build the panel, offline examples and chronological evaluation from the cache."""

import argparse
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .market import event, associations, forecasts
from .matching import scores, alignment, features
from .prepare import prepare_one
from .semantic import Encoder

DEMOS = {"AAPL", "MSFT", "NVDA", "COST", "KO"}
LEVELS = (0.45, 0.52, 0.60)


def pack(path, obj):
    path.write_bytes(
        gzip.compress(
            json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode(), mtime=0
        )
    )


def unpack(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def read_prices(root, symbol, start, end):
    path = root / "prices" / f"{symbol}_{start}_{end}.csv"
    if not path.exists():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return (
        pd.read_csv(path, parse_dates=["date"]).set_index("date").adj_close.sort_index()
    )


def build(root, dest, data, start, end):
    dest.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    filings = pd.DataFrame(json.loads((root / "manifest.json").read_text()))
    if filings.empty:
        raise ValueError("No filing metadata. Run disclosures.collect first.")
    filings = (
        filings[filings.filed.between(start, end)]
        .sort_values(["ticker", "filed"])
        .copy()
    )
    spy = read_prices(root, "SPY", start, end)
    panel, inventory, examples, missing = [], [], [], []
    encoder = None
    for symbol, group in filings.groupby("ticker", sort=True):
        last = None
        stock = read_prices(root, symbol, start, end)
        for cur in group.to_dict("records"):
            path = root / "html" / (cur["accession"] + ".html.gz")
            if path.exists():
                doc, vec_path = prepare_one(path, root)
                if doc["risk"] and not vec_path.exists():
                    if encoder is None:
                        encoder = Encoder(root)
                    prepare_one(path, root, encoder)
            else:
                doc = {"risk": [], "business": []}
            inventory.append(
                dict(
                    **cur,
                    risk_paragraphs=len(doc["risk"]),
                    business_paragraphs=len(doc["business"]),
                )
            )
            if not doc["risk"]:
                missing.append(
                    dict(
                        ticker=symbol,
                        filed=cur["filed"],
                        reason="risk section unavailable",
                    )
                )
                last = None
                continue
            vec = np.load(vec_path)
            if last:
                prev, old_doc, old_vec = last
                gap = (
                    date.fromisoformat(cur["period"])
                    - date.fromisoformat(prev["period"])
                ).days
                if 300 <= gap <= 430:
                    old, new = old_doc["risk"], doc["risk"]
                    sc = scores(old, new, old_vec, vec)
                    market = event(stock, spy, cur["filed"])
                    if market is None:
                        missing.append(
                            dict(
                                ticker=symbol,
                                filed=cur["filed"],
                                reason="incomplete price window",
                            )
                        )
                    for level in LEVELS:
                        matched = alignment(old, new, sc["Hybrid"], level)
                        panel.append(
                            dict(
                                ticker=symbol,
                                filed=cur["filed"],
                                prior_filed=prev["filed"],
                                accession=cur["accession"],
                                threshold=level,
                                **features(old, new, matched),
                                **(market or {}),
                            )
                        )
                    if symbol in DEMOS and cur["filed"][:4] == "2024":
                        pair = f"{symbol}-2024"
                        examples.append(pair)
                        bundle = dict(
                            pair=pair,
                            prior=prev,
                            current=cur,
                            old=old,
                            new=new,
                            old_business=old_doc["business"],
                            new_business=doc["business"],
                        )
                        pack(data / (pair + ".json.gz"), bundle)
                        # Keep the full score matrices, so offline users can change the cutoff.
                        np.savez_compressed(
                            data / (pair + ".npz"),
                            **{k: v.astype("float32") for k, v in sc.items()},
                        )
                else:
                    missing.append(
                        dict(
                            ticker=symbol,
                            filed=cur["filed"],
                            reason="nonannual reporting-period gap",
                        )
                    )
            last = (cur, doc, vec)
    pd.DataFrame(inventory).to_csv(dest / "filings.csv", index=False)
    pd.DataFrame(missing, columns=["ticker", "filed", "reason"]).to_csv(
        dest / "exclusions.csv", index=False
    )
    events = pd.DataFrame(panel)
    events.to_csv(
        dest / "events.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    summary, assocs = [], []
    for level, subset in events.groupby("threshold"):
        assocs.append(associations(subset).assign(threshold=level))
        for split in ("2022-01-01", "2023-01-01", "2024-01-01"):
            pred, metrics = forecasts(subset, split)
            summary.append(metrics.assign(threshold=level))
            if level == 0.52 and split == "2023-01-01":
                pred.to_csv(dest / "predictions.csv", index=False, float_format="%.9g")
    pd.concat(summary).to_csv(
        dest / "forecast_metrics.csv", index=False, float_format="%.9g"
    )
    pd.concat(assocs).to_csv(
        dest / "correlations.csv", index=False, float_format="%.9g"
    )
    (data / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    failures = json.loads((root / "download_errors.json").read_text())
    pd.DataFrame(failures, columns=["ticker", "resource", "error"]).to_csv(
        dest / "download_errors.csv", index=False
    )
    print(
        f"{len(filings)} filings; {sum(i['risk_paragraphs'] > 0 for i in inventory)} risk sections; "
        f"{len(events[events.threshold == 0.52])} pairs; {len(examples)} offline examples."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2026-12-10")
    a = p.parse_args()
    build(a.cache, a.out, a.data, a.start, a.end)


if __name__ == "__main__":
    main()
