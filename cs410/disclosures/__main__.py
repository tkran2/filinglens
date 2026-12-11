"""Offline command-line interface for the bundled filing pairs and results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .matching import alignment
from .study import unpack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("examples")
    compare = sub.add_parser("compare")
    compare.add_argument("--pair", default="AAPL-2024")
    compare.add_argument("--new-id", default=None, help="Current paragraph, e.g. N037")
    compare.add_argument("--threshold", type=float, default=0.52)
    sub.add_parser("results")
    args = p.parse_args()
    if args.command == "results":
        df = pd.read_csv("results/forecast_metrics.csv")
        print(
            df[(df.threshold == 0.52) & (df.split == "2023-01-01")].to_string(
                index=False
            )
        )
        return
    pairs = json.loads(Path("data/examples.json").read_text())
    if args.command == "examples":
        print("\n".join(pairs))
        return
    if args.pair not in pairs or not 0 <= args.threshold <= 1:
        p.error("Choose a listed pair and a threshold in [0, 1].")
    doc = unpack("data/" + args.pair + ".json.gz")
    with np.load("data/" + args.pair + ".npz") as matrices:
        matches = alignment(doc["old"], doc["new"], matrices["Hybrid"], args.threshold)
        print(f"{args.pair} | {doc['prior']['filed']} to {doc['current']['filed']}")
        print(pd.Series([r["kind"] for r in matches]).value_counts().to_string())
        if args.new_id:
            ident = args.new_id.upper()
            if (
                not ident.startswith("N")
                or not ident[1:].isdigit()
                or not 1 <= int(ident[1:]) <= len(doc["new"])
            ):
                p.error("Current paragraph ID is outside this filing.")
            i = int(ident[1:]) - 1
            row = next(r for r in matches if r["new"] == i)
        else:
            row = next((r for r in matches if r["kind"] == "Modified"), matches[0])
            i = row["new"]
        j = row["old"]
        print(f"\n{row['kind']} | N{i + 1:03}")
        if j is not None:
            print(f"Prior P{j + 1:03}: {doc['old'][j]}")
        print(f"Current: {doc['new'][i]}")
        for method in matrices.files:
            best = int(np.argmax(matrices[method][i]))
            print(f"{method:8} top prior passage: P{best + 1:03}")
        print(doc["prior"]["url"], doc["current"]["url"], sep="\n")


if __name__ == "__main__":
    main()
