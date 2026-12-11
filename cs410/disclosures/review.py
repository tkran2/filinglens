"""Create a seeded 100-query review sheet and score independently supplied IDs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .study import unpack


def sample(data, seed=410):
    rng = np.random.default_rng(seed)
    rows = []
    for path in sorted(data.glob("*-2024.json.gz")):
        pair = unpack(path)
        for i in sorted(
            rng.choice(len(pair["new"]), min(20, len(pair["new"])), replace=False)
        ):
            rows.append(
                dict(
                    pair=pair["pair"],
                    new_id=f"N{i + 1:03}",
                    query=pair["new"][i],
                    gold_old_id="",
                    note="",
                )
            )
    return pd.DataFrame(rows)


def evaluate(labels, data):
    required = {"pair", "new_id", "gold_old_id"}
    if not required <= set(labels.columns):
        raise ValueError("CSV needs pair, new_id and gold_old_id.")
    labels = labels.fillna("").copy()
    if labels.duplicated(["pair", "new_id"]).any():
        raise ValueError("Duplicate current paragraph in labels.")
    counts, novelty = [], []
    reviewed = labels[labels.gold_old_id.astype(str).str.strip().ne("")]
    if reviewed.empty:
        raise ValueError("No completed labels. Enter a P-number, NONE, or SKIP.")
    for pair, group in reviewed.groupby("pair"):
        allowed = {p.name[:-8] for p in data.glob("*-2024.json.gz")}
        if pair not in allowed:
            raise ValueError(f"Unknown pair {pair}")
        with np.load(data / (pair + ".npz")) as matrices:
            from .matching import alignment

            doc = unpack(data / (pair + ".json.gz"))
            align = {
                r["new"]: r["old"]
                for r in alignment(doc["old"], doc["new"], matrices["Hybrid"])
                if r["new"] is not None
            }
            for r in group.itertuples():
                ni = str(r.new_id).strip().upper()
                if (
                    not ni.startswith("N")
                    or not ni[1:].isdigit()
                    or not 1 <= int(ni[1:]) <= len(doc["new"])
                ):
                    raise ValueError(f"Invalid current ID {ni} in {pair}")
                i = int(ni[1:]) - 1
                gold = str(r.gold_old_id).upper().strip()
                if gold == "SKIP":
                    continue
                if gold == "NONE":
                    novelty.append(dict(pair=pair, new_id=ni, correct=align[i] is None))
                    continue
                if (
                    not gold.startswith("P")
                    or not gold[1:].isdigit()
                    or not 1 <= int(gold[1:]) <= len(doc["old"])
                ):
                    raise ValueError(f"Invalid prior ID {gold} in {pair}")
                j = int(gold[1:]) - 1
                for method in matrices.files:
                    rank = 1 + int(
                        np.flatnonzero(
                            np.argsort(-matrices[method][i], kind="stable") == j
                        )[0]
                    )
                    counts.append(
                        dict(
                            method=method,
                            rank=rank,
                            top1=rank == 1,
                            top3=rank <= 3,
                            rr=1 / rank,
                        )
                    )
    detail = pd.DataFrame(counts, columns=["method", "rank", "top1", "top3", "rr"])
    metrics = detail.groupby("method", as_index=False).agg(
        queries=("rank", "size"),
        hit_at_1=("top1", "mean"),
        hit_at_3=("top3", "mean"),
        mrr=("rr", "mean"),
    )
    return metrics, pd.DataFrame(novelty, columns=["pair", "new_id", "correct"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--labels", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/review_sheet.csv"))
    a = p.parse_args()
    if a.labels:
        metrics, novelty = evaluate(pd.read_csv(a.labels), a.data)
        print(metrics.to_string(index=False))
        print(
            f"Correct unmatched decisions: {int(novelty.correct.sum())}/{len(novelty)}"
        )
    else:
        sample(a.data).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
