"""A seeded positive-pair stress test with known passage identities."""

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from .matching import scores
from .semantic import Encoder
from .study import unpack


def benchmark(cache, data, seed=410):
    enc = Encoder(cache)
    rng = np.random.default_rng(seed)
    rows = []
    for path in sorted(data.glob("*-2024.json.gz")):
        d = unpack(path)
        old = d["old"]
        # Avoid counting duplicate text as two distinct gold identities.
        seen = set()
        unique = []
        for j, t in enumerate(old):
            key = " ".join(re.findall(r"\w+", t.lower()))
            if key not in seen:
                unique.append(j)
            seen.add(key)
        chosen = rng.choice(unique, 20, replace=False)
        new = []
        for j in chosen:
            words = old[j].split()
            keep = [w for w in words if rng.random() > 0.35]
            pivot = len(keep) // 2
            new.append(
                " ".join(keep[pivot:] + keep[:pivot])
                + " Conditions may change in future periods."
            )
        matrix = scores(old, new, enc(old), enc(new))
        for name, arr in matrix.items():
            for j, row in zip(chosen, arr):
                rank = int(np.flatnonzero(np.argsort(-row, kind="stable") == j)[0]) + 1
                rows.append(
                    dict(
                        pair=d["pair"], prior_id=f"P{j + 1:03}", method=name, rank=rank
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/synthetic_ranks.csv"))
    a = p.parse_args()
    df = benchmark(a.cache, a.data)
    df.to_csv(a.out, index=False)
    print(df.assign(hit=df["rank"] == 1).groupby("method").hit.mean())
