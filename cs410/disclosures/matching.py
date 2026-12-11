"""Passage retrieval, global matching and text-change features."""

import difflib
import re
from collections import Counter
from html import escape

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

TOKEN = r"(?u)\b\w+\b"
NEG = set(
    "adverse adversely breach breaches decline declines loss losses litigation penalty penalties impairment disruption disruptions".split()
)
UNCERTAIN = set(
    "may might could uncertain uncertainty uncertainties possible possibly unpredictable depending".split()
)


def terms(text):
    return re.findall(TOKEN, text.casefold())


def scores(old, new, old_vec=None, new_vec=None):
    """Rows are current paragraphs, columns are prior-year candidates."""
    cv = CountVectorizer(token_pattern=TOKEN)
    counts = cv.fit_transform(old + new)
    n = len(old)
    tf = TfidfTransformer(sublinear_tf=True).fit(counts[:n]).transform(counts)
    cosine = (tf[n:] @ tf[:n].T).toarray()
    docs = counts[:n].astype(float).tocoo()
    df = np.asarray((counts[:n] > 0).sum(axis=0)).ravel()
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    lengths = np.asarray(counts[:n].sum(axis=1)).ravel()
    k1, b = 1.2, 0.75
    docs.data *= (k1 + 1) / (
        docs.data + k1 * (1 - b + b * lengths[docs.row] / lengths.mean())
    )
    bm25 = (
        counts[n:].astype(bool).astype(float).multiply(idf) @ docs.tocsr().T
    ).toarray()
    out = {"TF-IDF": cosine, "BM25": bm25}
    if old_vec is not None and new_vec is not None:
        sem = np.clip(new_vec @ old_vec.T, 0, 1)
        out["MiniLM"] = sem
        relative = bm25 / np.maximum(bm25.max(axis=1, keepdims=True), 1e-9)
        out["Hybrid"] = 0.45 * cosine + 0.20 * relative * np.sqrt(cosine) + 0.35 * sem
    return out


def alignment(old, new, matrix, threshold=0.52):
    """Dummy columns allow the assignment to leave a new paragraph unmatched."""
    if not old or not new:
        return [
            {"new": i, "old": None, "kind": "Added", "score": None}
            for i in range(len(new))
        ] + [
            {"new": None, "old": i, "kind": "Removed", "score": None}
            for i in range(len(old))
        ]
    utility = np.column_stack([matrix - threshold, np.zeros((len(new), len(new)))])
    rows, cols = linear_sum_assignment(utility, maximize=True)
    matches = {
        int(i): int(j)
        for i, j in zip(rows, cols)
        if j < len(old) and matrix[i, j] >= threshold
    }
    used = set(matches.values())
    result = []
    for i, text in enumerate(new):
        j = matches.get(i)
        kind = (
            "Added"
            if j is None
            else ("Unchanged" if terms(text) == terms(old[j]) else "Modified")
        )
        result.append(
            dict(
                new=i,
                old=j,
                kind=kind,
                score=None if j is None else round(float(matrix[i, j]), 5),
            )
        )
    result += [
        dict(new=None, old=j, kind="Removed", score=None)
        for j in range(len(old))
        if j not in used
    ]
    return result


def features(old, new, matches):
    count = Counter(r["kind"] for r in matches)
    denom = max(1, len(matches))

    def rate(paragraphs, lexicon):
        words = Counter(terms(" ".join(paragraphs)))
        return 1000 * sum(words[k] for k in lexicon) / max(1, sum(words.values()))

    return {
        "old_n": len(old),
        "new_n": len(new),
        **{
            kind.lower(): count[kind]
            for kind in ("Added", "Removed", "Modified", "Unchanged")
        },
        "change_share": 1 - count["Unchanged"] / denom,
        "added_share": count["Added"] / max(1, len(new)),
        "negative_delta": rate(new, NEG) - rate(old, NEG),
        "uncertain_delta": rate(new, UNCERTAIN) - rate(old, UNCERTAIN),
    }


def word_diff(old, new):
    a, b = old.split(), new.split()
    output = []
    for tag, i, j, k, l in difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            output.append(escape(" ".join(a[i:j])))
        if tag in {"delete", "replace"}:
            output.append("<del>" + escape(" ".join(a[i:j])) + "</del>")
        if tag in {"insert", "replace"}:
            output.append("<ins>" + escape(" ".join(b[k:l])) + "</ins>")
    return " ".join(output)
