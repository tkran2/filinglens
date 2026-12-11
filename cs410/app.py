from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from disclosures.matching import alignment, word_diff, scores
from disclosures.review import evaluate, sample
from disclosures.study import unpack

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
st.set_page_config(page_title="Filing changes · FilingLens", layout="wide")
st.markdown(
    """<style>
[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:2rem}
del{color:#852e27;background:#fbe7e4;text-decoration-color:#b54337}
ins{color:#075c41;background:#daf2e5;text-decoration:none;border-bottom:1px solid #338263}
.passage{line-height:1.7;font-size:1.04rem}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_pair(pair):
    bundle = unpack(DATA / (pair + ".json.gz"))
    with np.load(DATA / (pair + ".npz")) as arrays:
        return bundle, dict(arrays)


@st.cache_data
def table(name):
    return pd.read_csv(RESULTS / name)


def evidence(pairs):
    left, middle, right = st.columns([1.1, 1.25, 1.2])
    pair = left.selectbox("Filing pair", pairs)
    section = middle.selectbox(
        "Section", ["Item 1A · Risk Factors", "Item 1 · Business"]
    )
    doc, matrices = load_pair(pair)
    is_risk = section.startswith("Item 1A")
    old, new = (
        (doc["old"], doc["new"])
        if is_risk
        else (doc["old_business"], doc["new_business"])
    )
    if not old or not new:
        st.info("Comparable Business sections were unavailable for this pair.")
        return
    if not is_risk:
        matrices = scores(old, new)
    method = "Hybrid" if is_risk else "TF-IDF"
    level = right.slider(f"{method} match threshold", 0.30, 0.80, 0.52, 0.01)
    matches = alignment(old, new, matrices[method], level)
    a, b = st.columns(2)
    for col, key in ((a, "prior"), (b, "current")):
        col.markdown(
            f"[{'Prior' if key == 'prior' else 'Current'} 10-K · filed {doc[key]['filed']}]({doc[key]['url']})"
        )
    counts = pd.Series([r["kind"] for r in matches]).value_counts()
    for col, k in zip(st.columns(4), ["Added", "Modified", "Removed", "Unchanged"]):
        col.metric(k, int(counts.get(k, 0)))
    kind = st.radio(
        "Change type", ["Modified", "Added", "Removed", "Unchanged"], horizontal=True
    )
    subset = [m for m in matches if m["kind"] == kind]
    if not subset:
        st.info("No passages with this classification at the selected threshold.")
        return

    def label(i):
        r = subset[i]
        if r["new"] is None:
            return f"P{r['old'] + 1:03} · {old[r['old']][:90]}"
        return f"N{r['new'] + 1:03} · {new[r['new']][:90]}"

    selected = st.selectbox("Passage", range(len(subset)), format_func=label)
    record = subset[selected]
    i, j = record["new"], record["old"]
    st.subheader("Word-level changes")
    st.caption(
        "Struck-through words appeared in the prior filing. Underlined words appear in the current filing."
    )
    st.markdown(
        '<div class="passage">'
        + word_diff(old[j] if j is not None else "", new[i] if i is not None else "")
        + "</div>",
        unsafe_allow_html=True,
    )
    if i is not None:
        with st.expander("Compare retrieval methods"):
            rows = []
            for name, matrix in matrices.items():
                ranks = np.argsort(-matrix[i], kind="stable")[:3]
                rows.append(
                    {
                        "Method": name,
                        **{f"Rank {k}": f"P{v + 1:03}" for k, v in enumerate(ranks, 1)},
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(
                "Ranks score each query independently. The displayed alignment reserves each prior passage for at most one match."
            )
    with st.expander("Read source passages"):
        if j is not None:
            st.write(f"**Prior · P{j + 1:03}**", old[j])
        if i is not None:
            st.write(f"**Current · N{i + 1:03}**", new[i])


def market():
    metrics = table("forecast_metrics.csv")
    events = table("events.csv.gz")
    inventory = table("filings.csv")
    a, b, c = st.columns(3)
    a.metric("Filings", len(inventory))
    b.metric("Companies", inventory.ticker.nunique())
    c.metric(
        "Complete market windows",
        int(events[events.threshold == 0.52].excess_30.notna().sum()),
    )
    left, right = st.columns(2)
    split = left.selectbox(
        "First test-period date", sorted(metrics.split.unique()), index=1
    )
    level = right.selectbox(
        "Risk matching threshold", sorted(metrics.threshold.unique()), index=1
    )
    df = metrics[(metrics.split == split) & (metrics.threshold == level)]
    st.subheader("Held-out forecasts")
    st.caption(
        "Lower MAE and RMSE are better. Returns are decimals, and volatility is annualized. Training labels must mature before the split."
    )
    st.dataframe(
        df[["target", "model", "n_train", "n_test", "mae", "rmse"]].round(4),
        hide_index=True,
    )
    st.subheader("Disclosure changes and market outcomes")
    target = st.selectbox(
        "Outcome",
        ["abs_excess_3", "excess_30", "vol_30"],
        format_func={
            "abs_excess_3": "Absolute 3-session excess return",
            "excess_30": "30-session excess return",
            "vol_30": "30-session realized volatility",
        }.get,
    )
    assoc = table("correlations.csv")
    st.dataframe(
        assoc[(assoc.threshold == level) & (assoc.target == target)][
            ["feature", "pairs", "spearman_rho"]
        ].round(3),
        hide_index=True,
    )
    plot = events[events.threshold == level][
        ["change_share", target, "ticker", "filed"]
    ].dropna()
    st.scatter_chart(plot, x="change_share", y=target, color="ticker")
    st.caption(
        "One point per filing pair. Repeated companies and shared market dates limit causal interpretation."
    )
    st.download_button(
        "Download event panel",
        events.to_csv(index=False),
        "filing_events.csv",
        "text/csv",
    )


def audit():
    st.write(
        "Assign the best prior passage that makes the same substantive disclosure. Use NONE for a new disclosure and SKIP for an ambiguous split or merge."
    )
    sheet = sample(DATA)
    if "labels" not in st.session_state:
        st.session_state["labels"] = {}
    pair = st.selectbox("Review pair", sheet.pair.unique())
    doc, _ = load_pair(pair)
    rows = sheet[sheet.pair == pair]
    ni = st.selectbox("Current paragraph", rows.new_id)
    st.write(rows.loc[rows.new_id == ni, "query"].iloc[0])
    search = st.text_input("Find words in the prior filing")
    candidates = [
        (f"P{i + 1:03}", text)
        for i, text in enumerate(doc["old"])
        if search.casefold() in text.casefold()
    ]
    with st.expander(f"Read prior passages ({len(candidates)})", expanded=bool(search)):
        for ident, t in candidates:
            st.markdown(f"**{ident}**")
            st.write(t)
    key = (pair, ni)
    options = ["", "NONE", "SKIP"] + [f"P{i + 1:03}" for i in range(len(doc["old"]))]
    value = st.selectbox(
        "Your label",
        options,
        index=options.index(st.session_state.labels.get(key, "")),
        key=f"gold-{pair}-{ni}",
    )
    st.session_state.labels[key] = value
    sheet["gold_old_id"] = [
        st.session_state.labels.get((r.pair, r.new_id), "") for r in sheet.itertuples()
    ]
    st.caption(
        f"{sheet.gold_old_id.ne('').sum()} of {len(sheet)} labeled in this session. Download before closing."
    )
    st.download_button(
        "Download review CSV", sheet.to_csv(index=False), "review.csv", "text/csv"
    )
    upload = st.file_uploader("Score a completed review CSV", type="csv")
    if upload:
        try:
            metrics, novel = evaluate(pd.read_csv(upload), DATA)
            st.dataframe(metrics, hide_index=True)
            st.write(
                f"Correct unmatched decisions: {int(novel.correct.sum())}/{len(novel)}"
            )
        except (ValueError, KeyError) as exc:
            st.error(str(exc))


st.title("Quantitative Analysis of SEC Filing Changes")
page = st.radio(
    "Workspace",
    ["Passage explorer", "Market study", "Review passages"],
    horizontal=True,
    label_visibility="collapsed",
)
if page == "Passage explorer":
    evidence(json.loads((DATA / "examples.json").read_text()))
elif page == "Market study":
    market()
else:
    audit()
