"""Event windows, rank associations and a purged chronological forecast test."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TEXT = ["change_share", "added_share", "negative_delta", "uncertain_delta"]
BASE = ["past_excess", "past_vol"]
TARGETS = ["excess_30", "vol_30"]


def event(stock, spy, date):
    # Require the stock to have a close on every benchmark session in both windows.
    close = pd.concat(
        [spy.rename("spy"), stock.reindex(spy.index).rename("stock")], axis=1
    ).sort_index()
    i = close.index.searchsorted(pd.Timestamp(date), side="right")
    past_end = close.index.searchsorted(pd.Timestamp(date), side="left") - 1
    if past_end < 30 or i + 30 >= len(close):
        return None
    past = close.iloc[past_end - 30 : past_end + 1]
    future = close.iloc[i : i + 31]
    if past.isna().any().any() or future.isna().any().any():
        return None

    def excess(window):
        r = window.iloc[-1] / window.iloc[0] - 1
        return float(r.stock - r.spy)

    def vol(window):
        return float(np.log(window.stock).diff().dropna().std(ddof=1) * np.sqrt(252))

    return dict(
        past_excess=excess(past),
        past_vol=vol(past),
        excess_30=excess(future),
        vol_30=vol(future),
        abs_excess_3=abs(excess(future.iloc[:4])),
        entry_date=future.index[0].date().isoformat(),
        exit_date=future.index[-1].date().isoformat(),
    )


def associations(events):
    rows = []
    for target in TARGETS + ["abs_excess_3"]:
        for col in TEXT:
            table = events[[target, col]].dropna()
            rho = (
                spearmanr(table[col], table[target]).statistic
                if len(table) > 2 and table.nunique().min() > 1
                else np.nan
            )
            rows.append(
                dict(target=target, feature=col, pairs=len(table), spearman_rho=rho)
            )
    return pd.DataFrame(rows)


def forecasts(events, split="2023-01-01"):
    e = events.dropna(subset=BASE + TEXT + TARGETS)
    train = e[e.exit_date < split]
    test = e[e.filed >= split]
    if len(train) < 5 or len(test) < 2:
        raise ValueError(f"Insufficient completed events for split {split}")
    rows = []
    for target in TARGETS:
        for name, cols in [("Market only", BASE), ("Market + text", BASE + TEXT)]:
            fit = make_pipeline(StandardScaler(), Ridge(alpha=10))
            fit.fit(train[cols], train[target])
            pred = fit.predict(test[cols])
            for (_, row), yhat in zip(test.iterrows(), pred):
                rows.append(
                    dict(
                        ticker=row.ticker,
                        filed=row.filed,
                        target=target,
                        model=name,
                        actual=row[target],
                        predicted=yhat,
                        n_train=len(train),
                        split=split,
                    )
                )
    predictions = pd.DataFrame(rows)
    errors = predictions.assign(
        ae=lambda x: abs(x.actual - x.predicted),
        se=lambda x: (x.actual - x.predicted) ** 2,
    )
    summary = errors.groupby(["split", "target", "model"], as_index=False).agg(
        n_train=("n_train", "first"),
        n_test=("ae", "size"),
        mae=("ae", "mean"),
        mse=("se", "mean"),
    )
    return predictions, summary.assign(rmse=np.sqrt(summary.pop("mse")))
