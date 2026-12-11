# Methods and measured results

## Corpus and unit of analysis

The universe is a fixed convenience sample of 30 large US-listed companies. The collector follows CIKs in `data/universe.csv`, reads the SEC submissions API and its historical pages, and selects original 10-K filings by filing date. Amendments are excluded. Consecutive observations must belong to the same issuer, have usable risk text, and have fiscal period ends 300–430 days apart. An unavailable filing breaks the chain. This selection favors surviving companies and should not be generalized to all public firms.

The 330 primary HTML documents contain 29,438 extracted risk passages across 329 filings and 21,199 business passages across 314. The market study uses Item 1A. The interface also compares available Item 1 business passages with lexical retrieval. A passage is an HTML text block of at least 16 words and 85 characters with a minimum alphabetic share. Long headings and page fragments can qualify. Short disclosures and disclosures incorporated by reference can be missed.

The parser removes scripts, style elements and hidden inline-XBRL metadata, resolves split item headings, and selects the longest bounded candidate containing substantive paragraphs. A secondary rule handles reports with stand-alone Risk Factors headings and a formal item cross-reference at the back. Johnson & Johnson's February 2016 primary document points to an exhibit and is excluded from the risk panel. Presence of a section establishes coverage only. It does not establish paragraph-boundary precision.

[SEC submissions API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [EDGAR access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) · [Filing-level sources and counts](results/filings.csv)

## Retrieval and edit detection

For each current risk paragraph, the candidates are all prior risk paragraphs from the preceding eligible filing. Four scorers produce complete query-by-candidate matrices.

| Method | Implementation |
|---|---|
| TF-IDF | Lowercased unigram counts, log term frequency, smoothed IDF fit on prior paragraphs, L2 normalization and cosine similarity |
| BM25 | Prior filing as the document collection, unique query terms, positive Robertson IDF, k1 = 1.2, b = 0.75 |
| MiniLM | Pinned all-MiniLM-L6-v2 quantized ONNX encoder, 128-token maximum, masked mean pooling and L2 normalization. Negative cosines are clipped to zero |
| Hybrid | 0.45 × TF-IDF + 0.20 × row-max-normalized BM25 × square root of TF-IDF + 0.35 × MiniLM |

The length cap reduces CPU time and can hide changes at the end of a long passage. Hybrid weights stay fixed across dates. Retrieval ranks each current paragraph separately. For the final alignment, a maximum-weight bipartite assignment uses hybrid similarity minus the cutoff, with zero-value dummy matches. This prevents reusing one old paragraph for two new ones. Unassigned new and old paragraphs are added and removed. Paired passages with the same lowercased word sequence are unchanged. Other pairs are modified. Differences in punctuation alone may disappear under the token-based classification. Word-level highlighting uses the original strings.

[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Pinned model files](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

## Matching evaluation

The sample contains 100 risk paragraphs, drawn without replacement from five companies’ 2024 filings (20 per company, seed 410). An assistant reviewed the labels using a separate search for shared three-word sequences to find likely matches. Of the 100 paragraphs, 96 had a prior-year match, one introduced a new disclosure, and three were ambiguous. Among the 96 matches, 46 repeated the same wording after normalization and 50 contained edits. The table reports results on those 50 separately. The labels have not had an independent human review, so inter-rater agreement is unknown. The [blank review sheet](results/review_sheet.csv) contains the same 100 queries.

| Retrieval method | Real Hit@1 | Real Hit@3 | Real MRR | Hit@1 on 50 edited pairs | Synthetic Hit@1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 95/96 | 96/96 | 0.995 | 49/50 | 99/100 |
| BM25 | 96/96 | 96/96 | 1.000 | 50/50 | 99/100 |
| MiniLM | 95/96 | 96/96 | 0.995 | 49/50 | 97/100 |
| Hybrid | 96/96 | 96/96 | 1.000 | 50/50 | 100/100 |

Hit@k counts gold candidates ranked in the first k. MRR averages the reciprocal of the gold rank. A separate novelty check correctly left the single NONE example unmatched. One example cannot establish novelty accuracy. Retrieval success is also distinct from assignment correctness. Apple's 2024 paragraph N081 is labeled Added by the assignment even though the scored reference P078 discusses the earlier DMA requirements. This illustrates how paragraph splits and revisions can inflate addition counts.

The synthetic experiment deterministically samples 100 prior passages, drops words independently with probability 0.35, rotates the remaining text at its midpoint, and adds a shared boilerplate sentence. The original passage ID is known by construction. This tests corruption tolerance. It is easier than identifying genuinely new disclosures. The earlier progress report's synthetic percentage used a different or unavailable benchmark. Only recomputed measurements appear here.

[Review labels and selected adjudication notes](results/reference_labels.csv) · [Real matching metrics](results/reference_metrics.csv) · [Synthetic query-level ranks](results/synthetic_ranks.csv)

## Text features and market outcomes

Change share divides added, removed and modified units by all alignment units. Added share divides new unmatched passages by current passages. Negative and uncertainty deltas subtract prior from current rates per 1,000 tokens using the small explicit word lists in `matching.py`. They are transparent proxies. They do not model negation, context or materiality.

The price source is the Yahoo Finance daily chart endpoint. The collector reads adjusted closes for each ticker and SPY. An event's pre-filing predictors are 30-session stock-minus-SPY buy-and-hold return and annualized stock log-return volatility, ending strictly before the filing date. The future window starts at the close of the first SPY session strictly after the filing date. This conservative start avoids relying on the time of publication and misses the initial market reaction. The outcome uses the following 30 close-to-close returns. The short-window outcome is the absolute difference between stock and SPY three-session buy-and-hold returns. Realized volatility is the sample standard deviation of daily stock log returns times the square root of 252. All required benchmark and stock closes must exist. All reported correlations use the same complete-window panel.

The primary split trains only on events whose full outcome ends before January 1, 2023 and tests on filings on or after that date. One event overlaps the split and is purged. The market-only ridge model uses two past-market features. The expanded ridge model adds four text features. Both use training-only standardization and the same fixed penalty of 10.

| 30-session outcome | Model | Test MAE | Test RMSE |
|---|---|---:|---:|
| Excess return | Market only | 0.06221 | 0.08274 |
| Excess return | Market + text | 0.06244 | 0.08323 |
| Annualized volatility | Market only | 0.09242 | 0.11495 |
| Annualized volatility | Market + text | 0.09368 | 0.11720 |

Both models use 178 training events and the same 117 test events. Excess-return MAE is about 6.2 percentage points. Across thresholds 0.45, 0.52 and 0.60 and test starts in 2022, 2023 and 2024, including text did not reduce MAE for either outcome in any of the nine configurations. The primary Spearman correlations between change share and excess return, realized volatility and absolute three-session excess return are 0.008, −0.015 and −0.059 respectively. These are descriptive associations. Shared market dates, repeated observations per firm, earnings announcements and a limited convenience sample constrain interpretation.

[Event panel](results/events.csv.gz) · [Predictions](results/predictions.csv) · [All split and threshold metrics](results/forecast_metrics.csv) · [Rank correlations](results/correlations.csv) · [Exclusions](results/exclusions.csv)
