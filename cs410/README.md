# Quantitative Analysis of SEC Filing Changes

**Thomas Krane · CS 410 · Fall 2026**

How much of a company's annual risk disclosure changed, and did those changes help forecast its next month of returns or volatility? This project aligns consecutive Form 10-K filings, shows exactly which words changed, and tests whether four disclosure features improve a market-only forecast.

[Watch or download the narrated tutorial](tutorial/filing-changes.mp4) · [Read the tutorial transcript](tutorial/transcript.md) · [Results and implementation](METHODS.md)

## Run the demo

Use Python 3.12. The commands below start from a new checkout on macOS or Linux. On Windows, use `.venv\Scripts\activate` for the activation step.

```bash
git clone https://github.com/tkran2/filinglens.git
cd filinglens/cs410
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501. The five filing pairs, scores from all four retrieval methods and market results are bundled. Once the dependencies are installed, the demo and tests work offline. No API key is required. Run all commands below from the `cs410` directory.

## Try a filing comparison

1. In **Passage explorer**, choose **AAPL-2024**, **Item 1A · Risk Factors**, and leave the threshold at **0.52**. The counts are **4 added, 30 modified, 1 removed and 70 unchanged**.
2. Open the first modified passage. Apple expanded a reference to war to include geopolitical tensions and conflict. Open **Read source passages** to see both versions. Each filing date links to the original EDGAR document.
3. Select **Added**, then choose **N081**. Apple describes changes to its App Store and other products under the EU Digital Markets Act. **Compare retrieval methods** shows that the hybrid ranks prior passage **P078** first. That earlier passage also discusses the act. A passage can rank first for a query and still be unassigned by the one-to-one alignment.
4. Switch to **Market study**. Change the first test date and match threshold to compare held-out errors. The event-panel download contains the input features and outcomes.
5. In **Review passages**, find an earlier disclosure, assign a prior paragraph ID and export the CSV. The review view hides algorithm rankings. **NONE** records a new disclosure and **SKIP** marks an ambiguous case. Download the sheet before closing the session.

## Test from the command line

```bash
python -m disclosures examples
python -m disclosures compare --pair AAPL-2024 --new-id N081
python -m disclosures results
python -m unittest discover -s tests -v
python -m disclosures.review --labels results/reference_labels.csv
```

The five examples cover Apple, Costco, Coca-Cola, Microsoft and NVIDIA. The tests exercise parsing, assignment, word-level highlighting, missing prices, date boundaries, the purged train/test split and the packaged evaluation files.

## Results

The rebuild retrieved **330 filings from 30 companies** filed between 2016 and 2026. It recovered usable Item 1A text in **329** filings, producing **299 consecutive comparisons**. **296** comparisons had a complete 30-session market window. A 2016 Johnson & Johnson filing refers readers to Exhibit 99. Three November 2026 events lacked enough subsequent trading sessions by December 10.

On the January 2023 split, **178** earlier events trained each model and **117** later events tested it. Adding disclosure features increased excess-return MAE from **0.06221 to 0.06244** and annualized-volatility MAE from **0.09242 to 0.09368**. The share of changed passages had a Spearman correlation of **−0.059** with the magnitude of the three-session market-adjusted return. This run found little evidence that more extensive edits predicted larger moves.

## Rebuild from primary documents

Install the extra dependencies for local MiniLM inference. The initial rebuild downloads EDGAR filings, adjusted closing prices and model weights. It uses local disk caches and can take substantially longer than starting the bundled demo.

```bash
python -m pip install -r requirements-rebuild.txt
export SEC_USER_AGENT='Your Name your-contact@example.com'
python -m disclosures.collect --cache cache
python -m disclosures.prepare --cache cache --semantic
python -m disclosures.study --cache cache
python -m disclosures.benchmark --cache cache
```

Set the user agent to a real contact for your requests. The default collection interval is January 1, 2016 through December 10, 2026. Historical price revisions or EDGAR updates may change a fresh download. Retain the cache for exact local reruns. The raw documents are identified by accession number and direct URL in [the filing inventory](results/filings.csv).

To collect a smaller sample, add `--tickers AAPL MSFT` to the collection command and use a separate cache directory. Pass that cache to the preparation and study commands. For experiments, use `--out scratch-results --data scratch-examples` with the study command to preserve the bundled snapshot. Forecast evaluation requires observations on both sides of the calendar splits.

## Repository guide

| Location | Contents |
|---|---|
| `app.py`, `disclosures/__main__.py` | Browser and terminal interfaces |
| `disclosures/collect.py`, `parse.py`, `prepare.py` | Acquisition, extraction and local caches |
| `disclosures/matching.py`, `semantic.py` | Retrieval, alignment, tone features and highlighted edits |
| `disclosures/market.py`, `study.py` | Event construction, forecasting and sensitivity analysis |
| `disclosures/review.py`, `benchmark.py` | Real-paragraph review and synthetic stress test |
| `data/` | Universe, five source-linked comparisons, full score matrices for each |
| `results/` | Filing inventory, event panel, exclusions, predictions, associations and evaluation sheets |
| `tutorial/` | Narrated demonstration and accessible text transcript |
