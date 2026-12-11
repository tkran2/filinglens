# Tutorial transcript

Quantitative Analysis of SEC Filing Changes · CS 410

## The research question

Can changes in a company’s annual risk disclosures tell us anything about its next month of stock performance? This project follows thirty companies across three hundred thirty annual filings. We will trace one change back to its source, compare retrieval methods, and inspect the market results.

## Launch the demo

Clone the FilingLens repository and open the c s four ten directory. With Python three point twelve, create a virtual environment, activate it, then install the requirements. Start Streamlit with the command shown here and open the local address it prints. The five examples and the market results are bundled, so the demo needs no API key.

## Compare the filings

Start with Apple and keep the hybrid threshold at point five two. The earlier filing is from November twenty twenty-three, and the current filing is from November twenty twenty-four. The alignment finds thirty modified passages, four added, one removed, and seventy unchanged. In this revision, Apple expands a reference to war to include geopolitical tensions and conflict. Click either filing date to inspect the original document.

## Check the match

Choose Added and select paragraph N eighty-one. Apple describes specific changes to its App Store under the European Union’s Digital Markets Act. Open Compare retrieval methods. The hybrid ranks P seventy-eight first. That paragraph discusses earlier requirements, yet N eighty-one was classified as added. Independent rankings and a one-to-one assignment answer different questions. Read the surrounding text before treating an addition as a new risk.

## Read the forecasts

Open Market study. The January twenty twenty-three split trains only on events whose thirty-session outcomes were already known. On one hundred seventeen later events, adding text raises average absolute return error from about six point two two to six point two four percentage points. Volatility error also rises. Change the date or the matching threshold to inspect the robustness checks.

## Label real passages

Open Review passages to score a sample independently. Read the current paragraph, search the prior filing, and choose its best corresponding passage. Use none for a new disclosure, or skip if a split or merge makes the match ambiguous. Download your labels before closing the session. The supplied reference labels were assistant-reviewed. You can upload your own sheet to calculate retrieval accuracy.

## Reproduce the checks

For a quick command-line check, run the examples command, inspect Apple paragraph N eighty-one, and run the automated test suite. The results command prints held-out errors. The methods document explains the inputs, formulas, date boundaries, exclusions, and the limitations of using repeated disclosures to forecast prices.
