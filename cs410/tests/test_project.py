import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from disclosures.matching import alignment, features, scores, word_diff
from disclosures.market import event, forecasts
from disclosures.parse import section, blocks
from disclosures.study import unpack
from disclosures.review import evaluate, sample

DATA = Path(__file__).resolve().parents[1] / "data"
BODY = "Unanticipated changes in local regulations could harm our ability to deliver goods and services to customers around the world."


class ProjectTests(unittest.TestCase):
    def test_extractor_skips_toc(self):
        raw = (
            "<p>Item 1A. Risk Factors</p><p>12</p><p>Item 1B. Unresolved Staff Comments</p><div>Item 1A.</div><div>Risk Factors</div>"
            + f"<p>{BODY}</p>" * 3
            + "<p>Item 1B. Unresolved Staff Comments</p>"
        )
        self.assertEqual(section(blocks(raw.encode())), [BODY] * 3)

    def test_standalone_heading(self):
        self.assertEqual(
            section(
                ["Risk Factors", "32", "Risk Factors", BODY, BODY, BODY, "Properties"]
            ),
            [BODY] * 3,
        )

    def test_global_assignment_can_decline(self):
        matrix = np.array([[0.90, 0.72], [0.89, 0.10], [0.1, 0.01]])
        out = alignment(["word a", "word b"], ["first", "second", "third"], matrix)
        self.assertEqual([r["old"] for r in out], [1, 0, None])

    def test_change_types(self):
        old = ["supplier contracts", "inventory decline", "one obsolete item"]
        new = ["SUPPLIER contracts", "inventory losses", "cash reserves"]
        out = alignment(old, new, np.diag([1, 0.8, 0.2]))
        self.assertEqual(
            [r["kind"] for r in out], ["Unchanged", "Modified", "Added", "Removed"]
        )
        self.assertAlmostEqual(features(old, new, out)["added_share"], 1 / 3)

    def test_diff_escapes_source_html(self):
        diff = word_diff("old amount", "new <script>")
        self.assertIn("&lt;script&gt;", diff)
        self.assertIn("<del>", diff)

    def test_bm25_and_cosine_find_match(self):
        matrices = scores(
            ["tax regulation", "shipping capacity"], ["shipping capacity"]
        )
        self.assertTrue(all(m.argmax() == 1 for m in matrices.values()))

    def test_event_timing_and_missing_session(self):
        dates = pd.bdate_range("2022-01-03", periods=100)
        spy = pd.Series(100.0, index=dates)
        stock = pd.Series(100 * 1.01 ** np.arange(100), index=dates)
        day = dates[40]
        r = event(stock, spy, day)
        self.assertEqual(r["entry_date"], dates[41].date().isoformat())
        self.assertEqual(r["exit_date"], dates[71].date().isoformat())
        self.assertAlmostEqual(r["excess_30"], 1.01**30 - 1)
        self.assertAlmostEqual(r["vol_30"], 0)
        self.assertIsNone(event(stock.drop(dates[48]), spy, day))
        self.assertIsNone(event(stock, spy, dates[-2]))

    def test_purged_split(self):
        df = pd.read_csv(DATA.parent / "results/events.csv.gz")
        df = df[df.threshold == 0.52]
        pred, metric = forecasts(df)
        usable = df.dropna(subset=["exit_date", "excess_30"])
        self.assertEqual(
            metric.n_train.iloc[0], (usable.exit_date < "2023-01-01").sum()
        )
        self.assertTrue(pred.filed.ge("2023-01-01").all())
        self.assertTrue(np.isfinite(metric.rmse).all())

    def test_packaged_pair_and_review(self):
        doc = unpack(DATA / "AAPL-2024.json.gz")
        with np.load(DATA / "AAPL-2024.npz") as m:
            self.assertEqual(m["Hybrid"].shape, (len(doc["new"]), len(doc["old"])))
        self.assertEqual(len(sample(DATA)), 100)
        labels = pd.read_csv(DATA.parent / "results/reference_labels.csv")
        result, novel = evaluate(labels, DATA)
        self.assertEqual(len(result), 4)
        self.assertEqual(
            result.queries.iloc[0] + len(novel) + (labels.gold_old_id == "SKIP").sum(),
            len(labels),
        )


if __name__ == "__main__":
    unittest.main()
