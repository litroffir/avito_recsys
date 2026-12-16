import math
import unittest
from unittest.mock import patch

import pandas as pd
import polars as pl
from rectools.metrics import AvgRecPopularity, MeanInvUserFreq

from src import metrics


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.truth = metrics.interactions(
            pl.DataFrame({"q": [1, 1, 2, 3], "item_id": [4, 5, 6, 8]})
        )
        self.rows = pd.DataFrame({"q": [1, 1, 2], "item_id": [3, 4, 7], "pos": [1, 2, 1]})
        self.reco = metrics.recommendations(self.rows)

    def test_missed_targets_and_empty_query(self):
        self.assertAlmostEqual(metrics.recall100(self.reco, self.truth), 1 / 6)
        self.assertAlmostEqual(metrics.ndcg10(self.reco, self.truth), (1 / (1 + math.log2(3))) / 3)

    def test_report_uses_only_past_events(self):
        history = pl.DataFrame(
            {
                "user_id": [20, 20, 30, 30],
                "item_id": [3, 4, 7, 4],
                "event_time_offset_us": [-4, -3, -2, -1],
            }
        )
        ranked = metrics.recommendations(self.rows.assign(pos=[2, 1, 1]))
        with patch("src.metrics.pl.scan_parquet", return_value=history.lazy()):
            table = metrics.report(
                self.reco, ranked, self.truth, pd.Series([3, 4, 5, 7]).to_numpy(), cutoff=-1
            )
        self.assertAlmostEqual(table.loc["TopPersonal@100", "Recall"], 1 / 6)
        self.assertAlmostEqual(table.loc["CatBoost@10", "NDCG"], metrics.ndcg10(ranked, self.truth))
        self.assertAlmostEqual(table.loc["CatBoost@10", "HitRate"], 1 / 3)
        self.assertAlmostEqual(table.loc["CatBoost@10", "CatalogCoverageNorm"], 3 / 4)
        self.assertAlmostEqual(table.loc["CatBoost@10", "AvgRecPopularityNorm"], 1 / 3)

    def test_history_optimization_matches_full_history(self):
        history = pl.DataFrame(
            {"user_id": [42, 42, 42, 99, 88, 88], "item_id": [3, 4, 4, 4, 21, 22]}
        )
        prev = pd.DataFrame(history.to_dict(as_series=False))
        lists = {"first": self.reco, "second": self.reco.iloc[[1, 2]]}
        result = metrics._history_metrics(lists, history)
        for stage, reco in lists.items():
            for name, metric in [
                ("MeanInvUserFreq", MeanInvUserFreq(k=10)),
                ("AvgRecPopularity", AvgRecPopularity(k=10)),
                ("AvgRecPopularityNorm", AvgRecPopularity(k=10, normalize=True)),
            ]:
                self.assertAlmostEqual(result.loc[stage, name], metric.calc(reco, prev))


if __name__ == "__main__":
    unittest.main()
