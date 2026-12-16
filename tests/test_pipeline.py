"""Проверки правил выдачи и границ временного среза на маленьких данных."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import polars as pl

from src.data import DAY, HOUR, snapshot
from src.models import CatBoostRanker, TopPersonal


class PipelineTest(unittest.TestCase):
    def test_time_split_and_retrieval(self):
        cutoff = -DAY
        # Один запрос, старый контакт в другом регионе и новое сообщение ровно на границе.
        history = pl.DataFrame(
            {
                "user_id": [7, 7, 7, 7, 8, 7, 7],
                "item_id": [2, 2, 3, 1, 4, 2, 5],
                "event_type": [
                    "view",
                    "favorite",
                    "first_text_message",
                    "view",
                    "view",
                    "first_text_message",
                    "view",
                ],
                "event_time_offset_us": [
                    cutoff + hours * HOUR for hours in [-4, -3, -2, -1, -1, 0, 1]
                ],
                "microcat_id": [10] * 7,
                "region_id": [20, 20, 21, 20, 20, 20, 20],
            }
        )
        catalog = pl.DataFrame(
            {
                "item_id": [1, 2, 3, 4, 5],
                "microcat_id": [10] * 5,
                "region_id": [20] * 5,
                "location_id": [1, 1, 1, 2, 2],
            }
        )
        with patch("src.data.pl.scan_parquet", side_effect=[history.lazy(), catalog.lazy()]):
            queries, personal, items, truth = snapshot(cutoff)
        self.assertEqual(queries["anchor"].to_list(), [1])
        self.assertEqual(truth["item_id"].to_list(), [2])
        generator = TopPersonal().fit(personal, items)
        rows = generator.predict(queries)
        self.assertEqual(generator.predict(queries, add_popular=False)["item_id"].tolist(), [2])
        self.assertEqual(
            TopPersonal(k=1).fit(personal, items).predict(queries)["item_id"].tolist(), [2]
        )
        self.assertEqual(rows["item_id"].tolist(), [2, 4])
        self.assertEqual(rows["local_match"].tolist(), [1, 0])
        self.assertEqual(rows["messages"].sum(), 0)
        self.assertEqual(rows["hours"].tolist(), [3.0, 1000.0])

        # Повторный запрос с другой опорой использует те же статистики.
        second = queries.with_columns(
            q=pl.lit(2, dtype=pl.UInt32), anchor=pl.lit(2, dtype=pl.Int64)
        )
        requests = pl.concat([queries, second])
        batches = pd.concat(generator.predict_batches(requests, batch_size=1), ignore_index=True)
        pd.testing.assert_frame_equal(generator.predict(requests), batches)
        self.assertNotIn(2, batches.loc[batches.q == 2, "item_id"].tolist())

    def test_ranker_round_trip(self):
        rows = pd.DataFrame(
            {
                "q": [1, 1, 2, 2],
                "item_id": [12, 21, 33, 40],
                "pos": [1, 2, 1, 2],
                "y": [1, 0, 0, 1],
                **{name: [1, 0, 0, 1] for name in CatBoostRanker.FEATURES},
            }
        )
        ranker = CatBoostRanker(iterations=3, depth=2).fit(rows)
        expected = ranker.predict(rows, k=1)
        self.assertEqual(len(expected), 2)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ranker.cbm"
            ranker.save(path)
            restored = CatBoostRanker.load(path)
            pd.testing.assert_frame_equal(expected, restored.predict(rows, k=1))

        tied = rows.assign(**{name: 0 for name in CatBoostRanker.FEATURES})
        self.assertEqual(ranker.predict(tied)["item_id"].tolist(), [12, 21, 33, 40])

    def test_unfitted_models(self):
        with self.assertRaises(RuntimeError):
            TopPersonal().predict(pl.DataFrame())
        with self.assertRaises(RuntimeError):
            CatBoostRanker().predict(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
