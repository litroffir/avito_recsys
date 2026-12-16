"""Проверки подбора и сохранения эксперимента на двух небольших запросах."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src import metrics
from src.main import load_ranker
from src.models import CatBoostRanker
from src.training.artifacts import save_catboost
from src.training.hypertuning import tune_catboost


class ExperimentTest(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        rows = pd.DataFrame(
            {
                "q": [1, 1, 2, 2],
                "item_id": [12, 21, 33, 40],
                "pos": [1, 2, 1, 2],
                "y": [1, 0, 0, 1],
                **{name: [1, 0, 0, 1] for name in CatBoostRanker.FEATURES},
            }
        )
        truth = pd.DataFrame({"user_id": [1, 2], "item_id": [12, 40]})
        study, best = tune_catboost(rows, rows.drop(columns="y"), truth, trials=1)
        ranked = metrics.recommendations(best.predict(rows))
        self.assertAlmostEqual(study.best_value, metrics.ndcg10(ranked, truth))

        self.assertEqual(best.model.tree_count_, study.best_params["iterations"])
        final = CatBoostRanker(**study.best_params).refit(rows, rows)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            checkpoint = save_catboost(final, study, out)
            self.assertTrue((checkpoint.parent / "hparams.yaml").is_file())
            logged = pd.read_csv(checkpoint.parent / "metrics.csv")
            self.assertAlmostEqual(logged.loc[0, "CatBoost@10/NDCG"], study.best_value)
            self.assertTrue((out / "ranker.cbm").is_file())
            self.assertTrue((out / "trials.csv").is_file())
            self.assertTrue((out / "metrics.csv").is_file())
            restored = load_ranker(checkpoint)
            self.assertEqual(restored.model.tree_count_, best.model.tree_count_)
            pd.testing.assert_frame_equal(final.predict(rows), restored.predict(rows))
            second = save_catboost(final, study, out)
            self.assertNotEqual(second, checkpoint)
            self.assertTrue(checkpoint.is_file())


if __name__ == "__main__":
    unittest.main()
