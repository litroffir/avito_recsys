"""Проверки ранней остановки без чтения реальной истории."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import polars as pl
import torch
from sqlalchemy.exc import ArgumentError

from src import metrics
from src.models import DCNV2, SASRec
from src.training.hypertuning import tune_dcn_v2
from src.training.tuning import study_storage


class EarlyStoppingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = pd.DataFrame(
            {
                "q": [1, 1, 2, 2],
                "item_id": [1, 2, 3, 4],
                "pos": [1, 2, 1, 2],
                "y": [1, 0, 0, 1],
                **{name: [1, 0, 0, 1] for name in DCNV2.FEATURES},
            }
        )
        self.truth = pd.DataFrame({"user_id": [1, 1, 2, 3], "item_id": [1, 99, 4, 9]})

    def test_recall_cutoff_and_misses(self):
        reco = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [3, 1, 4], "rank": [1, 200, 201]})
        self.assertAlmostEqual(metrics.recall200(reco, self.truth), 1 / 6)

    def test_journal_resume_after_sqlalchemy_mapping_error(self):
        error = ArgumentError('Could not resolve all types within mapped annotation: "Mapped[TrialValueType]"')

        def run(trials):
            return tune_dcn_v2(self.rows, self.rows, self.truth, out=self.out, trials=trials, epochs=1)

        with patch("optuna.storages.RDBStorage.__init__", side_effect=error):
            first = run(1)
        self.assertTrue((first.parent / "optuna.journal").is_file())
        self.assertFalse((first.parent / "optuna.db").exists())
        with patch("optuna.storages.RDBStorage.__init__", side_effect=AssertionError):
            final = run(2)
        self.assertEqual(final, first)
        trials = pd.read_csv(final.parent / "trials.csv")
        self.assertEqual(trials.trial.tolist(), [0, 1])
        self.assertEqual(trials.state.tolist(), ["COMPLETE", "COMPLETE"])

    def test_storage_preserves_database_and_propagates_unrelated_errors(self):
        with patch("optuna.storages.RDBStorage.__init__", side_effect=ArgumentError("other")):
            with self.assertRaisesRegex(ArgumentError, "other"), study_storage(self.out):
                self.fail("Unexpected fallback")
        database = self.out / "optuna.db"
        database.write_bytes(b"existing history")
        error = ArgumentError("Mapped[TrialValueType]")
        with patch("optuna.storages.RDBStorage.__init__", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "SQLAlchemy"), study_storage(self.out):
                self.fail("Unexpected fallback")
        self.assertEqual(database.read_bytes(), b"existing history")
        self.assertFalse((self.out / "optuna.journal").exists())

    def test_tuning_resume_retention_and_refit(self):
        def run(trials):
            return tune_dcn_v2(
                self.rows, self.rows, self.truth, out=self.out, trials=trials, epochs=2
            )

        with patch("src.metrics.ndcg10", side_effect=[0.1, 0.2, 0.3, 0.2, 0.3, 0.1]):
            first = run(1)
            self.assertEqual(len(list(first.parent.glob("best_trial_0/*.ckpt"))), 2)
            final = run(3)
        folder = final.parent
        self.assertEqual(
            set(folder.rglob("*.ckpt")),
            {
                final,
                folder / "best_trial_1/epoch=0-NDCG@10=0.30.ckpt",
                folder / "best_trial_1/epoch=1-last_epoch.ckpt",
            },
        )
        self.assertTrue((folder / "optuna.db").exists())
        self.assertTrue((folder / "best_params.yaml").exists())
        log = pd.read_csv(folder / "metrics.csv")
        self.assertEqual(log.columns.tolist(), ["trial", "epoch", "NDCG@10"])
        self.assertEqual(log["epoch"].tolist(), [0, 1] * 3)
        self.assertEqual(pd.read_csv(folder / "trials.csv").best_epoch.tolist(), [1, 0, 0])
        restored = DCNV2.load_from_checkpoint(final, map_location="cpu", weights_only=True)
        self.assertEqual(len(restored.predict(self.rows)), 4)
        self.assertEqual(torch.load(final, map_location="cpu", weights_only=True)["global_step"], 1)

    def test_dcn_restores_best_epoch_and_resets_patience(self):
        model = DCNV2(hidden_dims=(4,), cross_layers=1)
        states = []

        def score(reco, truth):
            self.assertAlmostEqual(metrics.recall100(reco, truth), 0.5)
            states.append(model.head.weight.detach().clone())
            return [0.1, 0.1, 0.2, 0.15, 0.20001, 0.18][len(states) - 1]

        output = StringIO()
        with patch("src.metrics.ndcg10", side_effect=score), redirect_stderr(output):
            model.fit(
                self.rows,
                validation=self.rows,
                truth=self.truth,
                epochs=8,
                batch_size=1,
                checkpoint_dir=self.out,
            )
        self.assertIn("DCN-V2 | эпоха 6/8", output.getvalue())
        self.assertIn("NDCG@10 = 0.18000", output.getvalue())
        self.assertEqual(len(states), 6)
        torch.testing.assert_close(model.head.weight, states[4])
        self.assertEqual(len(model.predict(self.rows)), 4)
        self.assertEqual(len(list(self.out.glob("*.ckpt"))), 2)
        for filename, epoch in [("epoch=4-NDCG@10=0.20.ckpt", 4), ("epoch=5-last_epoch.ckpt", 5)]:
            path = self.out / filename
            restored = DCNV2.load_from_checkpoint(path, map_location="cpu", weights_only=True)
            torch.testing.assert_close(restored.head.weight, states[epoch])
            self.assertEqual(len(restored.predict(self.rows)), 4)
            state = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(state["epoch"], epoch)
            self.assertTrue(state["optimizer_states"])
            self.assertEqual(list(state["validation_metrics"]), ["NDCG@10"])

    def test_sasrec_uses_full_top_even_for_short_output(self):
        history = pl.DataFrame(
            {
                "user_id": [7, 7, 7, 8, 8, 8],
                "item_id": [1, 2, 3, 2, 3, 1],
                "event_time_offset_us": [-3, -2, -1, -3, -2, -1],
            }
        )
        personal = pl.DataFrame(
            {
                "user_id": [7],
                "item_id": [3],
                "views": [1],
                "fav": [0],
                "hours": [1.0],
                "contacted": [False],
            }
        )
        items = pl.DataFrame(
            {
                "item_id": [1, 2, 3],
                "microcat_id": [1] * 3,
                "region_id": [2] * 3,
                "location_id": [1] * 3,
                "pop": [1] * 3,
                "messages": [0] * 3,
            }
        )
        queries = pl.DataFrame(
            {
                "q": [1],
                "user_id": [7],
                "microcat_id": [1],
                "region_id": [2],
                "anchor": [3],
                "loc": [1],
            }
        )
        truth = pd.DataFrame({"user_id": [1, 1], "item_id": [1, 2]})
        model = SASRec(k=1, session_max_len=3, n_factors=4, n_blocks=1, epochs=6, sample_users=1)
        # Запрос принадлежит покупателю, которого нет в обучающей выборке.
        sampled = model._training_log(history.lazy().rename({"event_time_offset_us": "ts"}))
        other = 15 - sampled["user_id"][0]
        queries = queries.with_columns(user_id=pl.lit(other, dtype=pl.Int64))
        personal = personal.with_columns(user_id=pl.lit(other, dtype=pl.Int64))
        output = StringIO()
        with redirect_stderr(output):
            model.fit(
                personal,
                items,
                cutoff=0,
                history=history,
                validation=queries,
                truth=truth,
                checkpoint_dir=self.out,
            )
        self.assertIn("SASRec | эпоха 3/6", output.getvalue())
        self.assertIn("SASRec | валидация | эпоха 3", output.getvalue())
        self.assertIn("1/1", output.getvalue())
        self.assertIn(other, model._sessions)
        missing = queries.with_columns(q=pl.lit(2, dtype=pl.Int64), region_id=pl.lit(99, dtype=pl.Int64))
        updates = []
        model.predict(pl.concat([queries, missing]), progress=updates.append)
        self.assertEqual(updates, [1, 1])
        self.assertIn("loss=", output.getvalue())
        self.assertIn("Recall@200 = 1.00000", output.getvalue())
        trainer = model.model.fit_trainer
        self.assertEqual(trainer.current_epoch, 3)
        self.assertEqual(trainer.callback_metrics["val_recall@200"].item(), 1)
        self.assertEqual(len(model.predict(queries)), 1)
        self.assertEqual(
            {p.name for p in self.out.iterdir()},
            {"epoch=0-Recall@200=1.00.ckpt", "epoch=2-last_epoch.ckpt"},
        )
        best = SASRec.load(
            self.out / "epoch=0-Recall@200=1.00.ckpt",
            personal,
            items,
            cutoff=0,
            history=history,
            k=1,
        )
        pd.testing.assert_frame_equal(best.predict(queries), model.predict(queries))
