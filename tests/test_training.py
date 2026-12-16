"""Проверки обучения и прогноза на маленьких временных срезах."""

import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import polars as pl
import torch

from src.candidates import FEATURES, SOURCES, build_fold, merge_candidates
from src.data import DAY, HOUR, historical_queries, snapshot
from src.main import main, parse_args
from src.models import SASRec, CatBoostRanker
from src.models.rankers import top_k
from src.training.hypertuning import DEFAULT_TRIALS, tune_dcn_v2, tune_sasrec


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        folder = Path("data")
        folder.mkdir()
        events = []
        for cutoff in (-2 * DAY, -DAY):
            for user in [11, 12]:
                for item in range(1, 15):
                    events.append((user, item, "view", cutoff - (16 - item) * HOUR))
                events.append((user, user - 10, "first_text_message", cutoff + HOUR))
        # У второго среза свои цели. Объявление 99 впервые встречается после границы.
        events[-1] = (12, 3, "first_text_message", -DAY)
        events.append((11, 99, "view", -1))
        pl.DataFrame(
            events,
            schema=["user_id", "item_id", "event_type", "event_time_offset_us"],
            orient="row",
        ).with_columns(microcat_id=pl.lit(1), region_id=pl.lit(2)).write_parquet(
            folder / "history.parquet"
        )
        pl.DataFrame({"item_id": [*range(1, 15), 99]}).with_columns(
            microcat_id=pl.lit(1), region_id=pl.lit(2), location_id=pl.lit(3)
        ).write_parquet(folder / "catalog.parquet")
        for suffix in ("", "_extra"):
            pl.DataFrame(
                {"request_id": [5], "user_id": [12], "anchor_item_id": [14]}
            ).write_parquet(folder / f"requests{suffix}.parquet")

    def test_sasrec_sample_keeps_whole_histories(self):
        events = pl.DataFrame({
            "user_id": [1, 2, 3, 4, 1, 2, 3],
            "item_id": [10, 20, 30, 40, 11, 21, 31],
            "ts": [-1, -1, -1, -1, -2, -2, -2],
        })
        model = SASRec(sample_users=2)
        sample = model._training_log(events.lazy())
        self.assertTrue(sample.equals(model._training_log(events.reverse().lazy())))
        self.assertEqual(sample["user_id"].n_unique(), 2)
        self.assertEqual(sample["ts"].to_list(), [-2, -1, -2, -1])
        self.assertNotIn(4, sample["user_id"])
        self.assertEqual(SASRec(sample_users=0)._training_log(events.lazy()).height, 7)
        self.assertEqual(parse_args([]).sasrec_sample_users, 50_000)
        with self.assertRaises(ValueError):
            main(sasrec_sample_users=-1)

    def test_sasrec_sample_cache_and_study_isolation(self):
        options = dict(trials=2, epochs=1, refit_final=False)
        original = SASRec._training_log
        with patch.object(SASRec, "_training_log", autospec=True, side_effect=original) as prepare:
            params, first = tune_sasrec(sample_users=1, **options)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(params["sample_users"], 1)
            _, second = tune_sasrec(sample_users=0, **options)
            self.assertNotEqual(first.parent.parent, second.parent.parent)

    def test_merge_and_empty_sources(self):
        primary = pd.DataFrame({
            "q": [2, 1, 1], "item_id": [12, 12, 13], "pos": [1, 1, 2],
            **{name: [1, 2, 3] for name in CatBoostRanker.FEATURES},
        })
        frames = {name: pd.DataFrame() for name in SOURCES}
        self.assertTrue(merge_candidates(frames).empty)
        frames["top_personal"] = primary
        frames["sasrec"] = primary.iloc[1:].assign(item_id=[12, 14], score=[0.6, -2.0])
        rows = merge_candidates(frames)
        self.assertEqual(rows["item_id"].tolist(), [12, 13, 14, 12])
        self.assertEqual(rows["sasrec_score"].tolist(), [0.6, 0, -2.0, 0])
        self.assertEqual(rows["top_personal_rank"].tolist(), [1, 2, 0, 1])
        self.assertFalse(rows[FEATURES].isna().any().any())

    def test_top_k_preserves_ties_per_query(self):
        rows = pd.DataFrame({"q": [1, 2, 1, 1, 2], "item_id": [12, 31, 11, 13, 30]})
        ranked = top_k(rows, [1, 1, 1, 2, 1], 2)
        self.assertEqual(ranked.columns.tolist(), ["q", "item_id", "pos"])
        self.assertEqual(ranked[ranked.q == 1].values.tolist(), [[1, 13, 1], [1, 12, 2]])
        self.assertEqual(ranked[ranked.q == 2].values.tolist(), [[2, 31, 1], [2, 30, 2]])

    def test_device_selection(self):
        self.assertEqual(parse_args([]).device, "cpu")
        self.assertEqual(parse_args(["--device", "cuda"]).device, "cuda")
        self.assertEqual(parse_args(["-device", "cpu"]).device, "cpu")
        cpu = CatBoostRanker().model.get_params()
        gpu = CatBoostRanker(device="cuda").model.get_params()
        self.assertEqual(cpu["task_type"], "CPU")
        self.assertIn("mode=NDCG", cpu["loss_function"])
        self.assertEqual(gpu["task_type"], "GPU")
        self.assertNotIn("mode=NDCG", gpu["loss_function"])
        params = SASRec(device="cuda").params
        self.assertEqual(params["get_trainer_func_kwargs"]["accelerator"], "cuda")
        self.assertEqual(params["recommend_torch_device"], "cuda")

    def test_missing_gpu_fails_before_training(self):
        with patch("torch.cuda.is_available", return_value=False), patch("src.main.train_ensemble") as train:
            with self.assertRaisesRegex(RuntimeError, "PyTorch"):
                main(device="cuda", ranker="dcn")
            train.assert_not_called()
        with patch("src.main.get_gpu_device_count", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "CatBoost"):
                main(device="cuda", run_baseline=True)

    def test_baseline_flag(self):
        with patch("src.main.train_ensemble", side_effect=AssertionError):
            main(**vars(parse_args(["-run_baseline", "--trials", "1"])))
        self.assertTrue(Path("results/answer.csv").is_file())
        self.assertTrue(Path("results/answer_extra.csv").is_file())
        self.assertFalse(Path("results/ensemble").exists())
        with self.assertRaises(ValueError):
            main(run_baseline=True, ranker="dcn")

    def test_full_pipeline_and_replay(self):
        for ranker in ("catboost", "dcn"):
            with self.subTest(ranker=ranker):
                args = ["--trials", "2", "--epochs", "1", "--sasrec-sample-users", "1"]
                if ranker == "dcn":
                    args.extend(["--ranker", "dcn"])
                main(**vars(parse_args(args)))
                manifest = Path("results/ensemble/pipeline.json")
                config = json.loads(manifest.read_text())
                self.assertEqual(config["ranker"], ranker)
                self.assertEqual(config["generators"]["sasrec"]["sample_users"], 1)
                self.assertEqual(set(config["generators"]), set(SOURCES))
                for source in SOURCES:
                    trials = pd.read_csv(manifest.parent / source / "trials.csv")
                    self.assertEqual(len(trials), 2)
                    self.assertEqual(trials.state.tolist(), ["COMPLETE", "COMPLETE"])
                self.assertEqual(set(config["generators"]), {"top_personal", "item_knn", "sasrec"})
                self.assertEqual(len(FEATURES), 12)
                with patch("src.main.train_ensemble", side_effect=AssertionError):
                    main(checkpoint=manifest, out="replay")
                for file in ("answer.csv", "answer_extra.csv"):
                    answer = Path("results", file)
                    self.assertEqual(answer.read_bytes(), Path("replay", file).read_bytes())
                    ids = pd.read_csv(answer)["item_ids"].iloc[0].split()
                    self.assertEqual(len(ids), 10)
                    self.assertEqual(len(set(ids)), 10)
                    self.assertFalse({"2", "3", "14"}.intersection(ids))

    def test_classical_ensemble_and_replay_without_sasrec(self):
        args = parse_args(["--no-sasrec", "--ranker", "catboost", "--device", "cpu", "--trials", "1"])
        with (
            patch.object(SASRec, "fit", side_effect=AssertionError("SASRec.fit")),
            patch.object(SASRec, "load", side_effect=AssertionError("SASRec.load")),
        ):
            main(**vars(args))
            folder = Path("results/ensemble")
            manifest = folder / "pipeline.json"
            config = json.loads(manifest.read_text())
            self.assertEqual(set(config["generators"]), {"top_personal", "item_knn"})
            self.assertFalse(config["sasrec_tuning"])
            self.assertFalse((folder / "sasrec").exists())
            ranker = CatBoostRanker.load(folder / "ranker.cbm")
            self.assertEqual(ranker.FEATURES, [
                *CatBoostRanker.FEATURES, "top_personal_rank", "item_knn_rank",
                "item_knn_score", "common_users",
            ])
            main(checkpoint=manifest, out="replay")
            for name in ("answer.csv", "answer_extra.csv"):
                self.assertEqual(Path("results", name).read_bytes(), Path("replay", name).read_bytes())

    def test_ensemble_reuses_validation_snapshot_without_tuning(self):
        with patch("src.data.historical_queries", wraps=historical_queries) as prepare:
            main(trials=1, epochs=1, no_sasrec_tuning=True)
        self.assertCountEqual([c.args[2] for c in prepare.call_args_list], [-DAY, -2 * DAY])
        folder = Path("results/ensemble")
        self.assertTrue((folder / "sasrec/validation.ckpt").is_file())
        self.assertFalse(json.loads((folder / "pipeline.json").read_text())["sasrec_tuning"])
        main(checkpoint=folder / "pipeline.json", out="replay")
        self.assertEqual(Path("results/answer.csv").read_bytes(), Path("replay/answer.csv").read_bytes())

    def test_sasrec_default_does_not_replace_optuna_checkpoint(self):
        tuned = tune_sasrec(trials=1, epochs=1)
        original = tuned.read_bytes()
        default = tune_sasrec(epochs=1, tune=False)
        self.assertTrue(default.is_file())
        self.assertNotEqual(tuned, default)
        with patch.object(SASRec, "fit", side_effect=AssertionError("Повторное обучение")):
            resumed = tune_sasrec(trials=1, epochs=1)
        self.assertEqual(resumed, tuned)
        self.assertEqual(resumed.read_bytes(), original)

    def test_incompatible_generator_set(self):
        manifest = Path("pipeline.json")
        manifest.write_text(json.dumps({"generators": dict.fromkeys([*SOURCES, "unknown"])}))
        with self.assertRaisesRegex(ValueError, "Переобучите"):
            main(checkpoint=manifest)

    def test_sasrec_resume_without_path_is_junction(self):
        options = dict(trials=2, epochs=1, refit_final=False)
        with patch("src.metrics.recall200", side_effect=[0.6, 0.4]):
            params, best = tune_sasrec(**options)
        # Имитация остановки после записи результатов Optuna до очистки папки.
        stale = best.parent.parent / "tmp_trial_1"
        stale.mkdir()
        (stale / "epoch=0-last_epoch.ckpt").touch()
        (stale / "epoch=0-Recall@200=0.40.ckpt").touch()
        with (
            patch.object(Path, "is_junction", new=None, create=True),
            patch.object(SASRec, "fit", side_effect=AssertionError("Повторное обучение")),
        ):
            self.assertEqual(tune_sasrec(**options), (params, best))
        self.assertTrue(best.is_file())
        self.assertFalse(stale.exists())

    def test_sasrec_cutoff_and_refit(self):
        queries, personal, items, truth = snapshot(-DAY)
        self.assertEqual(truth["item_id"].to_list(), [3])
        main(model="sasrec", trials=1, epochs=1)
        folder = Path("results/sasrec")
        trial = next(folder.glob("best_trial_*/epoch=0-Recall@200=*.ckpt"))
        evaluated = SASRec.load(trial, personal, items, cutoff=-DAY)
        self.assertNotIn(99, evaluated._known)
        self.assertTrue(len(evaluated.predict(queries)))
        final = SASRec.load(folder / "final.ckpt", personal, items, cutoff=0)
        self.assertIn(99, final._known)
        self.assertEqual(
            pd.read_csv(folder / "metrics.csv").columns.tolist(), ["trial", "epoch", "Recall@200"]
        )
        self.assertEqual(len(list(folder.rglob("*.ckpt"))), 3)
        self.assertTrue((folder / "answer_extra.csv").is_file())

    def test_ranker_pipelines(self):
        self.assertEqual(DEFAULT_TRIALS, {"catboost": 30, "dcn_v2": 30, "sasrec": 20})
        for model in ["dcn_v2", "catboost"]:
            main(model=model, trials=1, epochs=1)
            folder = Path("results/dcn_v2" if model == "dcn_v2" else "results")
            actual = pd.read_csv(folder / "metrics.csv", index_col=0)
            self.assertEqual(
                actual.columns.tolist(), ["NDCG"] if model == "catboost" else ["epoch", "NDCG@10"]
            )
            self.assertTrue((folder / "answer.csv").is_file())

    def test_median_pruning_and_cleanup(self):
        train = build_fold(-2 * DAY)[0]
        validation, truth = build_fold(-DAY)
        # Первые пять trial завершаются по patience, шестой прерывает MedianPruner.
        with patch("src.metrics.ndcg10", side_effect=[0.6] * 20 + [0.01, 0.02, 0.03, 0.04]):
            path = tune_dcn_v2(train, validation, truth, trials=6, epochs=6)
        trials = pd.read_csv(path.parent / "trials.csv")
        self.assertEqual(trials.state.tolist(), ["COMPLETE"] * 5 + ["PRUNED"])
        self.assertEqual(trials.epochs.tolist(), [4] * 6)
        self.assertFalse(list(path.parent.glob("tmp_trial_*")))
        self.assertEqual(len(list(path.parent.rglob("*.ckpt"))), 3)
        self.assertEqual(torch.load(path, weights_only=True, map_location="cpu")["global_step"], 1)

    def test_failed_trial_keeps_previous_winner(self):
        train = build_fold(-2 * DAY)[0]
        validation, truth = build_fold(-DAY)

        def run(trials):
            return tune_dcn_v2(train, validation, truth, trials=trials, epochs=2)

        path = run(1)
        with (
            patch("src.metrics.ndcg10", side_effect=[0.35, ValueError("bad score")]),
            self.assertRaisesRegex(ValueError, "bad score"),
        ):
            run(2)
        self.assertEqual(len(list(path.parent.glob("best_trial_0/*.ckpt"))), 2)
        self.assertFalse(list(path.parent.glob("tmp_trial_*")))
        trials = pd.read_csv(path.parent / "trials.csv")
        self.assertEqual(trials.state.tolist(), ["COMPLETE", "FAIL"])
        self.assertIn("bad score", trials.error.iloc[-1])
        with patch("src.models.DCNV2.fit", side_effect=AssertionError):
            self.assertEqual(run(1), path)
