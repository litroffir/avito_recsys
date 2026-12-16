"""Пространства поиска и обучение на временных срезах."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import optuna
import pandas as pd
from pytorch_lightning import seed_everything

from src import metrics
from src.data import DAY, snapshot
from src.models import DCNV2, CatBoostRanker, ItemKNN, SASRec, TopPersonal

from .artifacts import save_final
from .tuning import run_study

DEFAULT_TRIALS = {"catboost": 30, "sasrec": 20, "dcn_v2": 30}
LR = {"low": 1e-5, "high": 1e-2, "log": True}
SASREC_SPACE = {
    "session_max_len": [20, 50, 100, 200],
    "n_factors": [32, 64, 128, 256],
    "n_heads": [2, 4, 8],
    "n_blocks": [1, 2, 3, 4],
    "dropout_rate": {"low": 0.1, "high": 0.5},
    "lr": LR,
    "batch_size": [128, 256, 512],
    "n_negatives": [1, 3, 5, 10],
}
DCN_SPACE = {
    "hidden_dims": ["64,32", "128,64", "128,64,32", "256,128,64"],
    "cross_layers": [1, 2, 3, 4, 5],
    "dropout": {"low": 0.0, "high": 0.5},
    "lr": LR,
    "weight_decay": {"low": 1e-6, "high": 1e-2, "log": True},
    "batch_size": [512, 1024, 2048, 4096],
    "pos_weight": [1, 5, 10, 25, 50],
}
DEFAULT_BUDGET = {"top_personal": 20, "item_knn": 20, "sasrec": DEFAULT_TRIALS["sasrec"]}
INITIAL_PARAMS = {
    "top_personal": {"message_weight": 0.0},
    "item_knn": {"shrinkage": 0.0},
}


def tune_catboost(
    train, validation, truth, trials=DEFAULT_TRIALS["catboost"], *, features=None, device="cpu"
):
    """Вернуть исследование Optuna и лучшую модель, обученную только на первом срезе."""
    if trials < 1:
        raise ValueError("Нужно хотя бы одно испытание Optuna.")
    best_model = None
    best_score = -1

    def objective(trial):
        nonlocal best_model, best_score
        model = CatBoostRanker(
            features=features,
            device=device,
            depth=trial.suggest_int("depth", 4, 7),
            iterations=trial.suggest_int("iterations", 40, 1300),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10),
        ).fit(train)
        ranked = model.predict(validation)
        score = metrics.ndcg10(metrics.recommendations(ranked), truth)
        if score > best_score:
            best_model, best_score = model, score
        return score

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    return study, best_model


def _data_key(*frames):
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(str(frame.shape).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def tune_dcn_v2(
    train, validation, truth, *, out="results", trials=DEFAULT_TRIALS["dcn_v2"], epochs=30,
    features=None, device="cpu",
):
    def build(params):
        options = dict(params)
        dims = tuple(map(int, options.pop("hidden_dims").split(",")))
        model = DCNV2(dims, options.pop("cross_layers"), options.pop("dropout"), features=features)
        return model, options

    def fit_trial(params, folder, report):
        model, options = build(params)
        model.fit(
            train,
            device=device,
            validation=validation,
            truth=truth,
            epochs=epochs,
            checkpoint_dir=folder,
            report=report,
            **options,
        )

    def refit(params, count):
        model, options = build(params)
        # DCN обучается по отдельным парам, идентификатор запроса не является признаком.
        rows = pd.concat([train, validation], ignore_index=True)
        model.fit(rows, epochs=count, device=device, **options)
        return model.trainer

    return run_study(
        "dcn_v2",
        "NDCG@10",
        DCN_SPACE,
        fit_trial,
        refit,
        out=out,
        trials=trials,
        epochs=epochs,
        data_key=[device, features, _data_key(train, validation, truth.sort_values(["user_id", "item_id"]))],
    )


def tune_sasrec(
    *, out="results", trials=DEFAULT_TRIALS["sasrec"], epochs=30, refit_final=True, device="cpu",
    sample_users=SASRec.DEFAULT_SAMPLE_USERS, tune=True, validation_data=None,
):
    if validation_data is None:
        validation_data = snapshot(-DAY)
    queries, personal, items, targets = validation_data
    truth = metrics.interactions(targets).sort_values(["user_id", "item_id"])
    study_cache = {}

    def fit_trial(params, folder, report):
        SASRec(k=200, epochs=epochs, device=device, sample_users=sample_users, **params).fit(
            personal,
            items,
            cutoff=-DAY,
            validation=queries,
            truth=truth,
            _study_cache=study_cache,
            checkpoint_dir=folder,
            report=report,
        )

    def refit(params, count):
        study_cache.clear()
        _, final_personal, final_items, _ = snapshot(0)
        model = SASRec(k=200, epochs=count, device=device, sample_users=sample_users, **params).fit(
            final_personal, final_items, cutoff=0
        )
        return model.model.fit_trainer

    if not tune:
        print("SASRec | базовые параметры без Optuna")
        folder = Path(out) / "sasrec"
        folder.mkdir(parents=True, exist_ok=True)
        seed_everything(42)
        scores = {}

        def record(epoch, score):
            scores[epoch] = score

        with TemporaryDirectory(dir=folder) as tmp:
            fit_trial({}, Path(tmp), record)
            epoch = max(scores, key=scores.get)
            best = Path(tmp) / f"epoch={epoch}-Recall@200={scores[epoch]:.2f}.ckpt"
            checkpoint = folder / "validation.ckpt"
            best.replace(checkpoint)
        if not refit_final:
            return {"epochs": epoch + 1, "sample_users": sample_users}, checkpoint
        seed_everything(42)
        # Optuna может повторно использовать final.ckpt при возобновлении подбора.
        return save_final(refit({}, epoch + 1), folder, name="final_default.ckpt")

    # Не перечитываем многогигабайтный лог ради идентификатора эксперимента.
    inputs = [Path("data/history.parquet").stat(), Path("data/catalog.parquet").stat()]
    key = [(s.st_size, s.st_mtime_ns) for s in inputs]
    result = run_study(
        "sasrec",
        "Recall@200",
        SASREC_SPACE,
        fit_trial,
        refit if refit_final else None,
        out=out,
        trials=trials,
        epochs=epochs,
        data_key=[device, -DAY, key, _data_key(truth), sample_users],
    )
    if refit_final:
        return result
    params, checkpoint = result
    return {**params, "sample_users": sample_users}, checkpoint


def _generator_study(name, objective, out, trials):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3),
    )
    study.enqueue_trial(INITIAL_PARAMS[name])
    study.optimize(objective, n_trials=trials, gc_after_trial=True)
    study.trials_dataframe().to_csv(folder / "trials.csv", index=False)
    (folder / "best_params.json").write_text(
        json.dumps({"Recall@200": study.best_value, "params": study.best_params}, indent=2),
        encoding="utf8",
    )
    return study.best_params


def _tune_classical(data, out, trials):
    queries, personal, items, targets = data
    truth = metrics.interactions(targets)
    k = metrics.RECALL_K

    def evaluate(model):
        return metrics.recall200(metrics.recommendations(model.predict(queries)), truth)

    def personal_trial(trial):
        weight = trial.suggest_float("message_weight", 0.0, 100.0)
        return evaluate(TopPersonal(k=k, message_weight=weight).fit(personal, items))

    def knn_trial(trial):
        # Сглаживание меняет только сортировку, матрица взаимодействий общая.
        knn.shrinkage = trial.suggest_float("shrinkage", 0.0, 50.0)
        return evaluate(knn)

    def tune(name, objective):
        return _generator_study(name, objective, out, trials or DEFAULT_BUDGET[name])

    params = {"top_personal": tune("top_personal", personal_trial)}
    knn = ItemKNN(k=k).fit(personal, items, cutoff=-DAY)
    params["item_knn"] = tune("item_knn", knn_trial)
    return params


def tune_generators(
    validation_data, out, trials, epochs, *, device="cpu", sasrec_sample_users=SASRec.DEFAULT_SAMPLE_USERS,
    no_sasrec_tuning=False, no_sasrec=False,
):
    params = _tune_classical(validation_data, out, trials)
    if no_sasrec:
        return params, None
    params["sasrec"], validation_checkpoint = tune_sasrec(
        out=out, trials=trials or DEFAULT_BUDGET["sasrec"], epochs=epochs,
        refit_final=False, device=device, sample_users=sasrec_sample_users,
        tune=not no_sasrec_tuning, validation_data=validation_data,
    )
    return params, validation_checkpoint
