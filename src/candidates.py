"""Подбор генераторов и объединение выдачи на одном временном срезе."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import pandas as pd
import polars as pl
from pytorch_lightning import seed_everything

from src import metrics
from src.data import DAY, GROUP, snapshot
from src.hypertuning import DEFAULT_TRIALS, tune_sasrec
from src.models import RDLAE, SASRec, CatBoostRanker, ItemKNN, TopPersonal
from src.training.checkpoints import save_final

SOURCES = ("top_personal", "item_knn", "rdlae", "sasrec")
KEY = ["q", "item_id"]
FEATURES = [
    *CatBoostRanker.FEATURES,
    *(f"{source}_rank" for source in SOURCES),
    *(f"{source}_score" for source in SOURCES if source != "top_personal"),
    "common_users",
]
DEFAULT_BUDGET = {"top_personal": 20, "item_knn": 20, "rdlae": 20, "sasrec": DEFAULT_TRIALS["sasrec"]}
INITIAL_PARAMS = {
    "top_personal": {"message_weight": 0.0},
    "item_knn": {"shrinkage": 0.0},
    "rdlae": {"lambda_": 10.0, "dropout": 0.3, "xi": 0.2, "mode": "personal"},
}


def _study(name, objective, out, trials):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3),
    )
    study.enqueue_trial(INITIAL_PARAMS[name])
    if name == "rdlae" and trials > 1:
        study.enqueue_trial({**INITIAL_PARAMS[name], "mode": "anchor"})
    study.optimize(objective, n_trials=trials, gc_after_trial=True)
    study.trials_dataframe().to_csv(folder / "trials.csv", index=False)
    (folder / "best_params.json").write_text(
        json.dumps({"Recall@200": study.best_value, "params": study.best_params}, indent=2),
        encoding="utf8",
    )
    return study.best_params


def _tune_classical(out, trials):
    queries, personal, items, targets = snapshot(-DAY)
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

    def rdlae_trial(trial):
        model = RDLAE(
            k=k,
            lambda_=trial.suggest_float("lambda_", 0.1, 100.0, log=True),
            dropout=trial.suggest_float("dropout", 0.0, 0.7),
            xi=trial.suggest_float("xi", 0.0, 1.0),
            mode=trial.suggest_categorical("mode", ["personal", "anchor"]),
            cache_dir=out / "rdlae" / "cache",
        )
        return evaluate(model.fit(personal, items, cutoff=-DAY))

    def tune(name, objective):
        return _study(name, objective, out, trials or DEFAULT_BUDGET[name])

    params = {"top_personal": tune("top_personal", personal_trial)}
    knn = ItemKNN(k=k).fit(personal, items, cutoff=-DAY)
    params["item_knn"] = tune("item_knn", knn_trial)
    del knn
    params["rdlae"] = tune("rdlae", rdlae_trial)
    return params


def tune_generators(out, trials, epochs):
    params = _tune_classical(out, trials)
    params["sasrec"], validation_checkpoint = tune_sasrec(
        out=out, trials=trials or DEFAULT_BUDGET["sasrec"], epochs=epochs, refit_final=False
    )
    return params, validation_checkpoint


def merge_candidates(frames):
    """Одна строка на пару. Нулевой ранг означает отсутствие в данном источнике."""
    parts = []
    for source in SOURCES:
        rows = frames[source]
        if rows.empty:
            continue
        columns = {"pos": f"{source}_rank"}
        if source != "top_personal":
            columns["score"] = f"{source}_score"
        keep = [*KEY, *CatBoostRanker.FEATURES, *columns]
        if source == "item_knn":
            keep.append("common_users")
        parts.append(rows[keep].rename(columns=columns))
    if not parts:
        return pd.DataFrame(columns=[*KEY, *FEATURES, "pos"])
    # Сначала берём признаки пары из первого источника. Оценки остальных источников
    # присоединяем по ключу, не размножая одинаковые пары и не усредняя их ранги.
    base = pd.concat([part[[*KEY, *CatBoostRanker.FEATURES]] for part in parts], ignore_index=True)
    base = base.drop_duplicates(KEY).set_index(KEY)
    for part in parts:
        base = base.join(part.drop(columns=CatBoostRanker.FEATURES).set_index(KEY), validate="1:1")
    rows = base.reindex(columns=FEATURES).fillna(0).reset_index()
    rows = rows.sort_values("q", kind="stable", ignore_index=True)
    rows["pos"] = rows.groupby("q", sort=False).cumcount() + 1
    return rows


def _generator(source, params, personal, items, cutoff, out, sasrec_checkpoint, restore):
    options = dict(k=metrics.RECALL_K, **params[source])
    if source == "top_personal":
        return TopPersonal(**options).fit(personal, items)
    if source == "item_knn":
        return ItemKNN(**options).fit(personal, items, cutoff=cutoff)
    if source == "rdlae":
        if restore:
            return RDLAE.load(out / "rdlae" / "final")
        cache = out / "rdlae" / "cache" if cutoff == -DAY else None
        model = RDLAE(**options, cache_dir=cache).fit(personal, items, cutoff=cutoff)
        if cutoff == 0:
            model.save(out / "rdlae" / "final")
        return model
    if restore:
        sasrec_checkpoint = out / "sasrec" / "final.ckpt"
    if sasrec_checkpoint is not None:
        if cutoff != (0 if restore else -DAY):
            raise ValueError("Чекпойнт SASRec не соответствует границе среза.")
        return SASRec.load(
            sasrec_checkpoint, personal, items, cutoff=cutoff, k=metrics.RECALL_K
        )
    seed_everything(42)
    model = SASRec(**options).fit(personal, items, cutoff=cutoff)
    if cutoff == 0:
        save_final(model.model.fit_trainer, out / "sasrec")
    return model


def candidate_batches(
    data, cutoff, params, out, *, sasrec_checkpoint=None, restore=False, batch_size=2000
):
    """Последовательно выгружаем выдачи в Parquet, в памяти только одна модель."""
    queries, personal, items, _ = data
    # TopPersonal разбивает по q, остальные по группе и q. Делаем границы одинаковыми.
    ordered = queries.sort([*GROUP, "q"]).rename({"q": "original_q"}).with_row_index("q", 1)
    original = ordered["original_q"].to_numpy()
    ordered = ordered.drop("original_q")
    with TemporaryDirectory(dir=out) as directory:
        folder = Path(directory)
        for source in SOURCES:
            print(f"Генерация {source}, T = {cutoff // DAY} сут.")
            model = _generator(
                source, params, personal, items, cutoff, out, sasrec_checkpoint, restore
            )
            options = {} if source == "top_personal" else {"yield_empty": True}
            for index, rows in enumerate(model.predict_batches(ordered, batch_size, **options)):
                frame = pl.DataFrame({name: rows[name].to_numpy() for name in rows})
                frame.write_parquet(folder / f"{index}-{source}.parquet")
            del model
            gc.collect()

        for index, _ in enumerate(ordered.iter_slices(batch_size)):
            frames = {}
            for source in SOURCES:
                frame = pl.read_parquet(folder / f"{index}-{source}.parquet")
                frames[source] = pd.DataFrame({col.name: col.to_numpy() for col in frame})
            merged = merge_candidates(frames)
            if not merged.empty:
                merged["q"] = original[merged["q"].to_numpy() - 1]
            yield merged


def ensemble_fold(cutoff, params, out, *, sasrec_checkpoint=None):
    if cutoff > -DAY:
        raise ValueError("Для разметки нужны полные сутки после отсечения.")
    data = snapshot(cutoff)
    truth = metrics.interactions(data[3])
    batches = candidate_batches(data, cutoff, params, out, sasrec_checkpoint=sasrec_checkpoint)
    rows = pd.concat(batches, ignore_index=True).sort_values("q", kind="stable", ignore_index=True)
    labels = truth.rename(columns={"user_id": "q"}).assign(y=1)
    rows = rows.merge(labels, on=KEY, how="left", validate="1:1")
    rows["y"] = rows["y"].fillna(0).astype(np.int32)
    return rows, truth
