"""Обучение, валидация, сохранение артефактов и пакетный прогноз."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import polars as pl
import torch
from catboost.utils import get_gpu_device_count
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO

from src import metrics
from src.candidates import FEATURES, SOURCES, candidate_batches, ensemble_fold, tune_generators
from src.data import DAY, snapshot
from src.hypertuning import DEFAULT_TRIALS, tune_catboost, tune_dcn_v2, tune_sasrec
from src.models import DCNV2, CatBoostRanker, SASRec, TopPersonal

OUT = Path("results")


def build_fold(cutoff):
    """Вернуть кандидатов с метками, полную разметку и каталог для оценки."""
    if cutoff > -DAY:
        raise ValueError("Для разметки нужны полные сутки после отсечения.")
    queries, personal, items, targets = snapshot(cutoff)
    generator = TopPersonal().fit(personal, items)
    candidates = generator.predict(queries)

    # Добавляем метку только после отбора кандидатов. Полный список целей
    # храним отдельно, иначе завысим Recall и NDCG при промахах генератора.
    truth = metrics.interactions(targets)
    positives = truth.rename(columns={"user_id": "q"}).assign(y=1)
    rows = candidates.merge(positives, how="left", on=["q", "item_id"])
    rows["y"] = rows["y"].fillna(0).astype("int32")
    return rows, truth, items["item_id"].to_numpy()


def predict_test(
    ranker=None, *, sasrec_checkpoint=None, params=None, out=OUT, restore=False, device="cpu"
):
    """Один проход по расширенной выборке для обоих файлов ответа."""
    queries, personal, items, _ = snapshot(0)
    if params is not None:
        batches = candidate_batches(
            (queries, personal, items, None), 0, params, out, restore=restore, device=device
        )
    elif sasrec_checkpoint is not None:
        generator = SASRec.load(sasrec_checkpoint, personal, items, cutoff=0, k=10, device=device)
        batches = generator.predict_batches(queries)
    else:
        batches = TopPersonal().fit(personal, items).predict_batches(queries)
    results = {}
    for batch in batches:
        if batch.empty:
            continue
        ranked = batch if sasrec_checkpoint is not None else ranker.predict(batch)
        lists = ranked["item_id"].astype(str).groupby(ranked["q"]).agg(" ".join)
        results.update(lists.to_dict())

    # В ответе сохраняем и запросы без кандидатов.
    return {
        request_id: results.get(q, "")
        for request_id, q in queries.select("request_id", "q").iter_rows()
    }


def save_artifacts(ranker, study, report, out):
    """Сохранить текущие результаты и отдельную версию эксперимента в Lightning."""
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    report = report.loc[["CatBoost@10"], ["NDCG"]]
    report.to_csv(out / "metrics.csv")
    model_path = out / "ranker.cbm"
    ranker.save(model_path)

    logger = CSVLogger(save_dir=str(out), name="lightning")
    logger.log_hyperparams(
        {
            "ranker": ranker.model.get_params(),
            "features": ranker.FEATURES,
            "best_trial": study.best_trial.number,
            "n_trials": len(study.trials),
        }
    )
    # Значения относятся к валидации до переобучения на объединённых срезах.
    scores = {
        f"{stage}/{name}": float(value)
        for stage, row in report.iterrows()
        for name, value in row.items()
    }
    logger.log_metrics(scores, step=study.best_trial.number)
    logger.save()

    # CatBoost хранит деревья в формате CBM. Включаем их в чекпойнт целиком,
    # чтобы для восстановления не требовался отдельный файл модели.
    checkpoint = Path(logger.log_dir) / "ranker.ckpt"
    TorchCheckpointIO().save_checkpoint(
        {
            "catboost_cbm": model_path.read_bytes(),
            "features": ranker.FEATURES,
            "best_params": study.best_params,
            "validation_metrics": scores,
        },
        checkpoint,
    )
    return checkpoint


def load_ranker(path, *, device="cpu"):
    """Восстановить финальный ранкер из чекпойнта Lightning."""
    state = TorchCheckpointIO().load_checkpoint(path, map_location="cpu", weights_only=True)
    if state["features"] not in (CatBoostRanker.FEATURES, FEATURES):
        raise ValueError("Набор или порядок признаков отличается от сохранённой модели.")
    ranker = CatBoostRanker(device=device, features=state["features"], **state["best_params"])
    ranker.model.load_model(blob=state["catboost_cbm"])
    return ranker


def save_answers(predictions, out=OUT):
    """Записать обе выборки в порядке запросов из соответствующих Parquet."""
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "_extra"):
        requests = pl.read_parquet(f"data/requests{suffix}.parquet", columns=["request_id"])
        with (out / f"answer{suffix}.csv").open("w", newline="", encoding="utf8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            for request_id in requests["request_id"]:
                writer.writerow([request_id, predictions[request_id]])


def fit_catboost(train, validation, truth, trials, out, *, features=None, device="cpu"):
    study, best = tune_catboost(
        train, validation, truth, trials=trials, features=features, device=device
    )
    report = pd.DataFrame({"NDCG": [study.best_value]}, index=["CatBoost@10"])
    print(report.to_string())
    out.mkdir(parents=True, exist_ok=True)
    best.save(out / "validation_ranker.cbm")

    # Только после оценки разрешаем модели увидеть разметку валидационного среза.
    final_model = CatBoostRanker(features=features, device=device, **study.best_params)
    final_model.refit(train, validation)
    return save_artifacts(final_model, study, report, out)


def train_pipeline(trials, out, *, device="cpu"):
    train = build_fold(-2 * DAY)[0]
    validation, truth, _ = build_fold(-DAY)
    return fit_catboost(train, validation, truth, trials, out, device=device)


def train_ensemble(
    ranker, trials, epochs, out, *, device="cpu", sasrec_sample_users=SASRec.DEFAULT_SAMPLE_USERS,
    no_sasrec_tuning=False,
):
    params, sasrec_validation = tune_generators(
        out, trials, epochs, device=device, sasrec_sample_users=sasrec_sample_users,
        no_sasrec_tuning=no_sasrec_tuning,
    )
    train, _ = ensemble_fold(-2 * DAY, params, out, device=device)
    validation, truth = ensemble_fold(
        -DAY, params, out, sasrec_checkpoint=sasrec_validation, device=device
    )
    if ranker == "dcn":
        checkpoint = tune_dcn_v2(
            train, validation, truth, out=out, trials=trials or DEFAULT_TRIALS["dcn_v2"],
            epochs=epochs, features=FEATURES, device=device,
        )
    else:
        checkpoint = fit_catboost(
            train, validation, truth, trials or DEFAULT_TRIALS["catboost"], out,
            features=FEATURES, device=device,
        )
    return params, checkpoint


def _ranker(path, kind, device):
    if kind == "dcn":
        return DCNV2.load_from_checkpoint(path, map_location="cpu", weights_only=True).to(device)
    return load_ranker(path, device=device)


def _check_device(device, *, neural, catboost, training):
    if device == "cpu":
        return
    if device != "cuda":
        raise ValueError("Устройство должно быть cpu или cuda.")
    if neural and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна в PyTorch. Проверьте драйвер, сборку torch или задайте --device cpu.")
    if catboost and get_gpu_device_count() < 1:
        raise RuntimeError("CatBoost не видит GPU. Проверьте драйвер или задайте --device cpu.")
    if catboost and training:
        print("На CUDA CatBoost использует YetiRank Classic. Метрика подбора — NDCG@10.")


def main(
    trials=None, checkpoint=None, *, model=None, out=OUT, epochs=30,
    run_baseline=False, ranker=None, device="cpu", sasrec_sample_users=SASRec.DEFAULT_SAMPLE_USERS,
    no_sasrec_tuning=False,
):
    out = Path(out)
    if sasrec_sample_users < 0:
        raise ValueError("--sasrec-sample-users должен быть неотрицательным.")
    if epochs < 1 or (trials is not None and trials < 1):
        raise ValueError("Число эпох и испытаний должно быть положительным.")
    if ranker not in (None, "catboost", "dcn"):
        raise ValueError("Выберите catboost или dcn.")
    if run_baseline and (model or ranker == "dcn" or checkpoint):
        raise ValueError("Бейзлайн обучает TopPersonal + CatBoost с нуля.")
    if model and ranker:
        raise ValueError("Используйте либо --model, либо --ranker.")

    if checkpoint is not None and Path(checkpoint).suffix == ".json":
        manifest = Path(checkpoint)
        config = json.loads(manifest.read_text(encoding="utf8"))
        if set(config["generators"]) != set(SOURCES):
            raise ValueError(
                "Состав генераторов изменился. Переобучите пайплайн без --checkpoint."
            )
        if model or (ranker and ranker != config["ranker"]):
            raise ValueError("Выбранная модель не совпадает с сохранённым пайплайном.")
        _check_device(device, neural=True, catboost=config["ranker"] == "catboost", training=False)
        fitted = _ranker(manifest.parent / config["checkpoint"], config["ranker"], device)
        predictions = predict_test(
            fitted, params=config["generators"], out=manifest.parent, restore=True, device=device
        )
        save_answers(predictions, out)
        return

    if not run_baseline and model is None and checkpoint is None:
        ranker = ranker or "catboost"
        _check_device(device, neural=True, catboost=ranker == "catboost", training=True)
        folder = out / "ensemble"
        params, path = train_ensemble(
            ranker, trials, epochs, folder, device=device, sasrec_sample_users=sasrec_sample_users,
            no_sasrec_tuning=no_sasrec_tuning,
        )
        predictions = predict_test(
            _ranker(path, ranker, device), params=params, out=folder, device=device
        )
        config = {
            "ranker": ranker,
            "checkpoint": path.relative_to(folder).as_posix(),
            "generators": params,
            "sasrec_tuning": not no_sasrec_tuning,
        }
        manifest = folder / "pipeline.json"
        manifest.write_text(json.dumps(config, indent=2), encoding="utf8")
        print("Пайплайн для повторного прогноза", manifest)
        save_answers(predictions, out)
        return

    # Обратная совместимость для одиночных моделей и старых .ckpt.
    model = model or ("dcn_v2" if ranker == "dcn" else "catboost")
    _check_device(
        device, neural=model != "catboost", catboost=model == "catboost", training=checkpoint is None
    )
    if trials is None:
        trials = DEFAULT_TRIALS[model]
    answers = out if model == "catboost" else out / model
    if checkpoint is None:
        if model == "sasrec":
            checkpoint = tune_sasrec(
                out=out, trials=trials, epochs=epochs, device=device, sample_users=sasrec_sample_users,
                tune=not no_sasrec_tuning,
            )
        elif model == "dcn_v2":
            train = build_fold(-2 * DAY)[0]
            validation, truth, _ = build_fold(-DAY)
            checkpoint = tune_dcn_v2(
                train, validation, truth, out=out, trials=trials, epochs=epochs, device=device
            )
        else:
            checkpoint = train_pipeline(trials, out, device=device)
        if model != "catboost":
            answers = checkpoint.parent
    print("Прогноз из чекпойнта", checkpoint)
    if model == "sasrec":
        predictions = predict_test(sasrec_checkpoint=checkpoint, device=device)
    else:
        fitted = _ranker(checkpoint, "dcn" if model == "dcn_v2" else "catboost", device)
        if list(fitted.FEATURES) != CatBoostRanker.FEATURES:
            raise ValueError("Для полного пайплайна передайте --checkpoint с путём к pipeline.json.")
        predictions = predict_test(fitted, device=device)
    save_answers(predictions, answers)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-run_baseline", "--run_baseline", "--run-baseline", action="store_true",
        help="Обучить TopPersonal + CatBoost и записать оба ответа",
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--ranker", "-ranker", choices=["catboost", "dcn"],
                        help="Ранкер полного пайплайна (по умолчанию catboost)")
    choice.add_argument("--model", choices=DEFAULT_TRIALS, help="Старый запуск одной модели")
    parser.add_argument("--device", "-device", choices=["cpu", "cuda"], default="cpu",
                        help="Устройство для CatBoost, DCN-V2 и SASRec (по умолчанию cpu)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=30, help="Лимит эпох нейросети")
    parser.add_argument("--no-sasrec-tuning", action="store_true",
                        help="Обучить SASRec с базовыми параметрами без подбора Optuna")
    parser.add_argument(
        "--sasrec-sample-users", type=int, default=SASRec.DEFAULT_SAMPLE_USERS,
        help="Лимит покупателей для обучения SASRec (по умолчанию %(default)s, 0 — все)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trials", type=int, help="Число испытаний Optuna на каждую модель")
    mode.add_argument("--checkpoint", type=Path, help="pipeline.json или .ckpt одиночной модели")
    args = parser.parse_args(argv)
    if args.run_baseline and (args.model or args.ranker == "dcn" or args.checkpoint):
        parser.error("Бейзлайн обучает TopPersonal + CatBoost с нуля.")
    return args


if __name__ == "__main__":
    main(**vars(parse_args()))
