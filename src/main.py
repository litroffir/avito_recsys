"""Обучение, валидация, сохранение артефактов и пакетный прогноз."""

import argparse
import csv
import json
from pathlib import Path

import polars as pl
import torch
from catboost.utils import get_gpu_device_count
from pytorch_lightning.plugins.io import TorchCheckpointIO

from src.candidates import (
    CLASSICAL_FEATURES, FEATURES, build_fold, candidate_batches, features_for, sources_for,
)
from src.data import DAY, snapshot
from src.models import DCNV2, CatBoostRanker, SASRec, TopPersonal
from src.training.artifacts import save_catboost
from src.training.hypertuning import (
    DEFAULT_TRIALS,
    tune_catboost,
    tune_dcn_v2,
    tune_generators,
    tune_sasrec,
)

OUT = Path("results")


def predict_test(
    ranker=None, *, sasrec_checkpoint=None, params=None, out=OUT, restore=False, device="cpu"
):
    """Один проход по расширенной выборке для обоих файлов ответа."""
    data = snapshot(0)
    queries, personal, items, _ = data
    if params is not None:
        batches = candidate_batches(data, 0, params, out, restore=restore, device=device)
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


def load_ranker(path, kind="catboost", *, device="cpu"):
    """Восстановить финальный ранкер из чекпойнта Lightning."""
    if kind == "dcn":
        return DCNV2.load_from_checkpoint(path, map_location="cpu", weights_only=True).to(device)
    state = TorchCheckpointIO().load_checkpoint(path, map_location="cpu", weights_only=True)
    if state["features"] not in (CatBoostRanker.FEATURES, FEATURES, CLASSICAL_FEATURES):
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


def train_ranker(model, train, validation, truth, trials, epochs, out, *, features=None, device="cpu"):
    trials = trials or DEFAULT_TRIALS[model]
    if model == "dcn_v2":
        return tune_dcn_v2(
            train, validation, truth, out=out, trials=trials, epochs=epochs,
            features=features, device=device,
        )

    study, best = tune_catboost(
        train, validation, truth, trials=trials, features=features, device=device
    )
    out.mkdir(parents=True, exist_ok=True)
    best.save(out / "validation_ranker.cbm")

    # Только после оценки разрешаем модели увидеть разметку валидационного среза.
    final_model = CatBoostRanker(features=features, device=device, **study.best_params)
    final_model.refit(train, validation)
    return save_catboost(final_model, study, out)


def train_ensemble(
    ranker, trials, epochs, out, *, device="cpu", sasrec_sample_users=SASRec.DEFAULT_SAMPLE_USERS,
    no_sasrec_tuning=False, no_sasrec=False,
):
    # Срез за последние сутки общий для подбора генераторов и оценки ранкера.
    data = snapshot(-DAY)
    params, sasrec_validation = tune_generators(
        data, out, trials, epochs, device=device, sasrec_sample_users=sasrec_sample_users,
        no_sasrec_tuning=no_sasrec_tuning, no_sasrec=no_sasrec,
    )
    validation, truth = build_fold(
        -DAY, data=data, params=params, out=out, sasrec_checkpoint=sasrec_validation, device=device
    )
    del data
    train, _ = build_fold(-2 * DAY, params=params, out=out, device=device)
    checkpoint = train_ranker(
        "dcn_v2" if ranker == "dcn" else ranker, train, validation, truth, trials, epochs, out,
        features=features_for(sources_for(params)), device=device,
    )
    return params, checkpoint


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
    no_sasrec_tuning=False, no_sasrec=False,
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
    if no_sasrec and (model or run_baseline or no_sasrec_tuning):
        raise ValueError("--no-sasrec применяется к ансамблю без --model, --run-baseline и --no-sasrec-tuning.")

    if checkpoint is not None and Path(checkpoint).suffix == ".json":
        manifest = Path(checkpoint)
        config = json.loads(manifest.read_text(encoding="utf8"))
        sources = sources_for(config["generators"])
        if no_sasrec and "sasrec" in sources:
            raise ValueError("Сохранённый пайплайн использует SASRec.")
        if model or (ranker and ranker != config["ranker"]):
            raise ValueError("Выбранная модель не совпадает с сохранённым пайплайном.")
        _check_device(device, neural="sasrec" in sources or config["ranker"] == "dcn",
                      catboost=config["ranker"] == "catboost", training=False)
        fitted = load_ranker(manifest.parent / config["checkpoint"], config["ranker"], device=device)
        if list(fitted.FEATURES) != features_for(sources):
            raise ValueError("Признаки ранкера не соответствуют генераторам в pipeline.json.")
        predictions = predict_test(
            fitted, params=config["generators"], out=manifest.parent, restore=True, device=device
        )
        save_answers(predictions, out)
        return

    if not run_baseline and model is None and checkpoint is None:
        ranker = ranker or "catboost"
        _check_device(device, neural=not no_sasrec or ranker == "dcn",
                      catboost=ranker == "catboost", training=True)
        folder = out / "ensemble"
        params, path = train_ensemble(
            ranker, trials, epochs, folder, device=device, sasrec_sample_users=sasrec_sample_users,
            no_sasrec_tuning=no_sasrec_tuning, no_sasrec=no_sasrec,
        )
        predictions = predict_test(
            load_ranker(path, ranker, device=device), params=params, out=folder, device=device
        )
        config = {
            "ranker": ranker,
            "checkpoint": path.relative_to(folder).as_posix(),
            "generators": params,
            "sasrec_tuning": not (no_sasrec or no_sasrec_tuning),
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
    answers = out if model == "catboost" else out / model
    if checkpoint is None:
        if model == "sasrec":
            checkpoint = tune_sasrec(
                out=out, trials=trials or DEFAULT_TRIALS[model], epochs=epochs, device=device,
                sample_users=sasrec_sample_users, tune=not no_sasrec_tuning,
            )
        else:
            train, _ = build_fold(-2 * DAY)
            validation, truth = build_fold(-DAY)
            checkpoint = train_ranker(
                model, train, validation, truth, trials, epochs, out, device=device
            )
        if model != "catboost":
            answers = checkpoint.parent
    print("Прогноз из чекпойнта", checkpoint)
    if model == "sasrec":
        predictions = predict_test(sasrec_checkpoint=checkpoint, device=device)
    else:
        fitted = load_ranker(checkpoint, "dcn" if model == "dcn_v2" else "catboost", device=device)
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
    parser.add_argument("--no-sasrec", action="store_true",
                        help="Использовать только TopPersonal и ItemKNN")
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
