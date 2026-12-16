"""Чекпойнты моделей, метрики и отчёты об испытаниях Optuna."""

import csv
import os
import re
import stat
from pathlib import Path

import pandas as pd
import yaml
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO


def discard_pair(folder):
    # lstat проверяет сам каталог, не переходя по символическим ссылкам.
    try:
        info = folder.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        return
    if os.name == "nt" and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return
    # Удаляем только файлы, созданные двумя ModelCheckpoint в этом запуске.
    for path in folder.glob("epoch=*.ckpt"):
        if re.fullmatch(
            r"epoch=\d+-(?:last_epoch|(?:Recall@200|NDCG@10)=\d+\.\d{2})\.ckpt", path.name
        ):
            path.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()


def retain_winner(out, trials, best, metric):
    if best is not None:
        winner = out / f"best_trial_{best.number}"
        pending = out / f"tmp_trial_{best.number}"
        source = winner if winner.is_dir() else pending
        epoch = best.user_attrs["best_epoch"]
        last = max(best.intermediate_values)
        for name in (
            f"epoch={epoch}-{metric}={best.value:.2f}.ckpt",
            f"epoch={last}-last_epoch.ckpt",
        ):
            if not (source / name).is_file():
                raise FileNotFoundError(source / name)
        if source == pending:
            pending.rename(winner)
    for trial in trials:
        if best is None or trial.number != best.number:
            discard_pair(out / f"tmp_trial_{trial.number}")
            discard_pair(out / f"best_trial_{trial.number}")


def save_final(trainer, out, *, name="final.ckpt"):
    """Публикуем финальную модель только после успешной записи на диск."""
    path = out / name
    pending = path.with_suffix(".tmp.ckpt")
    trainer.save_checkpoint(pending)
    pending.replace(path)
    return path


def export_trials(study, out, metric, best):
    trials = study.get_trials(deepcopy=False)
    params = sorted({key for trial in trials for key in trial.params})
    with (
        (out / "metrics.csv").open("w", newline="", encoding="utf8") as metrics_file,
        (out / "trials.csv").open("w", newline="", encoding="utf8") as trials_file,
    ):
        history = csv.writer(metrics_file)
        summary = csv.writer(trials_file)
        history.writerow(["trial", "epoch", metric])
        summary.writerow(
            ["trial", "state", metric, "best_epoch", "epochs", "seconds", "error", *params]
        )
        for trial in trials:
            scores = trial.intermediate_values
            for epoch, score in sorted(scores.items()):
                history.writerow([trial.number, epoch, score])
            peak = max(scores, key=scores.get, default=None)
            summary.writerow(
                [
                    trial.number,
                    trial.state.name,
                    scores.get(peak),
                    peak,
                    len(scores),
                    trial.duration.total_seconds() if trial.duration else None,
                    trial.user_attrs.get("error"),
                    *(trial.params.get(k) for k in params),
                ]
            )
    if best is not None:
        data = {
            "trial": best.number,
            metric: best.value,
            "best_epoch": best.user_attrs["best_epoch"],
            "params": best.params,
        }
        (out / "best_params.yaml").write_text(
            yaml.safe_dump(data, sort_keys=False), encoding="utf8"
        )


def save_catboost(ranker, study, out):
    """Сохранить текущие результаты и отдельную версию эксперимента в Lightning."""
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    report = pd.DataFrame({"NDCG": [study.best_value]}, index=["CatBoost@10"])
    print(report.to_string())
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
    scores = {"CatBoost@10/NDCG": study.best_value}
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
