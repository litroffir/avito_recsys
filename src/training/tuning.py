"""Последовательный подбор с возобновлением из Optuna SQLite."""

import hashlib
import json
import math
from pathlib import Path

import optuna
from filelock import FileLock
from optuna.trial import TrialState
from pytorch_lightning import seed_everything

from .checkpoints import retain_winner, save_final
from .logging import export_trials


def experiment_directory(out, model, signature):
    root = Path(out) / model
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    # Идентификатор не включает бюджет trial, его можно увеличить при перезапуске.
    marker = root / "experiment.txt"
    if marker.is_file() and marker.read_text() != digest:
        root = root / digest
    root.mkdir(exist_ok=True, parents=True)
    (root / "experiment.txt").write_text(digest)
    return root


def run_study(model, metric, space, train, refit, *, out, trials, epochs, data_key):
    """train получает параметры, каталог пары чекпойнтов и функцию отчёта за эпоху."""
    if trials < 1 or epochs < 1:
        raise ValueError("Число испытаний и эпох должно быть положительным.")
    signature = [data_key, metric, epochs, space]
    base = Path(out) / model
    base.mkdir(exist_ok=True, parents=True)
    with FileLock(str(base / "study.lock"), timeout=0):
        folder = experiment_directory(out, model, signature)
        storage = optuna.storages.RDBStorage(
            f"sqlite:///{(folder / 'optuna.db').resolve().as_posix()}"
        )
        try:
            study = optuna.create_study(
                study_name=model,
                storage=storage,
                load_if_exists=True,
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=8),
                pruner=optuna.pruners.MedianPruner(
                    n_startup_trials=5,
                    n_warmup_steps=5 if model == "sasrec" else 3,
                    interval_steps=1,
                    n_min_trials=3,
                ),
            )
            best = optimize(study, folder, metric, space, train, trials)
            if refit is None:
                # Для составного пайплайна веса до -DAY нужны отдельно от финальных.
                epoch = best.user_attrs["best_epoch"]
                path = folder / f"best_trial_{best.number}" / f"epoch={epoch}-{metric}={best.value:.2f}.ckpt"
                return {**best.params, "epochs": epoch + 1}, path
            final = folder / "final.ckpt"
            if final.is_file() and study.user_attrs.get("final_trial") == best.number:
                return final
            seed_everything(42)
            trainer = refit(best.params, best.user_attrs["best_epoch"] + 1)
            final = save_final(trainer, folder)
            study.set_user_attr("final_trial", best.number)
            return final
        finally:
            storage.remove_session()
            storage.engine.dispose()


def optimize(study, folder, metric, space, train, budget):
    def objective(trial):
        seed_everything(42)
        scores = {}

        def report(epoch, score):
            if not math.isfinite(score):
                raise ValueError(f"{metric} не определена на эпохе {epoch}.")
            scores[epoch] = score
            trial.report(score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            params = {}
            for name, values in space.items():
                if isinstance(values, dict):
                    params[name] = trial.suggest_float(name, **values)
                else:
                    params[name] = trial.suggest_categorical(name, values)
            pending = folder / f"tmp_trial_{trial.number}"
            pending.mkdir()
            train(params, pending, report)
            peak = max(scores, key=scores.get)
            trial.set_user_attr("best_epoch", peak)
            return scores[peak]
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            raise

    def sync(study, trial=None):
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        best = study.best_trial if completed else None
        retain_winner(folder, study.get_trials(deepcopy=False), best, metric)
        export_trials(study, folder, metric, best)

    # Под блокировкой RUNNING мог остаться только от оборванного процесса.
    for stale in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(stale.number, state=TrialState.FAIL)
    previous = study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED))
    if study.trials:
        sync(study)
        # Не повторяем случайные стартовые предложения с тем же seed после рестарта.
        study.sampler = optuna.samplers.TPESampler(seed=42 + len(study.trials), n_startup_trials=8)
    try:
        study.optimize(
            objective,
            n_trials=max(0, budget - len(previous)),
            callbacks=[sync],
            gc_after_trial=True,
        )
    except BaseException:
        sync(study)
        raise
    return study.best_trial
