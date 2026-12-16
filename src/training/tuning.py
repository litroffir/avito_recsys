"""Последовательный подбор с возобновлением из SQLite или журнала Optuna."""

import hashlib
import json
import logging
import math
from contextlib import contextmanager
from pathlib import Path

import optuna
from filelock import FileLock
from optuna.trial import TrialState
from pytorch_lightning import seed_everything
from sqlalchemy.exc import ArgumentError

from .checkpoints import retain_winner, save_final
from .logging import export_trials

LOG = logging.getLogger(__name__)


@contextmanager
def study_storage(folder):
    """Сохраняем выбранный формат истории при возобновлении исследования."""
    database = folder / "optuna.db"
    journal = folder / "optuna.journal"
    if not journal.exists() or database.exists():
        try:
            storage = optuna.storages.RDBStorage(f"sqlite:///{database.resolve().as_posix()}")
        except ArgumentError as exc:
            # SQLAlchemy может не распознать вложенный enum при импорте моделей Optuna.
            if "Mapped[TrialValueType]" not in str(exc):
                raise
            if database.exists():
                raise RuntimeError(
                    f"Не удалось открыть {database}. Для продолжения подбора установите "
                    "SQLAlchemy==2.0.40 в окружении проекта и перезапустите процесс. "
                    "Для нового исследования выберите другой --out."
                ) from exc
            LOG.warning("SQLAlchemy не распознал TrialValueType. Сохраняем подбор в %s", journal)
        else:
            try:
                yield storage
            finally:
                storage.remove_session()
                storage.engine.dispose()
            return

    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock, JournalStorage

    path = str(journal.resolve())
    yield JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))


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
        with study_storage(folder) as storage:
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
