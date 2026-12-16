"""Восстанавливаем отчёты из истории Optuna, в том числе после перезапуска."""

import csv

import yaml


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
