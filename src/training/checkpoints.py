"""Сохраняем пару чекпойнтов победителя после фиксации результата в Optuna."""

import os
import re
import stat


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


def save_final(trainer, out):
    """Публикуем финальную модель только после успешной записи на диск."""
    pending = out / "final.tmp.ckpt"
    trainer.save_checkpoint(pending)
    path = out / "final.ckpt"
    pending.replace(path)
    return path
