"""Генерация, объединение и разметка кандидатов на одном временном срезе."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import polars as pl
from pytorch_lightning import seed_everything

from src import metrics
from src.data import DAY, GROUP, snapshot
from src.models import ItemKNN, SASRec, TopPersonal
from src.models.rankers import BASE_FEATURES
from src.training.artifacts import save_final

CLASSICAL_SOURCES = ("top_personal", "item_knn")
SOURCES = (*CLASSICAL_SOURCES, "sasrec")
KEY = ["q", "item_id"]


def sources_for(params):
    for sources in (SOURCES, CLASSICAL_SOURCES):
        if set(params) == set(sources):
            return sources
    raise ValueError("Состав генераторов изменился. Переобучите пайплайн без --checkpoint.")


def features_for(sources):
    return [
        *BASE_FEATURES,
        *(f"{source}_rank" for source in sources),
        *(f"{source}_score" for source in sources if source != "top_personal"),
        "common_users",
    ]


FEATURES = features_for(SOURCES)
CLASSICAL_FEATURES = features_for(CLASSICAL_SOURCES)


def merge_candidates(frames):
    """Одна строка на пару. Нулевой ранг означает отсутствие в данном источнике."""
    parts = []
    sources = sources_for(frames)
    features = features_for(sources)
    for source in sources:
        rows = frames[source]
        if rows.empty:
            continue
        columns = {"pos": f"{source}_rank"}
        if source != "top_personal":
            columns["score"] = f"{source}_score"
        keep = [*KEY, *BASE_FEATURES, *columns]
        if source == "item_knn":
            keep.append("common_users")
        parts.append(rows[keep].rename(columns=columns))
    if not parts:
        return pd.DataFrame(columns=[*KEY, *features, "pos"])
    # Сначала берём признаки пары из первого источника. Оценки остальных источников
    # присоединяем по ключу, не размножая одинаковые пары и не усредняя их ранги.
    base = pd.concat([part[[*KEY, *BASE_FEATURES]] for part in parts], ignore_index=True)
    base = base.drop_duplicates(KEY).set_index(KEY)
    for part in parts:
        base = base.join(part.drop(columns=BASE_FEATURES).set_index(KEY), validate="1:1")
    rows = base.reindex(columns=features).fillna(0).reset_index()
    rows = rows.sort_values("q", kind="stable", ignore_index=True)
    rows["pos"] = rows.groupby("q", sort=False).cumcount() + 1
    return rows


def _generator(source, params, personal, items, cutoff, out, sasrec_checkpoint, restore, device):
    options = dict(k=metrics.RECALL_K, **params[source])
    if source == "top_personal":
        return TopPersonal(**options).fit(personal, items)
    if source == "item_knn":
        return ItemKNN(**options).fit(personal, items, cutoff=cutoff)
    if source != "sasrec":
        raise ValueError(f"Неизвестный генератор: {source}")
    if restore:
        sasrec_checkpoint = out / "sasrec" / "final.ckpt"
    if sasrec_checkpoint is not None:
        if cutoff != (0 if restore else -DAY):
            raise ValueError("Чекпойнт SASRec не соответствует границе среза.")
        return SASRec.load(
            sasrec_checkpoint, personal, items, cutoff=cutoff, k=metrics.RECALL_K, device=device
        )
    seed_everything(42)
    model = SASRec(device=device, **options).fit(personal, items, cutoff=cutoff)
    if cutoff == 0:
        save_final(model.model.fit_trainer, out / "sasrec")
    return model


def candidate_batches(
    data, cutoff, params, out, *, sasrec_checkpoint=None, restore=False, batch_size=2000, device="cpu"
):
    """Последовательно выгружаем выдачи в Parquet, в памяти только одна модель."""
    queries, personal, items, _ = data
    sources = sources_for(params)
    # TopPersonal разбивает по q, остальные по группе и q. Делаем границы одинаковыми.
    ordered = queries.sort([*GROUP, "q"]).rename({"q": "original_q"}).with_row_index("q", 1)
    original = ordered["original_q"].to_numpy()
    ordered = ordered.drop("original_q")
    with TemporaryDirectory(dir=out) as directory:
        folder = Path(directory)
        for source in sources:
            print(f"Генерация {source}, T = {cutoff // DAY} сут.")
            model = _generator(
                source, params, personal, items, cutoff, out, sasrec_checkpoint, restore, device
            )
            options = {} if source == "top_personal" else {"yield_empty": True}
            for index, rows in enumerate(model.predict_batches(ordered, batch_size, **options)):
                frame = pl.DataFrame({name: rows[name].to_numpy() for name in rows})
                frame.write_parquet(folder / f"{index}-{source}.parquet")
            del model
            gc.collect()

        for index, _ in enumerate(ordered.iter_slices(batch_size)):
            frames = {}
            for source in sources:
                frame = pl.read_parquet(folder / f"{index}-{source}.parquet")
                frames[source] = pd.DataFrame({col.name: col.to_numpy() for col in frame})
            merged = merge_candidates(frames)
            if not merged.empty:
                merged["q"] = original[merged["q"].to_numpy() - 1]
            yield merged


def build_fold(
    cutoff, *, data=None, params=None, out=None, sasrec_checkpoint=None, device="cpu"
):
    """Вернуть размеченных кандидатов и все цели, включая промахи генераторов."""
    if cutoff > -DAY:
        raise ValueError("Для разметки нужны полные сутки после отсечения.")
    if data is None:
        data = snapshot(cutoff)
    queries, personal, items, targets = data
    if params is None:
        rows = TopPersonal().fit(personal, items).predict(queries)
    else:
        batches = candidate_batches(
            data, cutoff, params, out, sasrec_checkpoint=sasrec_checkpoint, device=device
        )
        rows = pd.concat(batches, ignore_index=True).sort_values("q", kind="stable", ignore_index=True)

    # Метки присоединяем только после отбора кандидатов.
    truth = metrics.interactions(targets)
    labels = truth.rename(columns={"user_id": "q"}).assign(y=1)
    rows = rows.merge(labels, on=KEY, how="left", validate="1:1")
    rows["y"] = rows["y"].fillna(0).astype("int32")
    return rows, truth
