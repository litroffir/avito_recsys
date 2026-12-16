"""Метрики RecTools по запросам. Позиции начинаются с единицы."""

import pandas as pd
import polars as pl
from rectools.metrics import (
    MAP,
    NDCG,
    AvgRecPopularity,
    CatalogCoverage,
    HitRate,
    MeanInvUserFreq,
    Precision,
    Recall,
    calc_metrics,
)

RECALL_K = 200


def interactions(truth):
    # Один покупатель может иметь несколько запросов. В RecTools каждому нужен свой ключ.
    return pd.DataFrame({"user_id": truth["q"].to_numpy(), "item_id": truth["item_id"].to_numpy()})


def recommendations(rows):
    """Преобразовать позиции генератора или ранкера в формат RecTools."""
    return rows[["q", "item_id", "pos"]].rename(columns={"q": "user_id", "pos": "rank"})


def recall200(reco, truth):
    """Средняя полнота по всем запросам, включая промахи генератора."""
    if reco.empty:
        return 0.0
    return float(Recall(k=RECALL_K).calc(reco, truth))


def recall100(reco, truth):
    return float(Recall(k=100).calc(reco, truth))


def ndcg10(reco, truth):
    # Идеальный список ограничен числом релевантных объявлений конкретного запроса.
    return float(NDCG(k=10, divide_by_achievable=True).calc(reco, truth))


def _history_metrics(lists, history):
    # Каждая выдача уже обрезана до своего K. Уникальный ключ (этап, запрос)
    # позволяет один раз обработать историю для всех трёх списков.
    frames = []
    for stage, reco in lists.items():
        frames.append(reco.assign(user_id=stage + "/" + reco.user_id.astype(str)))
    combined = pd.concat(frames, ignore_index=True)
    k = int(combined["rank"].max())
    prev = pd.DataFrame(
        {col: history[col].to_numpy() for col in ("user_id", "item_id")}, copy=False
    )
    values = {}
    for name, norm in [("AvgRecPopularity", False), ("AvgRecPopularityNorm", True)]:
        metric = AvgRecPopularity(k=k, normalize=norm)
        values[name] = metric.calc_per_user(combined, prev)

    # Для MIUF нужны аудитории рекомендованных объявлений и число покупателей.
    # Для остальных объявлений достаточно сохранить по одному событию каждого покупателя.
    keep = prev.item_id.isin(combined.item_id.unique()) | ~prev.user_id.duplicated()
    values["MeanInvUserFreq"] = MeanInvUserFreq(k=k).calc_per_user(combined, prev.loc[keep])
    per_query = pd.DataFrame(values)
    return per_query.groupby(per_query.index.str.split("/").str[0]).mean()


def report(candidates, ranked, truth, catalog, cutoff):
    """Сравнить генератор и ранкер на одном срезе до финального обучения."""
    stages = [
        ("TopPersonal", candidates, 100),
        ("TopPersonal", candidates, 10),
        ("CatBoost", ranked, 10),
    ]
    return stage_report(stages, truth, catalog, cutoff)


def stage_report(stages, truth, catalog, cutoff):
    """Сравнить произвольные выдачи (название, рекомендации, K) на одном срезе."""
    lists = {}
    results = {}
    for name, reco, k in stages:
        stage = f"{name}@{k}"
        reco = reco.loc[reco["rank"] <= k]
        metrics = {
            "Recall": Recall(k=k),
            "NDCG": NDCG(k=k, divide_by_achievable=True),
            "Precision": Precision(k=k),
            "MAP": MAP(k=k, divide_by_k=False),
            "HitRate": HitRate(k=k),
            "CatalogCoverage": CatalogCoverage(k=k),
            "CatalogCoverageNorm": CatalogCoverage(k=k, normalize=True),
        }
        if reco.empty:
            results[stage] = dict.fromkeys(metrics, 0.0)
            continue
        lists[stage] = reco
        results[stage] = calc_metrics(metrics, reco, interactions=truth, catalog=catalog)

    table = pd.DataFrame.from_dict(results, orient="index").rename_axis("stage")
    if not lists:
        return table.assign(AvgRecPopularity=float("nan"), AvgRecPopularityNorm=float("nan"),
                            MeanInvUserFreq=float("nan"))
    history = (
        pl.scan_parquet("data/history.parquet")
        .filter(pl.col("event_time_offset_us") < cutoff)
        .select("user_id", "item_id")
        .collect(engine="streaming")
    )
    return table.join(_history_metrics(lists, history)).rename_axis("stage")
