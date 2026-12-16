"""Общие признаки и формат выдачи ранкеров."""

BASE_FEATURES = ["views", "fav", "hours", "pop", "messages", "local_match"]


def top_k(candidates, scores, k):
    """При равных оценках сохраняем порядок генератора."""
    ranked = candidates[["q", "item_id"]].assign(score=scores)
    ranked = ranked.sort_values("score", ascending=False, kind="stable")
    ranked["pos"] = ranked.groupby("q", sort=False).cumcount() + 1
    return ranked.loc[ranked["pos"] <= k, ["q", "item_id", "pos"]]


# Обе модели используют общие определения выше при импорте.
from .catboost import CatBoostRanker  # noqa: E402
from .dcn_v2 import DCNV2  # noqa: E402

__all__ = ["BASE_FEATURES", "CatBoostRanker", "DCNV2", "top_k"]
