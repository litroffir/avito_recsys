"""Ранжирование объявлений с помощью CatBoost."""

from typing import ClassVar

import pandas as pd
from catboost import CatBoostRanker as NativeRanker


class CatBoostRanker:
    """Обучается на группах запросов и возвращает позиции кандидатов."""

    FEATURES: ClassVar[list[str]] = ["views", "fav", "hours", "pop", "messages", "local_match"]

    def __init__(self, *, features=None, **params):
        self.FEATURES = list(features or self.FEATURES)
        defaults = {
            "loss_function": "YetiRank:mode=NDCG;top=10;dcg_denominator=LogPosition;permutations=5",
            "random_seed": 42,
            "allow_writing_files": False,
            "verbose": False,
        }
        self.model = NativeRanker(**(defaults | params))

    def fit(self, rows):
        # Если генератор пропустил все цели, в запросе нет пары для YetiRank.
        # Такие запросы остаются в валидации с нулевым вкладом.
        train = rows[rows.groupby("q")["y"].transform("sum") > 0]
        self.model.fit(train[self.FEATURES], train["y"], group_id=train["q"])
        return self

    def predict(self, candidates, k=10):
        """Вернуть топ-k с позициями от единицы, как у генератора."""
        if not self.model.is_fitted():
            raise RuntimeError("Перед прогнозом обучите или загрузите CatBoostRanker.")
        if k < 1:
            raise ValueError("k должно быть положительным.")
        if candidates.empty:
            return candidates[["q", "item_id", "pos"]].copy()

        scores = self.model.predict(candidates[self.FEATURES])
        # При равных оценках сохраняем порядок генератора.
        ranked = candidates[["q", "item_id"]].assign(score=scores)
        ranked = ranked.sort_values("score", ascending=False, kind="stable")
        ranked["pos"] = ranked.groupby("q", sort=False).cumcount() + 1
        return ranked.loc[ranked["pos"] <= k, ["q", "item_id", "pos"]]

    def refit(self, train, validation):
        """Заново обучить модель на обоих срезах после валидации."""
        # В обоих срезах нумерация начинается с 1. Разделяем запросы перед склейкой.
        shifted = validation.assign(q=validation["q"] + train["q"].max())
        return self.fit(pd.concat([train, shifted], ignore_index=True))

    def save(self, path):
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path):
        ranker = cls()
        ranker.model.load_model(str(path))
        ranker.FEATURES = ranker.model.feature_names_
        return ranker
