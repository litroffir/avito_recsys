"""Общая подготовка данных для генераторов, которым нужен полный лог."""

from abc import ABC, abstractmethod

import pandas as pd
import polars as pl

from src.data import GROUP, PAIR


class HistoryGenerator(ABC):
    """История обучения и персональные признаки ограничены одной границей времени."""

    extra_scores = {}

    def __init__(self, k=100):
        if k < 1:
            raise ValueError("k должно быть положительным.")
        self.k = k
        self._fitted = False

    @staticmethod
    def _events_before(cutoff, history):
        if history is None:
            history = pl.scan_parquet("data/history.parquet")
        return history.lazy().filter(pl.col("event_time_offset_us") < cutoff).select(
            *PAIR, ts="event_time_offset_us"
        )

    def fit(self, personal, items, *, cutoff, history=None, **fit_params):
        """personal и items должны быть получены из snapshot с тем же cutoff."""
        self._fitted = False
        self._personal = personal
        self._items = items
        self._fit(self._events_before(cutoff, history), **fit_params)
        self._fitted = True
        return self

    @abstractmethod
    def _fit(self, events):
        """Подготовить модель на истории строго до отсечения."""

    @abstractmethod
    def _score(self, group, queries, limit):
        """Вернуть тройки (q, item_id, score) для одной микрокатегории и региона."""

    def predict(self, queries, *, progress=None):
        batches = list(self.predict_batches(queries, progress=progress))
        if not batches:
            return pd.DataFrame(
                columns=[
                    "q",
                    "item_id",
                    "pos",
                    "score",
                    *self.extra_scores,
                    "views",
                    "fav",
                    "hours",
                    "pop",
                    "messages",
                    "local_match",
                ]
            )
        return pd.concat(batches, ignore_index=True).sort_values(["q", "pos"], ignore_index=True)

    def predict_batches(self, queries, batch_size=15_000, *, yield_empty=False, progress=None):
        if not self._fitted:
            raise RuntimeError("Сначала вызовите fit().")
        if batch_size < 1:
            raise ValueError("Размер пакета должен быть положительным.")

        # Запрашиваем запас на anchor и предыдущие контакты. Просмотры разрешены.
        contacts = self._personal.filter("contacted").group_by("user_id").len(name="contacts")
        queries = queries.join(contacts, on="user_id", how="left").sort([*GROUP, "q"])
        schema = {
            "q": queries.schema["q"],
            "item_id": self._items.schema["item_id"],
            "score": pl.Float64,
            **self.extra_scores,
        }
        for batch in queries.iter_slices(batch_size):
            scores = []
            for group, part in batch.partition_by(GROUP, as_dict=True).items():
                limit = self.k + 1 + (part["contacts"].max() or 0)
                scores.extend(self._score(group, part, limit))
                if progress is not None:
                    progress(part.height)
            if not scores and not yield_empty:
                continue
            pairs = pl.DataFrame(scores, schema=schema, orient="row")
            rows = self._features(batch, pairs)
            if rows.height or yield_empty:
                yield pd.DataFrame({col.name: col.to_numpy() for col in rows})

    def _features(self, queries, pairs):
        # Повторно проверяем принадлежность к группе при присоединении признаков.
        return (
            pairs.join(queries, on="q")
            .filter(pl.col("item_id") != pl.col("anchor"))
            .join(self._items, on=[*GROUP, "item_id"])
            .join(self._personal, on=PAIR, how="left")
            .filter(~pl.col("contacted").fill_null(False))
            .select(
                "q",
                "item_id",
                "score",
                *self.extra_scores,
                "pop",
                "messages",
                pl.col("views", "fav").fill_null(0),
                pl.col("hours").fill_null(1000.0),
                local_match=(pl.col("location_id") == pl.col("loc"))
                .fill_null(False)
                .cast(pl.Int32),
            )
            .sort(["q", "score", "item_id"], descending=[False, True, False])
            .with_columns(pos=pl.col("q").cum_count().over("q").cast(pl.Int32))
            .filter(pl.col("pos") <= self.k)
        )
