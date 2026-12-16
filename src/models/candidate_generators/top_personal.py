"""Персональные кандидаты с добором популярных объявлений своей группы."""

import pandas as pd
import polars as pl

from src.data import GROUP, USER_GROUP


class TopPersonal:
    """Хранит статистику одного временного среза и формирует топ-k для каждого запроса."""

    def __init__(self, k=100, *, message_weight=0.0):
        if k < 1:
            raise ValueError("k должно быть положительным.")
        self.k = k
        self.message_weight = message_weight
        self._history = None
        self._popular = None

    def fit(self, personal, items):
        """Подготовить историю покупателей и топы по микрокатегории и региону."""
        # Запас на исключение опорного объявления и пересечения с историей.
        self._popular = (
            items.with_columns(priority=pl.col("pop") + self.message_weight * pl.col("messages"))
            .sort(["priority", "item_id"], descending=[True, False])
            .group_by(GROUP)
            .head(self.k + 20)
        )
        self._history = personal.join(items, on="item_id")
        return self

    def predict(self, queries, *, add_popular=True):
        """Собрать выдачу целиком для обучения или валидации."""
        batches = list(self.predict_batches(queries, add_popular=add_popular))
        if not batches:
            return pd.DataFrame(
                columns=[
                    "q",
                    "item_id",
                    "views",
                    "fav",
                    "hours",
                    "pop",
                    "messages",
                    "local_match",
                    "pos",
                ]
            )
        return pd.concat(batches, ignore_index=True)

    def predict_batches(self, queries, batch_size=15_000, *, add_popular=True):
        """Выдавать кандидатов пакетами, чтобы не хранить все пары тестовой выборки."""
        if self._history is None:
            raise RuntimeError("Перед прогнозом вызовите TopPersonal.fit().")
        if batch_size < 1:
            raise ValueError("Размер пакета должен быть положительным.")

        queries = queries.sort("q")
        history = (
            self._history.join(queries.select("q", "anchor", "loc", *USER_GROUP), on=USER_GROUP)
            .filter(pl.col("item_id") != pl.col("anchor"))
            .sort("q")
        )
        for batch in queries.iter_slices(batch_size):
            # В отсортированной истории находим диапазон пакета без полного сканирования.
            bounds = pl.Series([batch["q"].min(), batch["q"].max() + 1], dtype=history["q"].dtype)
            start, stop = history["q"].search_sorted(bounds)
            rows = self._predict_batch(batch, history.slice(start, stop - start), add_popular)
            yield pd.DataFrame({col.name: col.to_numpy() for col in rows})

    def _predict_batch(self, batch, seen, add_popular):
        columns = ["q", "item_id", "views", "fav", "hours", "pop", "messages", "location_id", "loc"]
        candidates = seen.filter(~pl.col("contacted")).select(columns)
        if add_popular:
            # Из добора исключаем всю историю, включая уже отфильтрованные контакты.
            # 1000 часов для новых пар больше доступного окна истории (28 дней).
            fill = (
                batch.join(self._popular, on=GROUP)
                .filter(pl.col("item_id") != pl.col("anchor"))
                .join(seen, on=["q", "item_id"], how="anti")
                .with_columns(views=pl.lit(0), fav=pl.lit(0), hours=pl.lit(1000.0))
                .select(columns)
            )
            candidates = pl.concat([candidates, fill], how="vertical_relaxed")

        return (
            candidates.with_columns(
                priority=pl.col("pop") + self.message_weight * pl.col("messages"),
                local_match=(pl.col("location_id") == pl.col("loc")).fill_null(False).cast(pl.Int32)
            )
            .drop("location_id", "loc")
            .sort(
                ["q", "fav", "views", "hours", "priority", "item_id"],
                descending=[False, True, True, False, True, False],
            )
            .drop("priority")
            .with_columns(pos=pl.col("q").cum_count().over("q").cast(pl.Int32))
            .filter(pl.col("pos") <= self.k)
        )
