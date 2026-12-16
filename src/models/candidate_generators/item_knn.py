"""Поиск соседей опорного объявления по общим покупателям."""

import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix

from src.data import GROUP, PAIR

from .base import HistoryGenerator


class ItemKNN(HistoryGenerator):
    """Косинусное сходство строк бинарной матрицы «объявление × покупатель»."""

    extra_scores = {"common_users": pl.Int32}

    def __init__(self, k=100, *, shrinkage=0.0):
        super().__init__(k)
        if shrinkage < 0:
            raise ValueError("shrinkage должен быть неотрицательным.")
        self.shrinkage = shrinkage

    def _fit(self, events):
        # Один покупатель даёт один голос независимо от числа просмотров.
        pairs = (
            events.select(PAIR)
            .unique()
            .join(self._items.lazy().select("item_id", *GROUP), on="item_id")
            .collect(engine="streaming")
        )
        self._groups = {}
        for group, part in pairs.group_by(GROUP):
            rows, item_ids = pd.factorize(part["item_id"].to_numpy(), sort=True)
            cols, _ = pd.factorize(part["user_id"].to_numpy())
            counts = np.bincount(rows).astype(np.float32)
            matrix = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)))
            self._groups[group] = pd.Index(item_ids), matrix, counts

    def _score(self, group, queries, limit):
        if group not in self._groups:
            return
        item_ids, matrix, counts = self._groups[group]
        anchors = queries["anchor"].unique().to_numpy()
        indices = item_ids.get_indexer(anchors)
        indices = indices[indices >= 0]
        if not len(indices):
            return

        # Считаем только запрошенные строки, без плотной матрицы всех пар.
        transpose = matrix.T.tocsr()
        neighbors = {}
        for start in range(0, len(indices), 128):
            block = indices[start : start + 128]
            similarities = matrix[block] @ transpose
            for i, index in enumerate(block):
                left, right = similarities.indptr[i : i + 2]
                ids = similarities.indices[left:right]
                common = similarities.data[left:right]
                scores = common / (np.sqrt(counts[index] * counts[ids]) + self.shrinkage)
                # При равенстве оценок выбираем меньший внешний item_id.
                order = np.lexsort((ids, -scores))[:limit]
                neighbors[item_ids[index]] = list(
                    zip(item_ids[ids[order]], scores[order], common[order])
                )

        for q, anchor in queries.select("q", "anchor").iter_rows():
            for item_id, score, common in neighbors.get(anchor, ()):
                yield q, int(item_id), float(score), int(common)
