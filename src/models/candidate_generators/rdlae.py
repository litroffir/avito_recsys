"""RDLAE (arXiv:2305.12922) с Randomized Clustered Nyström (arXiv:1612.06470)."""

import hashlib
import json
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
import psutil
from scipy import linalg, sparse

from src.data import GROUP, PAIR

from .base import HistoryGenerator

LOG = logging.getLogger(__name__)


@contextmanager
def _stage(name):
    start = perf_counter()
    LOG.info("RDLAE | %s", name)
    yield
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", None)
    if sys.platform == "linux":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    LOG.info(
        "RDLAE | %s | %.1f с | RSS %.2f ГиБ%s",
        name, perf_counter() - start, memory.rss / 2**30,
        f" | пик процесса {peak / 2**30:.2f} ГиБ" if peak else "",
    )


def _blocks(n, size):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def _binary_history(events, dtype):
    pairs = events.select(PAIR).unique().collect(engine="streaming")
    if pairs.is_empty():
        raise ValueError("Нет взаимодействий до cutoff.")
    rows, users = pd.factorize(pairs["user_id"].to_numpy(), sort=True)
    cols, items = pd.factorize(pairs["item_id"].to_numpy(), sort=True)
    x = sparse.csr_matrix((np.ones(len(rows), dtype=dtype), (rows, cols)))
    return x, users, items


def _cluster(xt, m, dim, batch_size, seed):
    """Алгоритм 3. Проекция нужна только для поиска меток кластеров."""
    from sklearn.cluster import MiniBatchKMeans

    n, users = xt.shape
    if n == m:
        return np.arange(n, dtype=np.int32)
    with _stage("Случайная проекция"):
        rng = np.random.default_rng(seed)
        signs = rng.integers(0, 2, size=(users, dim), dtype=np.int8).astype(xt.dtype)
        signs *= 2
        signs -= 1
        signs /= np.sqrt(dim)
        sketch = np.empty((n, dim), dtype=xt.dtype)
        for block in _blocks(n, batch_size):
            sketch[block] = xt[block] @ signs
        del signs
    with _stage("MiniBatchKMeans"):
        km = MiniBatchKMeans(
            n_clusters=m,
            batch_size=max(m, batch_size),
            init="random",
            random_state=seed,
            n_init=1,
        )
        return km.fit_predict(sketch)


def _centroids(xt, labels):
    # Усредняем исходные векторы. Убираем пустые кластеры, если проекции совпали.
    _, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = sparse.csr_matrix((1.0 / counts[ids], (ids, np.arange(len(ids)))))
    return weights @ xt  # m × users, float64


def _tsqr(blocks):
    """Оставляем только R. Следующий блок дописывается под предыдущим R."""
    r = None
    for block in blocks:
        stacked = block if r is None else np.vstack((r, block))
        (upper,) = linalg.qr(stacked, mode="r", check_finite=False)
        r = upper[: stacked.shape[1]].copy()
        del upper, stacked
    return r


def _transform(xt, zt, rank, batch_size):
    """Алгоритм 2 без хранения Q. Возвращает T, для которого L = C @ T."""
    w = (zt @ zt.T).toarray()
    eigenvalues, vectors = linalg.eigh(w)
    keep = eigenvalues > eigenvalues[-1] * len(w) * np.finfo(float).eps
    basis = vectors[:, keep] / np.sqrt(eigenvalues[keep])
    if rank >= basis.shape[1]:
        return basis

    # C = QR, A = R W^(-1/2). Если A = U S Vᵀ, то C W^(-1/2) V_r = Q U_r S_r.
    # Экономим память ценой второго прохода по C. Вырожденный R не обращаем.
    z = zt.T.tocsr()
    blocks = _blocks(xt.shape[0], max(batch_size, 4 * len(w)))
    r = _tsqr((xt[b] @ z).toarray() for b in blocks)
    _, _, vt = linalg.svd(r @ basis, full_matrices=False)
    return np.ascontiguousarray(basis @ vt[:rank].T)


def _cache_path(root, x, users, items, params):
    # Индексы и порядок строк детерминированы. Все ненулевые значения равны 1.
    digest = hashlib.sha256(repr(("rdlae-v1", params, x.dtype.str)).encode())
    for array in (users, items, x.indptr, x.indices):
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(np.ascontiguousarray(array))
    path = Path(root) / digest.hexdigest()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cached(folder, name, compute):
    if folder is None:
        return compute()
    path = folder / name
    if not path.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            file = Path(tmp) / name
            np.save(file, compute(), allow_pickle=False)
            file.replace(path)
    else:
        LOG.info("RDLAE | Кеш %s", path)
    return np.load(path, mmap_mode="r")


def _nystrom(x, rank, m, dim, batch_size, seed, folder):
    if folder is not None and (folder / "L.npy").exists():
        LOG.info("RDLAE | Повторное использование L из %s", folder)
        return np.load(folder / "L.npy", mmap_mode="r")

    xt = x.T.tocsr()
    labels = _cached(folder, "labels.npy", lambda: _cluster(xt, m, dim, batch_size, seed))
    with _stage("Центроиды в пространстве покупателей"):
        zt = _centroids(xt, labels)
    with _stage("Блочное QR и усечение спектра"):
        transform = _cached(
            folder, "transform.npy", lambda: _transform(xt, zt, rank, batch_size)
        )
    with _stage("Построение L"):
        z = zt.T.tocsr()
        del zt
        shape = (xt.shape[0], transform.shape[1])

        def fill(out):
            for block in _blocks(len(out), batch_size):
                out[block] = (xt[block] @ z) @ transform

        if folder is None:
            result = np.empty(shape, dtype=x.dtype)
            fill(result)
            return result
        # Незаконченный файл никогда не попадёт в кеш при повторном fit.
        with TemporaryDirectory(dir=folder) as tmp:
            file = Path(tmp) / "L.npy"
            result = np.lib.format.open_memmap(file, "w+", dtype=x.dtype, shape=shape)
            try:
                fill(result)
                result.flush()
            finally:
                del result
            file.replace(folder / "L.npy")
        return np.load(folder / "L.npy", mmap_mode="r")


def _woodbury(low_rank, reg, xi, batch_size):
    """P = diag(1/reg) - FFᵀ. Решаем только систему размера rank × rank."""
    n, rank = low_rank.shape
    system = np.eye(rank)
    for block in _blocks(n, batch_size):
        rows = np.asarray(low_rank[block], dtype=np.float64)
        system += rows.T @ (rows / reg[block, None])
    chol = linalg.cholesky(system, lower=True)
    factors = np.empty_like(low_rank, subok=False)
    d = np.empty_like(reg)
    for block in _blocks(n, batch_size):
        scaled = low_rank[block] / reg[block, None]
        f = linalg.solve_triangular(chol, scaled.T, lower=True).T
        factors[block] = f
        diag = 1 / reg[block] - np.einsum("ij,ij->i", f, f)
        if np.any(diag <= 0):
            raise ArithmeticError("Неположительная диагональ P. Проверьте регуляризацию.")
        d[block] = np.maximum(reg[block], (1 - xi) / diag)
    return factors, d


def _top_indices(scores, limit):
    """При равных оценках берём меньшие ID. Вход уже упорядочен по ID."""
    if len(scores) <= limit:
        return np.arange(len(scores))
    threshold = np.partition(scores, -limit)[-limit]
    above = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)
    return np.concatenate((above, tied[: limit - len(above)]))


class RDLAE(HistoryGenerator):
    """Глобальный RDLAE. Каталог ограничивает выдачу только при инференсе."""

    def __init__(
        self,
        k=300,
        *,
        rank=512,
        n_landmarks=1024,
        projection_dim=256,
        lambda_=10.0,
        dropout=0.3,
        xi=0.2,
        mode="personal",
        batch_size=4096,
        random_state=42,
        dtype="float32",
        cache_dir=None,
    ):
        super().__init__(k)
        if not 1 <= rank <= n_landmarks or min(projection_dim, batch_size) < 1:
            raise ValueError("Нужны 1 <= rank <= n_landmarks и положительные размеры блоков.")
        if not (0 <= dropout < 1 and 0 <= xi <= 1 and 0 < lambda_ < np.inf):
            raise ValueError("Нужны lambda_ > 0, dropout в [0, 1) и xi в [0, 1].")
        if mode not in ("personal", "anchor"):
            raise ValueError("mode должен быть personal или anchor.")
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Поддерживаются только float32 и float64.")
        self.rank, self.n_landmarks, self.projection_dim = rank, n_landmarks, projection_dim
        self.lambda_, self.dropout, self.xi = lambda_, dropout, xi
        self.mode, self.batch_size = mode, batch_size
        self.random_state, self.cache_dir = random_state, cache_dir

    def _fit(self, events):
        # При повторном fit освобождаем большой F до построения нового L.
        self.factors = None
        with _stage("Бинарная история"):
            x, users, items = _binary_history(events, self.dtype)
        self._user_ids, self._item_ids = users, items
        self._history = x
        n = len(items)
        params = (
            min(self.rank, n), min(self.n_landmarks, n), self.projection_dim,
            self.batch_size, self.random_state,
        )
        folder = None
        if self.cache_dir is not None:
            folder = _cache_path(self.cache_dir, x, users, items, params)
        low_rank = _nystrom(x, *params, folder)
        with _stage("Woodbury и диагональные ограничения"):
            # Точная диагональ XᵀX для бинарной истории, включая снятые объявления.
            counts = np.bincount(x.indices, minlength=n)
            reg = self.lambda_ + self.dropout / (1 - self.dropout) * counts
            self.factors, d = _woodbury(low_rank, reg, self.xi, self.batch_size)
            self.lambda_diag = reg.astype(self.dtype)
            self.d = d.astype(self.dtype)
        del low_rank
        self._prepare_inference()

    def _prepare_inference(self):
        self._users = pd.Index(self._user_ids)
        self._known = pd.Index(self._item_ids)
        self._groups = {}
        for group, part in self._items.select(*GROUP, "item_id").group_by(GROUP):
            indices = self._known.get_indexer(part["item_id"].to_numpy())
            self._groups[group] = np.sort(indices[indices >= 0])

    def _score(self, group, queries, limit):
        candidates = self._groups.get(group)
        if candidates is None or not len(candidates):
            return
        if self.mode == "personal":
            rows = self._users.get_indexer(queries["user_id"].to_numpy())
        else:
            rows = self._known.get_indexer(queries["anchor"].to_numpy())
        valid = rows >= 0
        if not valid.any():
            return
        qids = queries["q"].to_numpy()[valid]
        rows = rows[valid]
        # Одна группа за раз. Ограничиваем буфер оценок примерно 64 МиБ.
        size = min(self.batch_size, max(1, (64 << 20) // (len(candidates) * self.dtype.itemsize)))
        target = self.factors[candidates]
        scale = self.d[candidates]
        for block in _blocks(len(rows), size):
            if self.mode == "personal":
                history = self._history[rows[block]]
                profiles = history @ self.factors
            else:
                profiles = self.factors[rows[block]]
            scores = profiles @ target.T
            scores *= scale
            if self.mode == "personal":
                # x(I - Λ⁻¹D) только для знакомых объявлений из нужной группы.
                # В режиме anchor единственная поправка относится к исключённой опоре.
                i, seen = history.nonzero()
                j = np.searchsorted(candidates, seen).clip(max=len(candidates) - 1)
                match = candidates[j] == seen
                ids = seen[match]
                scores[i[match], j[match]] += 1 - self.d[ids] / self.lambda_diag[ids]
            for q, values in zip(qids[block], scores):
                top = _top_indices(values, limit)
                for item, score in zip(self._item_ids[candidates[top]], values[top]):
                    yield int(q), int(item), float(score)

    def save(self, path):
        """Сохранить веса и данные среза для самостоятельного инференса."""
        if not self._fitted:
            raise RuntimeError("Сначала вызовите fit().")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        config = dict(
            k=self.k, rank=self.rank, n_landmarks=self.n_landmarks,
            projection_dim=self.projection_dim, lambda_=self.lambda_, dropout=self.dropout,
            xi=self.xi, mode=self.mode, batch_size=self.batch_size,
            random_state=self.random_state, dtype=self.dtype.name,
        )
        if isinstance(self.factors, np.memmap) and (path / "factors.npy").resolve() == Path(
            self.factors.filename
        ).resolve():
            raise ValueError("Для загруженной модели выберите другой каталог сохранения.")
        for name in ("factors", "lambda_diag", "d", "_user_ids", "_item_ids"):
            np.save(path / f"{name}.npy", getattr(self, name), allow_pickle=False)
        sparse.save_npz(path / "history.npz", self._history, compressed=False)
        self._items.write_parquet(path / "items.parquet")
        self._personal.write_parquet(path / "personal.parquet")
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Загрузить сохранённый срез. Большую матрицу F читаем через mmap."""
        path = Path(path)
        model = cls(**json.loads((path / "config.json").read_text(encoding="utf-8")))
        for name in ("factors", "lambda_diag", "d", "_user_ids", "_item_ids"):
            setattr(model, name, np.load(path / f"{name}.npy", mmap_mode="r"))
        model._history = sparse.load_npz(path / "history.npz")
        model._items = pl.read_parquet(path / "items.parquet")
        model._personal = pl.read_parquet(path / "personal.parquet")
        model._prepare_inference()
        model._fitted = True
        return model
