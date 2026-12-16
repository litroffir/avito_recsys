"""Классический SASRec из RecTools с опорным объявлением в конце последовательности."""

from copy import copy

import numpy as np
import pandas as pd
import polars as pl
from pytorch_lightning import Trainer

from src.data import GROUP
from src.metrics import RECALL_K
from src.training.callbacks import TrainingProgress, check_validation, training_callbacks

from .base import HistoryGenerator


def _device_params(device, epochs=None):
    # RecTools создаёт Trainer и при загрузке. Переопределяем устройство в обоих случаях.
    return {
        "recommend_torch_device": device,
        "get_trainer_func": Trainer,
        "get_trainer_func_kwargs": {
            "accelerator": device,
            "devices": 1,
            "max_epochs": epochs,
            "min_epochs": epochs,
            "logger": False,
            "enable_checkpointing": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
        },
    }


class SASRec(HistoryGenerator):
    def __init__(self, k=100, session_max_len=50, n_factors=64, epochs=5, device="cpu", **params):
        super().__init__(k)
        if session_max_len < 2:
            raise ValueError("Для SASRec нужны хотя бы две позиции.")
        self.session_max_len = session_max_len
        self.params = {
            "session_max_len": session_max_len,
            "n_factors": n_factors,
            "epochs": epochs,
            "n_heads": 2,
            "n_blocks": 2,
            "loss": "BCE",
            "n_negatives": 1,
            **_device_params(device, epochs),
            **params,
        }

    @staticmethod
    def _dataset(user_ids, item_ids, timestamps):
        from rectools.dataset import Dataset

        interactions = pd.DataFrame(
            {
                "user_id": user_ids,
                "item_id": item_ids,
                "datetime": pd.to_datetime(timestamps, unit="us"),
                "weight": np.float32(1),
            }
        )
        return Dataset.construct(interactions_df=interactions)

    def _fit(self, events, *, validation=None, truth=None, checkpoint_dir=None, report=None):
        check_validation(validation, truth)
        # Импортируем нейросетевую часть RecTools только при обучении SASRec.
        from rectools.models.nn.transformers.sasrec import SASRecModel

        log = events.sort(["user_id", "ts", "item_id"]).collect(engine="streaming")
        dataset = self._dataset(
            log["user_id"].to_numpy(), log["item_id"].to_numpy(), log["ts"].to_numpy()
        )
        self.model = SASRecModel(**self.params)
        # RecTools копирует Trainer перед fit. В конфиг чекпойнта callback не попадает.
        self.model._trainer.callbacks.append(TrainingProgress("SASRec"))
        if validation is None:
            self.model.fit(dataset)
            self._prepare_inference(log)
            return

        # RecTools разрешает recommend только после fit. Для оценки используем
        # отдельную обёртку над текущими весами с независимым лимитом выдачи.
        evaluator = None

        def predict_validation():
            nonlocal evaluator
            if evaluator is None:
                self._prepare_inference(log)
                evaluator = copy(self)
                evaluator.k = RECALL_K
                evaluator._fitted = True
            device = self.model.recommend_torch_device
            self.model.recommend_torch_device = str(self.model.lightning_model.device)
            self.model.is_fitted = True
            try:
                return evaluator.predict(validation)
            finally:
                self.model.is_fitted = False
                self.model.recommend_torch_device = device

        # RecTools 0.19 копирует шаблон Trainer при старте обучения. fit_partial
        # позволяет снять ограничение min_epochs=epochs у обычного fit.
        added = training_callbacks("Recall@200", predict_validation, truth, checkpoint_dir, report)
        callbacks = self.model._trainer.callbacks
        callbacks.extend(added)
        try:
            self.model.fit_partial(dataset, min_epochs=1, max_epochs=self.params["epochs"])
        finally:
            for callback in added:
                callbacks.remove(callback)

    @classmethod
    def load(cls, path, personal, items, *, cutoff, history=None, k=100, device="cpu"):
        """Загрузить свой чекпойнт RecTools и собрать сессии из прошлого среза."""
        import torch
        from rectools.models.nn.transformers.sasrec import SASRecModel

        # В карте RecTools есть и числовые ID, и специальные токены.
        with torch.serialization.safe_globals(
            [
                np._core.multiarray._reconstruct,
                np.ndarray,
                np.dtype,
                np.dtypes.Int64DType,
                np.dtypes.Int32DType,
                np.dtypes.ObjectDType,
            ]
        ):
            model = SASRecModel.load_from_checkpoint(
                path, map_location="cpu", model_params_update=_device_params(device)
            )
        generator = cls(k=k, session_max_len=model.session_max_len, device=device)
        generator.model = model
        generator._personal, generator._items = personal, items
        if history is None:
            history = pl.scan_parquet("data/history.parquet")
        log = (
            history.lazy()
            .filter(pl.col("event_time_offset_us") < cutoff)
            .select("user_id", "item_id", ts="event_time_offset_us")
            .join(personal.lazy().select("user_id"), on="user_id", how="semi")
            .sort(["user_id", "ts", "item_id"])
            .collect(engine="streaming")
        )
        generator._prepare_inference(log)
        generator._fitted = True
        return generator

    def _prepare_inference(self, log):
        # RecTools может исключить короткие последовательности при обучении.
        # Оставляем в выдаче только объявления с известными модели эмбеддингами.
        known = np.asarray(self.model.data_preparator.get_known_item_ids(), dtype=np.int64)
        known_ids = pl.DataFrame({"item_id": known}).cast({"item_id": log.schema["item_id"]})
        self._catalog = (
            self._items.select(*GROUP, "item_id")
            .join(known_ids, on="item_id", how="semi")
            .partition_by(GROUP, as_dict=True)
        )
        self._known = pd.Index(known)
        recent = (
            log.join(
                self._personal.select("user_id"), on="user_id", how="semi", maintain_order="left"
            )
            .join(known_ids, on="item_id", how="semi", maintain_order="left")
            .group_by("user_id")
            .agg(pl.col("item_id").tail(self.session_max_len))
        )
        self._sessions = dict(recent.iter_rows())

    def _score(self, group, queries, limit):
        if group not in self._catalog:
            return
        allowed = self._catalog[group]["item_id"].to_numpy()
        sessions = []
        for q, user, anchor in queries.select("q", "user_id", "anchor").iter_rows():
            items = self._sessions.get(user, [])
            if anchor in self._known and (not items or items[-1] != anchor):
                items = [*items, anchor][-self.session_max_len :]
            # q заменяет user_id, чтобы разные опоры одного покупателя не смешивались.
            sessions.extend((q, item, pos) for pos, item in enumerate(items))
        if not sessions:
            return

        # В классическом SASRec важен порядок событий. Для запроса используем
        # порядковые номера вместо времени, чтобы опора всегда была последней.
        q_ids, item_ids, positions = np.asarray(sessions, dtype=np.int64).T
        dataset = self._dataset(q_ids, item_ids, positions * 1_000_000)
        recs = self.model.recommend(
            users=np.unique(q_ids),
            dataset=dataset,
            k=min(limit, len(allowed)),
            items_to_recommend=allowed,
            filter_viewed=False,
            on_unsupported_targets="ignore",
        )
        yield from recs[["user_id", "item_id", "score"]].itertuples(index=False, name=None)
