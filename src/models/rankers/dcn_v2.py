"""DCN-V2 с параллельными ветвями Cross Network и MLP."""

import numpy as np
import torch
from pytorch_lightning import LightningModule, Trainer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.callbacks import TrainingProgress, check_validation, training_callbacks


class DCNV2(LightningModule):
    """Ранкер с бинарной целью — первый контакт с продавцом."""

    FEATURES = ("views", "fav", "hours", "pop", "messages", "local_match")

    def __init__(self, hidden_dims=(64, 32), cross_layers=3, dropout=0.1, *, features=None):
        super().__init__()
        self.save_hyperparameters()
        self.FEATURES = tuple(features or self.FEATURES)
        if cross_layers < 1:
            raise ValueError("Нужен хотя бы один слой Cross Network.")
        width = len(self.FEATURES)
        self.cross = nn.ModuleList(nn.Linear(width, width) for _ in range(cross_layers))
        layers = []
        previous = width
        for size in hidden_dims:
            layers.extend([nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)])
            previous = size
        self.deep = nn.Sequential(*layers)
        self.head = nn.Linear(width + previous, 1)
        # Буферы попадут в state_dict вместе с весами модели.
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("fitted", torch.tensor(False))

    def forward(self, x):
        """Вернуть логиты. Для сортировки кандидатов сигмоида не нужна."""
        x0 = (self._transform(x) - self.mean) / self.scale
        crossed = x0
        for layer in self.cross:
            # В DCN-V2 каждый слой умножает результат преобразования на исходный x0.
            crossed = crossed + x0 * layer(crossed)
        return self.head(torch.cat([crossed, self.deep(x0)], dim=-1)).squeeze(-1)

    @staticmethod
    def _transform(x):
        # У SASRec возможны оценки меньше -1.
        return torch.sign(x) * torch.log1p(x.abs())

    def _features(self, rows):
        values = rows[list(self.FEATURES)].to_numpy(dtype=np.float32, copy=True)
        return torch.from_numpy(values)

    def training_step(self, batch, batch_idx):
        features, labels = batch
        return nn.functional.binary_cross_entropy_with_logits(
            self(features), labels, pos_weight=labels.new_tensor(self.pos_weight)
        )

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["state_dict"]["fitted"] = torch.tensor(True)
        checkpoint["training_params"] = {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "pos_weight": self.pos_weight,
            "batch_size": self.batch_size,
        }

    def on_load_checkpoint(self, checkpoint):
        params = checkpoint["training_params"]
        self.lr, self.weight_decay = params["lr"], params["weight_decay"]
        self.pos_weight, self.batch_size = params["pos_weight"], params["batch_size"]

    def fit(
        self,
        rows,
        *,
        validation=None,
        truth=None,
        epochs=5,
        batch_size=1024,
        lr=1e-3,
        weight_decay=0.01,
        pos_weight=1.0,
        checkpoint_dir=None,
        report=None,
        device="cpu",
    ):
        """Обучить на train, при наличии валидации вернуть лучшие веса по NDCG@10."""
        check_validation(validation, truth)
        if rows.empty or epochs < 1 or batch_size < 1:
            raise ValueError("Нужны обучающие примеры и положительные epochs и batch_size.")
        x = self._features(rows)
        y = torch.from_numpy(rows["y"].to_numpy(dtype=np.float32, copy=True))
        self.fitted.fill_(False)
        # Оценки нормализации фиксируем по train и переиспользуем при инференсе.
        logged = self._transform(x)
        self.mean.copy_(logged.mean(dim=0))
        std = logged.std(dim=0, unbiased=False)
        self.scale.copy_(torch.where(std > 1e-6, std, 1.0))

        batches = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
        self.lr, self.weight_decay = lr, weight_decay
        self.pos_weight, self.batch_size = pos_weight, batch_size
        callbacks = []
        if validation is not None:
            callbacks = training_callbacks(
                "NDCG@10",
                lambda: self._rank(validation, 10, batch_size),
                truth,
                checkpoint_dir,
                report,
            )
        callbacks.append(TrainingProgress("DCN-V2"))
        trainer = Trainer(
            accelerator=device,
            max_epochs=epochs,
            callbacks=callbacks,
            devices=1,
            logger=False,
            enable_checkpointing=validation is not None and checkpoint_dir is not None,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(self, train_dataloaders=batches)

        self.fitted.fill_(True)
        self.eval()
        return self

    @torch.inference_mode()
    def predict(self, candidates, k=10, *, batch_size=4096):
        """Вернуть до k объявлений для каждого запроса в формате q, item_id, pos."""
        if not self.fitted.item():
            raise RuntimeError("Перед прогнозом обучите DCNV2 или загрузите state_dict.")
        if k < 1 or batch_size < 1:
            raise ValueError("k и размер пакета должны быть положительными.")
        self.eval()
        return self._rank(candidates, k, batch_size)

    def _rank(self, candidates, k, batch_size):
        if candidates.empty:
            return candidates[["q", "item_id", "pos"]].copy()

        scores = []
        for batch in self._features(candidates).split(batch_size):
            scores.append(self(batch.to(self.mean.device)).cpu())
        ranked = candidates[["q", "item_id"]].assign(score=torch.cat(scores).numpy())
        ranked = ranked.sort_values("score", ascending=False, kind="stable")
        ranked["pos"] = ranked.groupby("q", sort=False).cumcount() + 1
        return ranked.loc[ranked["pos"] <= k, ["q", "item_id", "pos"]]
