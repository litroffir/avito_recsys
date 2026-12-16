"""Одна валидация за эпоху для Lightning, Optuna и чекпойнтов."""

import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from src import metrics


def check_validation(validation, truth):
    if (validation is None) != (truth is None):
        raise ValueError("Для ранней остановки передайте и validation, и truth.")
    if truth is not None and truth.empty:
        raise ValueError("Для валидации нужна непустая разметка truth.")


class NeuralEarlyStopping(EarlyStopping):
    """Считаем метрику по целым запросам, даже когда они разделены на батчи."""

    def __init__(self, metric, predict, truth, report):
        super().__init__(
            monitor="val_" + metric.lower(),
            mode="max",
            patience=2 if metric == "Recall@200" else 3,
            min_delta=0 if metric == "Recall@200" else 1e-4,
            check_on_train_epoch_end=True,
        )
        self.metric = metric
        self.predict = predict
        self.truth = truth
        self.report = report
        self.peak = float("-inf")
        self.best_weights = None

    @torch.no_grad()
    def on_train_epoch_end(self, trainer, pl_module):
        pl_module.eval()
        try:
            reco = metrics.recommendations(self.predict())
            evaluate = metrics.recall200 if self.metric == "Recall@200" else metrics.ndcg10
            score = evaluate(reco, self.truth)
        finally:
            pl_module.train()
        value = torch.tensor(score, device=pl_module.device, dtype=torch.float64)
        pl_module.log(self.monitor, value, on_step=False, on_epoch=True, logger=False)
        if self.report is not None:
            self.report(trainer.current_epoch, score)
        super().on_train_epoch_end(trainer, pl_module)
        # min_delta влияет только на patience. Возвращаем абсолютный максимум.
        if score > self.peak:
            self.peak = score
            self.best_weights = {
                k: v.to("cpu", copy=True) for k, v in pl_module.state_dict().items()
            }

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["validation_metrics"] = {
            self.metric: trainer.callback_metrics[self.monitor].item()
        }

    def on_train_end(self, trainer, pl_module):
        if self.best_weights is not None:
            pl_module.load_state_dict(self.best_weights)
        self.best_weights = self.predict = self.truth = self.report = None


def training_callbacks(metric, predict, truth, checkpoint_dir, report):
    stop = NeuralEarlyStopping(metric, predict, truth, report)
    if checkpoint_dir is None:
        return [stop]
    # Оба файла записываются до восстановления лучших весов в on_train_end.
    options = {
        "dirpath": checkpoint_dir,
        "auto_insert_metric_name": False,
        "save_on_train_epoch_end": True,
        "save_top_k": 1,
    }
    best = ModelCheckpoint(
        **options,
        monitor=stop.monitor,
        mode="max",
        filename="epoch={epoch}-" + metric + "={" + stop.monitor + ":.2f}",
    )
    last = ModelCheckpoint(**options, filename="epoch={epoch}-last_epoch")
    return [stop, best, last]
