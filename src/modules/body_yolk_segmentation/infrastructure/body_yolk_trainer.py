"""Training / validation loop with AMP, best-checkpoint selection, early stopping, LR scheduling and resume."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
from tqdm.auto import tqdm

from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (
    BodyYolkSegmentationError,
)
from src.modules.body_yolk_segmentation.domain.entities.early_stopping_state import EarlyStoppingState
from src.modules.body_yolk_segmentation.infrastructure.checkpoint_manager import CheckpointManager
from src.modules.body_yolk_segmentation.infrastructure.segmentation_metrics_calculator import (
    SegmentationMetricsCalculator,
)


class BodyYolkTrainer:
    """Owns model, loss, optimiser and AMP scaler for one run.

    Only the training and validation loaders are ever passed in: the test split
    has no role in training, checkpoint selection or early stopping.

    ``scheduler`` (optional) must be a ``ReduceLROnPlateau`` in mode ``max``: it is
    stepped once per epoch with the validation foreground Dice (the selection
    metric), and its state is part of ``latest.pt`` so a resumed run continues
    with the same learning rate and plateau counters. Without a scheduler the
    behaviour (and the checkpoint layout) is that of the original training run.
    """

    def __init__(self, model: torch.nn.Module, loss_fn: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 config: TrainingConfig, device: torch.device,
                 scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None) -> None:
        self.model, self.loss_fn, self.optimizer = model.to(device), loss_fn, optimizer
        self.config, self.device, self.scheduler = config, device, scheduler
        self.amp = bool(config.use_amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.metrics = SegmentationMetricsCalculator(config.pad_divisor)

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp)

    def _batch(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        x = batch["image"].to(self.device, non_blocking=True)
        y = batch["label"].to(self.device, non_blocking=True)
        return x, y

    def train_step(self, batch: dict) -> float:
        self.model.train()
        x, y = self._batch(batch)
        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            logits = self.model(x)
        loss = self.loss_fn(logits.float(), y)
        if not torch.isfinite(loss):
            raise BodyYolkSegmentationError(f"non-finite training loss: {loss.item()}")
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return float(loss.detach())

    def train_one_epoch(self, loader, desc: str = "train") -> Dict[str, float]:
        losses, n = 0.0, 0
        bar = tqdm(loader, desc=desc, leave=False)
        for batch in bar:
            bs = batch["image"].shape[0]
            losses += self.train_step(batch) * bs
            n += bs
            bar.set_postfix(loss=f"{losses / n:.4f}")
        return {"train_loss": losses / max(n, 1), "train_images": float(n)}

    @torch.no_grad()
    def evaluate(self, loader, desc: str = "val", prefix: str = "val_") -> Tuple[Dict[str, float], List[dict]]:
        self.model.eval()
        losses, n, rows = 0.0, 0, []
        for batch in tqdm(loader, desc=desc, leave=False):
            x, y = self._batch(batch)
            with self._autocast():
                logits = self.model(x)
            logits = logits.float()
            bs = x.shape[0]
            losses += float(self.loss_fn(logits, y)) * bs
            n += bs
            pred = logits.argmax(dim=1)
            rows += self.metrics.per_image(pred, y[:, 0].long(), batch["height"].tolist(),
                                           batch["width"].tolist(), list(batch["stem"]))
        summary = self.metrics.summarize(rows, prefix=prefix)
        summary[f"{prefix}loss"] = losses / max(n, 1)
        return summary, rows

    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self, epoch: int, early: EarlyStoppingState, history: List[dict], extra: dict) -> dict:
        state = {"epoch": epoch, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scaler": self.scaler.state_dict(), "early_stopping": early.to_dict(), "history": history,
                 "config": self.config.to_dict(), "config_fingerprint": self.config.fingerprint(),
                 "rng": CheckpointManager.capture_rng_state(), **extra}
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict) -> Tuple[int, EarlyStoppingState, List[dict]]:
        if state["config_fingerprint"] != self.config.fingerprint():
            raise BodyYolkSegmentationError("checkpoint was created with a different TrainingConfig; "
                                            "use a new RUN_ID instead of resuming")
        has_sched = state.get("scheduler") is not None
        if has_sched != (self.scheduler is not None):
            raise BodyYolkSegmentationError("checkpoint and trainer disagree on the LR scheduler "
                                            f"(checkpoint: {has_sched}, trainer: {self.scheduler is not None})")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        CheckpointManager.restore_rng_state(state["rng"])
        return int(state["epoch"]), EarlyStoppingState.from_dict(state["early_stopping"]), list(state["history"])

    def fit(self, train_loader, val_loader, checkpoints: CheckpointManager, *, start_epoch: int = 0,
            early: Optional[EarlyStoppingState] = None, history: Optional[List[dict]] = None,
            extra: Optional[dict] = None, on_epoch_start: Optional[Callable[[int], None]] = None,
            on_epoch_end: Optional[Callable[[dict, List[dict], bool, List[dict]], None]] = None) -> List[dict]:
        """Train epochs ``start_epoch + 1 .. max_epochs``; ``extra`` is stored in both checkpoints.

        ``on_epoch_end(row, per_image_val_rows, improved, history)`` runs after both checkpoints are saved.
        """
        c, extra = self.config, dict(extra or {})
        early = early or EarlyStoppingState(c.early_stopping_patience, c.early_stopping_min_delta)
        history = list(history or [])
        if early.should_stop:
            return history
        for epoch in tqdm(range(start_epoch + 1, c.max_epochs + 1), desc="epochs", initial=start_epoch,
                          total=c.max_epochs):
            if on_epoch_start:
                on_epoch_start(epoch)
            t0 = time.time()
            row = {"epoch": epoch, **self.train_one_epoch(train_loader, desc=f"train {epoch}")}
            val, per_image = self.evaluate(val_loader, desc=f"val {epoch}")
            row.update(val)
            if math.isnan(row["val_fg_dice"]):
                raise BodyYolkSegmentationError(f"validation foreground Dice undefined at epoch {epoch}")
            improved = early.update(row["val_fg_dice"], epoch)
            row.update({"lr": self.current_lr(), "seconds": time.time() - t0,   # LR used in this epoch
                        "improved": improved, "best_val_fg_dice": early.best_value, "best_epoch": early.best_epoch})
            if self.scheduler is not None:
                self.scheduler.step(row["val_fg_dice"])
                row["lr_next"] = self.current_lr()
            history.append(row)
            if improved:
                checkpoints.save_best({"epoch": epoch, "model": self.model.state_dict(), "config": c.to_dict(),
                                       "config_fingerprint": c.fingerprint(), "val_metrics": val,
                                       "selection_metric": c.selection_metric, **extra})
            finished = early.should_stop or epoch == c.max_epochs
            stop_reason = "early_stopping" if early.should_stop else ("max_epochs" if finished else "")
            checkpoints.save_latest({**self.state_dict(epoch, early, history, extra),
                                     "finished": finished, "stop_reason": stop_reason})
            if on_epoch_end:
                on_epoch_end(row, per_image, improved, history)
            if early.should_stop:
                break
        return history
