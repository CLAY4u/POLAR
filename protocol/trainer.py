"""Unified Stage-2 trainer for the POLAR adaptation protocol.

Model selection and early stopping rely strictly on validation performance;
the test set is never inspected during training and is reserved for a single
final evaluation by :func:`protocol.runner.run_cell`.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from POLAR.engine.metrics import compute_metrics

from .objective import Stage2Objective
from .spec import ProtocolConfig
from .utils import to_plain


class ProtocolTrainer:
    def __init__(
        self,
        adapter,
        objective: Stage2Objective,
        train_loader,
        valid_loader,
        test_loader,
        device,
        cfg: ProtocolConfig,
        checkpoint_dir: str,
        metrics_fn: Optional[Callable] = None,
        logger=None,
    ):
        self.adapter = adapter.to(device)
        self.objective = objective.to(device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.device = device
        self.cfg = cfg

        t = cfg.train
        self.lr = float(t.lr)
        self.lr_head = float(t.lr_head)
        self.epochs = int(t.epochs)
        self.early_stop = int(t.early_stop)
        self.patience = int(t.patience)
        self.grad_clip = float(t.grad_clip)
        self.update_epochs = int(t.update_epochs)
        self.key_eval = t.key_eval
        self.freeze_backbone = bool(t.freeze_backbone)
        self.save_every_epoch = bool(t.save_every_epoch)

        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.metrics_fn = metrics_fn or compute_metrics
        self.logger = logger or (lambda msg: print(msg))

    # ------------------------------------------------------------------
    def _trainable_parameters(self):
        for p in self.adapter.parameters():
            p.requires_grad = True
        if self.freeze_backbone:
            self.logger(
                "WARNING: freeze_backbone=True freezes the whole backbone. "
                "In this framework it can make the graft a no-op; use only as an ablation."
            )
            for name, p in self.adapter.named_parameters():
                if name.startswith("backbone."):
                    p.requires_grad = False
        params = [p for p in self.adapter.parameters() if p.requires_grad]
        params += [p for p in self.objective.parameters() if p.requires_grad]
        return params

    def _optimizer(self):
        params = self._trainable_parameters()

        if self.lr_head:
            bert = [
                p
                for n, p in self.adapter.named_parameters()
                if p.requires_grad and "text_model" in n
            ]
            rest = [
                p
                for n, p in self.adapter.named_parameters()
                if p.requires_grad and "text_model" not in n
            ]
            rest += [p for p in self.objective.parameters() if p.requires_grad]
            groups = []
            if bert:
                groups.append({"params": bert, "lr": self.lr})
            if rest:
                groups.append({"params": rest, "lr": self.lr_head})
            return optim.Adam(groups) if groups else optim.Adam(params, lr=self.lr)
        groups = [{"params": params, "lr": self.lr}] if params else []
        return optim.Adam(groups) if groups else optim.Adam(params, lr=self.lr)

    # ------------------------------------------------------------------
    def _save(self, name: str):
        path = os.path.join(self.checkpoint_dir, name)
        torch.save(
            {
                "adapter": self.adapter.state_dict(),
                "objective": self.objective.state_dict(),
                "protocol": to_plain(self.cfg),
            },
            path,
        )
        return path

    def _load(self, name: str):
        path = os.path.join(self.checkpoint_dir, name)
        ckpt = torch.load(path, map_location=self.device)
        self.adapter.load_state_dict(ckpt["adapter"])
        if "objective" in ckpt:
            self.objective.load_state_dict(ckpt["objective"])
        return path

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, dataloader, mode: str = "VAL", use_objective: bool = False) -> dict:
        self.adapter.eval()
        self.objective.eval()
        preds, trues = [], []
        total_loss = 0.0
        n_batches = 0
        for batch in tqdm(dataloader, desc=mode, disable=True):
            view = self.adapter.forward_view(batch)
            labels = view.labels.reshape(-1, 1).float()
            pred = self.objective.predict(view) if use_objective else view.logits
            pred = pred.reshape(-1, 1).float()
            loss = nn.functional.l1_loss(pred, labels)
            total_loss += float(loss.item())
            n_batches += 1
            preds.append(pred.detach().cpu())
            trues.append(labels.detach().cpu())

        pred = torch.cat(preds).numpy()
        true = torch.cat(trues).numpy()
        results = self.metrics_fn(pred, true)
        results["Loss"] = round(total_loss / max(n_batches, 1), 6)
        return results

    # ------------------------------------------------------------------
    def train(self, return_epoch_results: bool = True) -> dict:
        self.objective.prepare(self.adapter, self.train_loader)
        optimizer = self._optimizer()
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=self.patience, verbose=False
        )

        min_or_max = "min" if self.key_eval in ("Loss", "MAE") else "max"
        best_valid = 1e8 if min_or_max == "min" else -1e8
        best_epoch = 0
        epoch_results = {"train": [], "valid": [], "test": [], "logs": []}

        for epoch in range(1, self.epochs + 1):
            self.adapter.train()
            self.objective.train()
            preds, trues = [], []
            total_loss = 0.0
            epoch_logs: dict = {}
            left_epochs = self.update_epochs

            with tqdm(self.train_loader, desc=f"Stage2 {epoch}", disable=True) as bar:
                for batch in bar:
                    if left_epochs == self.update_epochs:
                        optimizer.zero_grad()

                    view = self.adapter.forward_view(batch)
                    loss, logs = self.objective(view, epoch=epoch)
                    loss.backward()

                    if self.grad_clip is not None and self.grad_clip > 0:
                        grad_params = [
                            p
                            for group in optimizer.param_groups
                            for p in group["params"]
                            if p.requires_grad
                        ]
                        if grad_params:
                            nn.utils.clip_grad_value_(grad_params, self.grad_clip)

                    total_loss += float(loss.item())
                    preds.append(self.objective.predict(view).detach().cpu())
                    trues.append(view.labels.detach().reshape(-1, 1).cpu())
                    for key, value in logs.items():
                        epoch_logs[key] = epoch_logs.get(key, 0.0) + float(value)

                    left_epochs -= 1
                    if left_epochs == 0:
                        optimizer.step()
                        left_epochs = self.update_epochs
                if left_epochs != self.update_epochs:
                    optimizer.step()

            train_pred = torch.cat(preds).numpy()
            train_true = torch.cat(trues).numpy()
            train_results = self.metrics_fn(train_pred, train_true)
            train_results["Loss"] = total_loss / max(len(self.train_loader), 1)
            for key, value in epoch_logs.items():
                epoch_logs[key] = value / max(len(self.train_loader), 1)

            self.adapter.eval()
            self.objective.eval()
            self.objective.on_epoch_end(self.adapter, self.train_loader, epoch)

            val_results = self.evaluate(self.valid_loader, "VAL", use_objective=True)
            scheduler.step(val_results["Loss"])

            self.logger(
                f">> Epoch {epoch} | loss={train_results['Loss']:.4f} | "
                f"VAL MAE={val_results['MAE']:.4f} "
                f"{self.key_eval}={val_results[self.key_eval]:.4f}"
            )

            if self.save_every_epoch:
                self._save(f"epoch_{epoch}.pth")

            cur_valid = val_results[self.key_eval]
            better = (
                cur_valid <= best_valid - 1e-6
                if min_or_max == "min"
                else cur_valid >= best_valid + 1e-6
            )
            if better:
                best_valid, best_epoch = cur_valid, epoch
                self._save("best_valid.pth")

            if return_epoch_results:
                epoch_results["train"].append(train_results)
                epoch_results["valid"].append(val_results)
                epoch_results["logs"].append(epoch_logs)

            if epoch - best_epoch >= self.early_stop:
                self.logger(f"Early stop at epoch {epoch}.")
                break

        if os.path.isfile(os.path.join(self.checkpoint_dir, "best_valid.pth")):
            self._load("best_valid.pth")
            self._save("best.pth")
            self.logger(f"Reloaded best valid epoch {best_epoch}")

        return epoch_results
