"""Model-agnostic Stage-2 trainer for POLAR.

* all backbone parameters are trainable by default;
* the optional ``freeze_backbone`` ablation keeps only the plugin / auxiliary
  heads trainable;
* NFSC is refreshed once per epoch in eval mode with ``torch.no_grad``;
* model selection and early stopping rely strictly on validation performance
  (``MAE`` by default); the test set is never used during training.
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

from .metrics import compute_metrics


class Stage2Trainer:
    def __init__(
        self,
        adapter,
        plugin,
        train_loader,
        valid_loader,
        test_loader,
        device,
        lr: float = 5e-5,
        epochs: int = 100,
        early_stop: int = 10,
        patience: int = 8,
        grad_clip: float = 1.0,
        update_epochs: int = 1,
        key_eval: str = "MAE",
        checkpoint_dir: str = "./pt_stage2",
        freeze_backbone: bool = False,
        lr_head: float = 0.0,
        metrics_fn: Optional[Callable] = None,
        logger=None,
    ):
        self.adapter = adapter.to(device)
        self.plugin = plugin.to(device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.device = device
        self.lr = lr
        # 0.0 keeps the historical single-lr behaviour exactly.
        self.lr_head = lr_head
        self.epochs = epochs
        self.early_stop = early_stop
        self.patience = patience
        self.grad_clip = grad_clip
        self.update_epochs = update_epochs
        self.key_eval = key_eval
        self.checkpoint_dir = checkpoint_dir
        self.freeze_backbone = freeze_backbone
        self.metrics_fn = metrics_fn or compute_metrics
        self.logger = logger or (lambda msg: print(msg))

        os.makedirs(checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def _trainable_parameters(self):
        params = []
        # Regularizer relaxation: unfreeze all backbone parameters.
        for p in self.adapter.parameters():
            p.requires_grad = True
        if self.freeze_backbone:
            for name, p in self.adapter.named_parameters():
                if name.startswith("backbone."):
                    p.requires_grad = False
        params.extend([p for p in self.adapter.parameters() if p.requires_grad])
        params.extend([p for p in self.plugin.parameters() if p.requires_grad])
        return params

    def _checkpoint_path(self, epoch: int) -> str:
        return os.path.join(self.checkpoint_dir, f"epoch_{epoch}.pth")

    def _save(self, epoch: int, name: Optional[str] = None):
        path = self._checkpoint_path(epoch) if name is None else os.path.join(self.checkpoint_dir, name)
        torch.save(
            {"adapter": self.adapter.state_dict(), "plugin": self.plugin.state_dict(), "epoch": epoch},
            path,
        )
        return path

    def _load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.adapter.load_state_dict(ckpt["adapter"])
        if "plugin" in ckpt:
            self.plugin.load_state_dict(ckpt["plugin"])

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, dataloader, mode: str = "VAL") -> dict:
        self.adapter.eval()
        self.plugin.eval()
        preds, trues = [], []
        total_loss = 0.0
        n_batches = 0
        for batch in tqdm(dataloader, desc=mode, disable=True):
            view = self.adapter.forward_view(batch)
            labels = view.labels.reshape(-1, 1).float()
            loss = nn.functional.l1_loss(view.logits.reshape(-1, 1), labels)
            total_loss += float(loss.item())
            n_batches += 1
            preds.append(view.logits.detach().cpu())
            trues.append(labels.detach().cpu())

        pred = torch.cat(preds).numpy()
        true = torch.cat(trues).numpy()
        results = self.metrics_fn(pred, true)
        results["Loss"] = round(total_loss / max(n_batches, 1), 6)
        return results

    # ------------------------------------------------------------------
    def train(self, return_epoch_results: bool = False):
        params = self._trainable_parameters()
        if self.lr_head:
            bert = [p for n, p in self.adapter.named_parameters()
                    if p.requires_grad and "text_model" in n]
            rest = [p for n, p in self.adapter.named_parameters()
                    if p.requires_grad and "text_model" not in n]
            rest += [p for p in self.plugin.parameters() if p.requires_grad]
            optimizer = optim.Adam([
                {"params": bert, "lr": self.lr},
                {"params": rest, "lr": self.lr_head},
            ])
        else:
            optimizer = optim.Adam(params, lr=self.lr)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=self.patience, verbose=False
        )

        min_or_max = "min" if self.key_eval in ("Loss", "MAE") else "max"
        best_valid = 1e8 if min_or_max == "min" else -1e8
        best_epoch = 0
        epoch_results = {"train": [], "valid": [], "test": []}

        for epoch in range(1, self.epochs + 1):
            self.adapter.train()
            self.plugin.train()
            preds, trues = [], []
            total_loss = 0.0
            left_epochs = self.update_epochs

            with tqdm(self.train_loader, desc=f"Stage2 {epoch}", disable=True) as bar:
                for batch in bar:
                    if left_epochs == self.update_epochs:
                        optimizer.zero_grad()

                    view = self.adapter.forward_view(batch)
                    loss, logs = self.plugin.loss(view, epoch=epoch)
                    loss.backward()

                    if self.grad_clip is not None and self.grad_clip > 0:
                        nn.utils.clip_grad_value_(
                            [p for p in params if p.requires_grad], self.grad_clip
                        )

                    total_loss += float(loss.item())
                    preds.append(view.logits.detach().cpu())
                    trues.append(view.labels.detach().reshape(-1, 1).cpu())

                    left_epochs -= 1
                    if left_epochs == 0:
                        optimizer.step()
                        left_epochs = self.update_epochs
                if left_epochs != self.update_epochs:
                    optimizer.step()

            # ---- NFSC refresh (end of epoch, eval mode, no grad) ----
            if (
                self.plugin.cfg.sgomr_enabled
                and epoch >= self.plugin.cfg.sgomr_warmup_epochs
                and len(self.plugin.mbp) > 0
            ):
                self.adapter.eval()
                counts = self.plugin.refresh(self.adapter, self.train_loader, epoch)
                self.logger(f"   NFSC refreshed @epoch {epoch}: {counts}")

            train_pred = torch.cat(preds).numpy()
            train_true = torch.cat(trues).numpy()
            train_results = self.metrics_fn(train_pred, train_true)
            train_results["Loss"] = total_loss / max(len(self.train_loader), 1)

            val_results = self.evaluate(self.valid_loader, "VAL")
            scheduler.step(val_results["Loss"])

            self.logger(
                f">> Stage2 Epoch {epoch} | loss={train_results['Loss']:.4f} | "
                f"VAL MAE={val_results['MAE']:.4f} Corr={val_results['Corr']:.4f} "
                f"Acc-7={val_results['Acc-7']:.4f} "
                f"{self.key_eval}={val_results[self.key_eval]:.4f}"
            )

            self._save(epoch)

            cur_valid = val_results[self.key_eval]
            better = (
                cur_valid <= best_valid - 1e-6
                if min_or_max == "min"
                else cur_valid >= best_valid + 1e-6
            )
            if better:
                best_valid, best_epoch = cur_valid, epoch
                self._save(epoch, "best.pth")

            if return_epoch_results:
                epoch_results["train"].append(train_results)
                epoch_results["valid"].append(val_results)

            if epoch - best_epoch >= self.early_stop:
                self.logger(f"Early stop at epoch {epoch}.")
                break

        # Restore the validation-selected checkpoint (Algorithm 1, step 5).
        src = self._checkpoint_path(best_epoch)
        if best_epoch > 0 and os.path.isfile(src):
            self._load(src)
            self.logger(f"Reloaded best valid epoch {best_epoch}")

        return epoch_results if return_epoch_results else None
