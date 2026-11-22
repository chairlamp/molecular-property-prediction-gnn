"""GNN training loop with validation-only model selection (Section 3E)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from . import config
from .batching import make_loader
from .config import GNN, GNNConfig
from .evaluate import EvalResult, binary_metrics, select_threshold
from .model import MolecularGNN
from .splits import Split


@dataclass
class History:
    """Per-epoch curves, for the diagnostic plots."""

    epoch: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_roc_auc: list[float] = field(default_factory=list)

    def append(self, epoch: int, train_loss: float, val_loss: float, val_roc_auc: float) -> None:
        self.epoch.append(epoch)
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.val_roc_auc.append(val_roc_auc)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "epoch": self.epoch,
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
                "val_roc_auc": self.val_roc_auc,
            }
        )


@dataclass
class GNNRun:
    """One trained model: its history, frozen threshold and single test score."""

    split_name: str
    seed: int
    threshold: float
    best_epoch: int
    n_parameters: int
    history: History
    val_metrics: dict[str, float]
    test_result: EvalResult
    # Training-set probabilities, aligned with `split.train`, so the error
    # analysis can report the model's view of a nearest training neighbour.
    train_probabilities: np.ndarray = field(default_factory=lambda: np.empty(0))
    settings: dict = field(default_factory=dict)


def _positive_weight(labels: np.ndarray) -> float:
    """n_negative / n_positive, estimated on training labels only.

    BBBP leans positive, so this weight is below 1: it damps the majority class
    instead of letting the model win on the prior alone.
    """
    n_positive = float((labels == 1).sum())
    n_negative = float((labels == 0).sum())
    if n_positive == 0:
        return 1.0
    return n_negative / n_positive


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, probabilities) for every molecule in the loader."""
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(batch.y.view(-1).detach().cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


@torch.no_grad()
def _mean_loss(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        loss = criterion(logits, batch.y.view(-1))
        total += float(loss.item()) * int(batch.num_graphs)
        n += int(batch.num_graphs)
    return total / max(n, 1)


def train_gnn(
    graphs: list[Data],
    table: pd.DataFrame,
    split: Split,
    seed: int,
    cfg: GNNConfig = GNN,
    device: torch.device | None = None,
    verbose: bool = True,
) -> GNNRun:
    """Train one model, select on validation, evaluate the test subset once.

    Model selection, early stopping and threshold selection all read validation
    data only. The test subset is touched exactly once, at the end, with the
    best checkpoint restored.
    """
    config.seed_everything(seed)
    device = device if device is not None else config.device()

    labels = table["label"].to_numpy()
    generator = torch.Generator().manual_seed(seed)

    train_loader = make_loader(
        graphs, split.train, cfg.batch_size, shuffle=True, generator=generator
    )
    train_eval_loader = make_loader(graphs, split.train, cfg.batch_size)
    val_loader = make_loader(graphs, split.val, cfg.batch_size)
    test_loader = make_loader(graphs, split.test, cfg.batch_size)

    model = MolecularGNN(cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    pos_weight = _positive_weight(labels[split.train])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    history = History()
    best_auc, best_epoch = -np.inf, 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running, n_seen = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * int(batch.num_graphs)
            n_seen += int(batch.num_graphs)

        train_loss = running / max(n_seen, 1)
        val_loss = _mean_loss(model, val_loader, criterion, device)
        y_val, p_val = predict(model, val_loader, device)
        val_auc = binary_metrics(y_val, p_val, 0.5)["roc_auc"]
        history.append(epoch, train_loss, val_loss, val_auc)

        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"  [{split.name} seed {seed}] epoch {epoch:3d} "
                f"train {train_loss:.4f} | val {val_loss:.4f} | val AUC {val_auc:.4f}"
            )

        if epochs_without_improvement >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    model.load_state_dict(best_state)

    # Threshold chosen on validation with the selected checkpoint, then frozen.
    y_val, p_val = predict(model, val_loader, device)
    threshold = select_threshold(y_val, p_val)
    val_metrics = binary_metrics(y_val, p_val, threshold)

    # Single, final test evaluation.
    y_test, p_test = predict(model, test_loader, device)
    test_result = EvalResult(
        model="GNN (GINEConv)",
        split=split.name,
        subset="test",
        threshold=threshold,
        y_true=y_test,
        y_prob=p_test,
        seed=seed,
    )

    y_train, p_train = predict(model, train_eval_loader, device)
    train_metrics = binary_metrics(y_train, p_train, threshold)

    return GNNRun(
        split_name=split.name,
        seed=seed,
        threshold=threshold,
        best_epoch=best_epoch,
        n_parameters=model.n_parameters,
        history=history,
        val_metrics=val_metrics,
        test_result=test_result,
        train_probabilities=p_train,
        settings={
            "loss": f"BCEWithLogitsLoss(pos_weight={pos_weight:.3f})",
            "optimizer": f"Adam(lr={cfg.learning_rate}, weight_decay={cfg.weight_decay})",
            "batch_size": cfg.batch_size,
            "max_epochs": cfg.max_epochs,
            "patience": cfg.patience,
            "hidden_dim": cfg.hidden_dim,
            "num_layers": cfg.num_layers,
            "dropout": cfg.dropout,
            "best_epoch": best_epoch,
            "best_val_roc_auc": round(float(best_auc), 4),
            "train_roc_auc_at_best": round(train_metrics["roc_auc"], 4),
            "decision_threshold": threshold,
            "seed": seed,
            "device": str(device),
        },
    )


def run_seeds(
    graphs: list[Data],
    table: pd.DataFrame,
    split: Split,
    seeds: tuple[int, ...] = config.GNN_SEEDS,
    cfg: GNNConfig = GNN,
    device: torch.device | None = None,
    verbose: bool = True,
) -> list[GNNRun]:
    """Repeat training across seeds to separate seed noise from split effect."""
    return [
        train_gnn(graphs, table, split, seed=seed, cfg=cfg, device=device, verbose=verbose)
        for seed in seeds
    ]


def settings_frame(runs: list[GNNRun]) -> pd.DataFrame:
    return pd.DataFrame([{"split": run.split_name, **run.settings} for run in runs])
