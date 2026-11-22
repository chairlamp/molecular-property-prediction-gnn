"""Single source of truth for paths, seeds and hyperparameters.

Every number that affects a result lives here so the report can quote it and a
reader can reproduce the run from one file.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "MoleculeNet"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

DATASET_NAME = "BBBP"

# The one fixed seed required by Section 3C. It drives the stratified random
# split, the baseline solver and GNN seed 0.
SEED = 42

# Section 3E asks for three reported seeds per split strategy.
GNN_SEEDS = (0, 1, 2)

# 70:15:15 train:validation:test.
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)


@dataclass(frozen=True)
class FingerprintConfig:
    """Morgan / ECFP settings for the non-neural baseline (Section 3D)."""

    radius: int = 2  # ECFP4: diameter = 2 * radius
    n_bits: int = 2048
    use_chirality: bool = False

    @property
    def name(self) -> str:
        return f"ECFP{2 * self.radius}-{self.n_bits}"


@dataclass(frozen=True)
class BaselineConfig:
    """Logistic-regression search space. Selection happens on validation only."""

    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    class_weights: tuple[str | None, ...] = (None, "balanced")
    max_iter: int = 5000
    solver: str = "liblinear"


@dataclass(frozen=True)
class GNNConfig:
    """Bond-aware message-passing model and its training schedule (Section 3E)."""

    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.3

    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 150
    patience: int = 25  # early stopping on validation ROC-AUC

    # Threshold grid searched on the validation subset.
    threshold_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(round(0.01 * i, 2) for i in range(5, 96))
    )


FINGERPRINT = FingerprintConfig()
BASELINE = BaselineConfig()
GNN = GNNConfig()

# Shared threshold grid so baseline and GNN are tuned identically.
THRESHOLD_GRID = GNN.threshold_grid


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and Torch, and make cuDNN deterministic."""
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device() -> "torch.device":  # noqa: F821 - torch imported lazily
    """Pick CUDA if present, otherwise CPU.

    Apple MPS is deliberately not used: BBBP molecules are small (median 23
    atoms), so each batch is a handful of tiny kernels and launch overhead
    dominates. Measured on this project, MPS ran ~36x slower than CPU, and a
    full six-run experiment takes only a few minutes on CPU.
    """
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def artifact_path(*parts: str) -> Path:
    """Path inside artifacts/, creating parent directories on demand."""
    path = ARTIFACT_ROOT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
