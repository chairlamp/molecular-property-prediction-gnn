"""Metrics, threshold selection and the comparison table (Section 3F)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .config import THRESHOLD_GRID

METRIC_COLUMNS = ["roc_auc", "pr_auc", "accuracy", "sensitivity", "specificity", "f1"]


@dataclass
class EvalResult:
    """One frozen evaluation: predictions plus the metrics computed from them."""

    model: str
    split: str
    subset: str
    threshold: float
    y_true: np.ndarray
    y_prob: np.ndarray
    seed: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.y_true = np.asarray(self.y_true).astype(int).ravel()
        self.y_prob = np.asarray(self.y_prob, dtype=float).ravel()
        if not self.metrics:
            self.metrics = binary_metrics(self.y_true, self.y_prob, self.threshold)

    @property
    def label(self) -> str:
        seed_suffix = "" if self.seed is None else f" (seed {self.seed})"
        return f"{self.model} / {self.split}{seed_suffix}"

    def confusion(self) -> np.ndarray:
        y_pred = (self.y_prob >= self.threshold).astype(int)
        return confusion_matrix(self.y_true, y_pred, labels=[0, 1])


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """All six required metrics. Threshold-free ones ignore `threshold`."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    single_class = len(np.unique(y_true)) < 2

    return {
        "roc_auc": float("nan") if single_class else float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float("nan") if single_class else float(average_precision_score(y_true, y_prob)),
        "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: tuple[float, ...] = THRESHOLD_GRID,
) -> float:
    """Pick the decision threshold maximising validation F1.

    F1 is used because BBBP is imbalanced towards the positive class: a
    threshold tuned on accuracy would drift towards predicting "penetrating"
    for almost everything, which scores well and detects nothing.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    best_threshold, best_f1 = 0.5, -1.0
    for threshold in grid:
        score = f1_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return best_threshold


def metrics_frame(results: list[EvalResult]) -> pd.DataFrame:
    """One row per evaluation run."""
    rows = []
    for result in results:
        row = {
            "model": result.model,
            "split": result.split,
            "seed": result.seed,
            "threshold": round(result.threshold, 3),
        }
        row.update({name: result.metrics[name] for name in METRIC_COLUMNS})
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(results: list[EvalResult], decimals: int = 3) -> pd.DataFrame:
    """The single comparison table: mean +/- std across seeds where repeated."""
    frame = metrics_frame(results)
    rows = []
    for (model, split), group in frame.groupby(["model", "split"], sort=False):
        row = {
            "model": model,
            "split": split,
            "n_runs": len(group),
            "threshold": _format_spread(group["threshold"], decimals),
        }
        for name in METRIC_COLUMNS:
            row[name] = _format_spread(group[name], decimals)
        rows.append(row)
    return pd.DataFrame(rows)


def _format_spread(values: pd.Series, decimals: int) -> str:
    """`0.912` for one run, `0.912 +/- 0.007` for several."""
    if len(values) == 1:
        return f"{values.iloc[0]:.{decimals}f}"
    return f"{values.mean():.{decimals}f} +/- {values.std(ddof=1):.{decimals}f}"


def roc_points(result: EvalResult) -> tuple[np.ndarray, np.ndarray]:
    fpr, tpr, _ = roc_curve(result.y_true, result.y_prob)
    return fpr, tpr


def pr_points(result: EvalResult) -> tuple[np.ndarray, np.ndarray]:
    precision, recall, _ = precision_recall_curve(result.y_true, result.y_prob)
    return recall, precision
