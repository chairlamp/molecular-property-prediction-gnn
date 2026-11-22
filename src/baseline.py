"""Morgan fingerprint + logistic regression baseline (Section 3D).

The baseline exists to answer "does the graph model earn its complexity?". It
is tuned on validation data only, and each test subset is scored exactly once,
with the hyperparameters and the decision threshold already frozen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .chem import morgan_matrix
from .config import BASELINE, FINGERPRINT, SEED, BaselineConfig, FingerprintConfig
from .evaluate import EvalResult, binary_metrics, select_threshold
from .splits import Split


@dataclass
class BaselineRun:
    """Everything needed to report and reproduce one baseline evaluation."""

    split_name: str
    best_params: dict
    threshold: float
    val_metrics: dict[str, float]
    test_result: EvalResult
    search: pd.DataFrame = field(default_factory=pd.DataFrame)
    settings: dict = field(default_factory=dict)


def fingerprint_features(
    table: pd.DataFrame, cfg: FingerprintConfig = FINGERPRINT
) -> np.ndarray:
    """Dense Morgan/ECFP matrix for every molecule in the table.

    A Morgan fingerprint hashes every circular atom neighbourhood up to the
    given radius into a fixed-length bit vector: bit i is set when some
    substructure in the molecule hashes to i. It is a presence/absence record
    of local substructures, with no learned chemistry and no 3D information.
    """
    return morgan_matrix(list(table["canonical_smiles"]), cfg)


def run_baseline(
    table: pd.DataFrame,
    split: Split,
    features: np.ndarray | None = None,
    seed: int = SEED,
    cfg: BaselineConfig = BASELINE,
    fp_cfg: FingerprintConfig = FINGERPRINT,
) -> BaselineRun:
    """Fit on train, select on validation, then score the test subset once."""
    features = fingerprint_features(table, fp_cfg) if features is None else features
    labels = table["label"].to_numpy()

    x_train, y_train = features[split.train], labels[split.train]
    x_val, y_val = features[split.val], labels[split.val]
    x_test, y_test = features[split.test], labels[split.test]

    rows = []
    best = None
    # Apple's Accelerate BLAS makes NumPy raise spurious divide/overflow/invalid
    # RuntimeWarnings from the dense matmul inside scikit-learn's
    # `safe_sparse_dot`, on this sparse 0/1 fingerprint matrix. They are
    # verified harmless here: every probability comes back finite, and recomputing
    # in float64 gives bit-identical results. Silencing them keeps the executed
    # notebook free of misleading numerical warnings.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for c in cfg.c_grid:
            for class_weight in cfg.class_weights:
                model = LogisticRegression(
                    C=c,
                    class_weight=class_weight,
                    max_iter=cfg.max_iter,
                    solver=cfg.solver,
                    random_state=seed,
                )
                # `class_weight="balanced"` derives weights from y_train alone,
                # so no information from validation or test enters the model.
                model.fit(x_train, y_train)
                val_prob = model.predict_proba(x_val)[:, 1]
                val_auc = binary_metrics(y_val, val_prob, 0.5)["roc_auc"]

                rows.append({"C": c, "class_weight": str(class_weight), "val_roc_auc": val_auc})
                if best is None or val_auc > best["val_auc"]:
                    best = {
                        "C": c,
                        "class_weight": class_weight,
                        "val_auc": val_auc,
                        "model": model,
                        "val_prob": val_prob,
                    }

        assert best is not None, "hyperparameter grid was empty"

        # Threshold is chosen on validation and then frozen.
        threshold = select_threshold(y_val, best["val_prob"])
        val_metrics = binary_metrics(y_val, best["val_prob"], threshold)

        test_prob = best["model"].predict_proba(x_test)[:, 1]

    assert np.isfinite(test_prob).all(), "baseline produced non-finite probabilities"
    test_result = EvalResult(
        model="Fingerprint + LR",
        split=split.name,
        subset="test",
        threshold=threshold,
        y_true=y_test,
        y_prob=test_prob,
        seed=seed,
    )

    return BaselineRun(
        split_name=split.name,
        best_params={"C": best["C"], "class_weight": str(best["class_weight"])},
        threshold=threshold,
        val_metrics=val_metrics,
        test_result=test_result,
        search=pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False),
        settings={
            "fingerprint": fp_cfg.name,
            "radius": fp_cfg.radius,
            "n_bits": fp_cfg.n_bits,
            "include_chirality": fp_cfg.use_chirality,
            "estimator": "sklearn LogisticRegression",
            "solver": cfg.solver,
            "max_iter": cfg.max_iter,
            "C": best["C"],
            "class_weight": str(best["class_weight"]),
            "decision_threshold": threshold,
            "random_seed": seed,
            "selection_metric": "validation ROC-AUC",
            "threshold_metric": "validation F1",
        },
    )


def settings_frame(runs: list[BaselineRun]) -> pd.DataFrame:
    """Reproducibility table across split strategies (Section 3D)."""
    return pd.DataFrame([{"split": run.split_name, **run.settings} for run in runs])
