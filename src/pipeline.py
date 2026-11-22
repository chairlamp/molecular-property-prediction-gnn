"""Composition layer: turns the modules into the four required experiments.

The notebook calls these functions so that it stays a thin, readable sequence
of "run this, show that" steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from torch_geometric.data import Data

from . import config
from .baseline import BaselineRun, fingerprint_features, run_baseline
from .data import DatasetReport, prepare_dataset
from .evaluate import EvalResult, comparison_table
from .splits import Split, random_split, scaffold_split, summarize_split, verify_split
from .train import GNNRun, run_seeds


@dataclass
class Experiments:
    """Every artefact the report needs, in one object."""

    graphs: list[Data]
    table: pd.DataFrame
    report: DatasetReport
    splits: dict[str, Split] = field(default_factory=dict)
    baseline_runs: dict[str, BaselineRun] = field(default_factory=dict)
    gnn_runs: dict[str, list[GNNRun]] = field(default_factory=dict)

    def test_results(self) -> list[EvalResult]:
        """All frozen test evaluations, baseline first."""
        results = [run.test_result for run in self.baseline_runs.values()]
        for runs in self.gnn_runs.values():
            results.extend(run.test_result for run in runs)
        return results

    def representative_results(self) -> list[EvalResult]:
        """One result per model/split, for curve and confusion-matrix figures.

        For the repeated GNN runs the median-ROC-AUC seed is shown, so a single
        lucky or unlucky seed does not stand in for the model.
        """
        results = [run.test_result for run in self.baseline_runs.values()]
        for runs in self.gnn_runs.values():
            ordered = sorted(runs, key=lambda r: r.test_result.metrics["roc_auc"])
            results.append(ordered[len(ordered) // 2].test_result)
        return results

    def comparison(self) -> pd.DataFrame:
        return comparison_table(self.test_results())


def build_dataset() -> tuple[list[Data], pd.DataFrame, DatasetReport]:
    return prepare_dataset()


def build_splits(table: pd.DataFrame, seed: int = config.SEED) -> dict[str, Split]:
    """Both split strategies, each verified before it is returned."""
    splits = {
        "random": random_split(table, seed=seed),
        "scaffold": scaffold_split(table, seed=seed),
    }
    for split in splits.values():
        verify_split(table, split)
    return splits


def split_summary(table: pd.DataFrame, splits: dict[str, Split]) -> pd.DataFrame:
    return pd.concat(
        [summarize_split(table, split) for split in splits.values()], ignore_index=True
    )


def run_baselines(
    table: pd.DataFrame,
    splits: dict[str, Split],
    verbose: bool = True,
) -> dict[str, BaselineRun]:
    """Fingerprint baseline under every split strategy (Section 3D)."""
    # Fingerprints depend only on the molecules, so compute them once.
    features = fingerprint_features(table)

    runs = {}
    for name, split in splits.items():
        if verbose:
            print(f"[baseline] {name} split")
        runs[name] = run_baseline(table, split, features=features)
    return runs


def run_gnns(
    graphs: list[Data],
    table: pd.DataFrame,
    splits: dict[str, Split],
    seeds: tuple[int, ...] = config.GNN_SEEDS,
    verbose: bool = True,
) -> dict[str, list[GNNRun]]:
    """GNN under every split strategy, repeated across seeds (Section 3E)."""
    runs = {}
    for name, split in splits.items():
        if verbose:
            print(f"[GNN] {name} split, seeds {list(seeds)}")
        runs[name] = run_seeds(graphs, table, split, seeds=seeds, verbose=verbose)
    return runs


def run_experiments(
    graphs: list[Data],
    table: pd.DataFrame,
    report: DatasetReport,
    splits: dict[str, Split],
    seeds: tuple[int, ...] = config.GNN_SEEDS,
    verbose: bool = True,
) -> Experiments:
    """Everything, in one call: the scripted equivalent of the notebook."""
    return Experiments(
        graphs=graphs,
        table=table,
        report=report,
        splits=splits,
        baseline_runs=run_baselines(table, splits, verbose=verbose),
        gnn_runs=run_gnns(graphs, table, splits, seeds=seeds, verbose=verbose),
    )
