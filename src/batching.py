"""DataLoader construction, batch inspection and integrity checks (Section 3B)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from .config import GNN


def subset_graphs(graphs: list[Data], indices: np.ndarray) -> list[Data]:
    return [graphs[int(i)] for i in indices]


def make_loader(
    graphs: list[Data],
    indices: np.ndarray | None = None,
    batch_size: int = GNN.batch_size,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Build a PyG DataLoader over a subset of graphs.

    PyG collates a list of molecules into one disconnected "super-graph":
    node-feature rows are concatenated, `edge_index` is offset per molecule and
    the `batch` vector records which molecule each atom belongs to. That vector
    is what lets pooling produce one vector per molecule.
    """
    items = graphs if indices is None else subset_graphs(graphs, indices)
    return DataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        drop_last=False,
    )


def describe_batch(batch: Batch) -> pd.DataFrame:
    """Shapes of one batch with an explanation of each dimension."""
    n_graphs = int(batch.num_graphs)
    rows = [
        (
            "x",
            str(tuple(batch.x.shape)),
            f"atoms in batch x 9 categorical atom-feature columns "
            f"({batch.x.size(0)} atoms across {n_graphs} molecules)",
        ),
        (
            "edge_index",
            str(tuple(batch.edge_index.shape)),
            f"2 x directed edges; each chemical bond appears twice "
            f"({batch.edge_index.size(1) // 2} bonds), indices offset per molecule",
        ),
        (
            "edge_attr",
            str(tuple(batch.edge_attr.shape)),
            "directed edges x 3 categorical bond-feature columns, aligned with edge_index",
        ),
        (
            "batch",
            str(tuple(batch.batch.shape)),
            f"one molecule id per atom, values 0..{n_graphs - 1}; drives graph-level pooling",
        ),
        (
            "y",
            str(tuple(batch.y.shape)),
            f"one BBBP label per molecule ({n_graphs} labels, not one per atom)",
        ),
    ]
    return pd.DataFrame(rows, columns=["tensor", "shape", "meaning"])


def check_batching(graphs: list[Data], loader: DataLoader) -> pd.DataFrame:
    """Verify nothing is lost or malformed between graphs and batches.

    Raises:
        AssertionError: if any check fails.
    """
    expected_graphs = len(loader.dataset)

    seen_graphs = 0
    seen_atoms = 0
    labels_finite = True
    every_graph_has_atoms = True
    labels_match_graphs = True

    for batch in loader:
        n_graphs = int(batch.num_graphs)
        seen_graphs += n_graphs
        seen_atoms += int(batch.x.size(0))

        labels_finite &= bool(torch.isfinite(batch.y).all())
        labels_match_graphs &= batch.y.view(-1).numel() == n_graphs

        atoms_per_graph = torch.bincount(batch.batch, minlength=n_graphs)
        every_graph_has_atoms &= bool((atoms_per_graph > 0).all())

    total_atoms = sum(int(g.num_nodes) for g in loader.dataset)

    checks = [
        ("All batch labels finite", labels_finite),
        ("Every graph in every batch has >= 1 atom", every_graph_has_atoms),
        ("Label count equals graph count in every batch", labels_match_graphs),
        ("No molecule lost during batching", seen_graphs == expected_graphs),
        ("No atom lost during batching", seen_atoms == total_atoms),
    ]

    for description, passed in checks:
        assert passed, f"batching check failed: {description}"

    frame = pd.DataFrame(
        [(description, "PASS") for description, _ in checks], columns=["check", "result"]
    )
    frame.loc[len(frame)] = (
        f"Molecules seen / expected: {seen_graphs} / {expected_graphs}",
        "PASS",
    )
    return frame
