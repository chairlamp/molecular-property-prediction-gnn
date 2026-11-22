"""Dataset loading and quality control (Section 3A).

`prepare_dataset()` is the only entry point the rest of the pipeline uses. It
returns the retained graphs, an aligned metadata table and a report of
everything that was inspected or removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import MoleculeNet

from . import config
from .chem import canonical_smiles, murcko_scaffold


@dataclass
class DatasetReport:
    """Counts for every quality check required by Section 3A."""

    n_source_rows: int = 0
    n_skipped_by_loader: int = 0
    n_raw: int = 0
    n_unparseable_smiles: int = 0
    n_empty_graphs: int = 0
    n_nonfinite_labels: int = 0
    n_valid: int = 0

    n_unique_molecules: int = 0
    n_duplicated_groups: int = 0
    n_redundant_records: int = 0
    n_conflicting_groups: int = 0
    n_dropped_conflicting: int = 0

    n_kept: int = 0
    class_counts: dict[int, int] = field(default_factory=dict)

    dropped_examples: list[dict] = field(default_factory=list)
    duplicate_examples: list[dict] = field(default_factory=list)

    @property
    def class_proportions(self) -> dict[int, float]:
        total = sum(self.class_counts.values())
        if total == 0:
            return {}
        return {label: count / total for label, count in self.class_counts.items()}

    def as_frame(self) -> pd.DataFrame:
        """Tabular form for the report."""
        proportions = self.class_proportions
        rows = [
            ("Rows in source BBBP.csv", self.n_source_rows),
            ("Dropped by PyG loader (zero-atom graphs)", self.n_skipped_by_loader),
            ("Records in loaded dataset", self.n_raw),
            ("Unparseable SMILES (RDKit)", self.n_unparseable_smiles),
            ("Empty graphs (0 atoms)", self.n_empty_graphs),
            ("Missing / non-finite labels", self.n_nonfinite_labels),
            ("Valid records after structural checks", self.n_valid),
            ("Unique molecules (canonical SMILES)", self.n_unique_molecules),
            ("Canonical SMILES occurring more than once", self.n_duplicated_groups),
            ("Redundant duplicate records", self.n_redundant_records),
            ("Duplicate groups with conflicting labels", self.n_conflicting_groups),
            ("Records dropped for conflicting labels", self.n_dropped_conflicting),
            ("Records retained for modelling", self.n_kept),
            ("Class 1 (penetrating) count", self.class_counts.get(1, 0)),
            ("Class 0 (non-penetrating) count", self.class_counts.get(0, 0)),
            ("Class 1 proportion", round(proportions.get(1, 0.0), 4)),
            ("Class 0 proportion", round(proportions.get(0, 0.0), 4)),
        ]
        return pd.DataFrame(rows, columns=["check", "value"])


def load_raw_dataset() -> MoleculeNet:
    """Download (first run) or read the cached PyTorch Geometric BBBP dataset."""
    config.DATA_ROOT.parent.mkdir(parents=True, exist_ok=True)
    return MoleculeNet(root=str(config.DATA_ROOT), name=config.DATASET_NAME)


def source_row_count(dataset: MoleculeNet) -> int:
    """Rows in the downloaded BBBP.csv, before the loader filters anything.

    The PyTorch Geometric loader silently skips molecules RDKit cannot
    sanitize, so `len(dataset)` is already smaller than the published dataset.
    Reading the raw file lets the report account for those molecules instead of
    reporting zero invalid graphs.
    """
    try:
        raw_path = Path(dataset.raw_paths[0])
    except (AttributeError, IndexError):
        return 0
    if not raw_path.exists():
        return 0
    return int(len(pd.read_csv(raw_path)))


def _label_of(graph: Data) -> float:
    return float(graph.y.view(-1)[0].item())


def _is_finite_label(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def prepare_dataset(
    dataset: MoleculeNet | None = None,
) -> tuple[list[Data], pd.DataFrame, DatasetReport]:
    """Validate, canonicalize and deduplicate the dataset.

    Returns:
        graphs: retained `Data` objects, positionally aligned with `table`.
        table: one row per retained molecule with identity and size columns.
        report: all Section 3A quality-control counts.

    Deduplication policy: molecules sharing a canonical SMILES are collapsed to
    one record. If such a group disagrees on the label the whole group is
    dropped, because there is no principled way to pick the correct label and
    keeping either copy would inject known-bad supervision.
    """
    dataset = dataset if dataset is not None else load_raw_dataset()
    report = DatasetReport(n_raw=len(dataset))
    report.n_source_rows = source_row_count(dataset)
    report.n_skipped_by_loader = max(report.n_source_rows - report.n_raw, 0)

    records: list[dict] = []
    for raw_index in range(len(dataset)):
        graph = dataset[raw_index]
        smiles = graph.smiles
        label = _label_of(graph)

        if not _is_finite_label(label):
            report.n_nonfinite_labels += 1
            continue
        if graph.num_nodes is None or graph.num_nodes == 0:
            report.n_empty_graphs += 1
            report.dropped_examples.append(
                {"raw_index": raw_index, "smiles": smiles, "reason": "empty graph"}
            )
            continue

        canonical = canonical_smiles(smiles)
        if canonical is None:
            report.n_unparseable_smiles += 1
            report.dropped_examples.append(
                {"raw_index": raw_index, "smiles": smiles, "reason": "unparseable SMILES"}
            )
            continue

        n_atoms = int(graph.num_nodes)
        n_directed_edges = int(graph.edge_index.size(1))
        records.append(
            {
                "raw_index": raw_index,
                "smiles": smiles,
                "canonical_smiles": canonical,
                "label": int(label),
                "n_atoms": n_atoms,
                "n_bonds": n_directed_edges // 2,
                "n_directed_edges": n_directed_edges,
            }
        )

    report.n_valid = len(records)
    frame = pd.DataFrame.from_records(records)

    # --- duplicate analysis on canonical SMILES -----------------------------
    groups = frame.groupby("canonical_smiles")["label"]
    sizes = groups.size()
    n_unique_labels = groups.nunique()

    report.n_unique_molecules = int(sizes.size)
    duplicated = sizes[sizes > 1]
    report.n_duplicated_groups = int(duplicated.size)
    report.n_redundant_records = int((duplicated - 1).sum())

    conflicting = set(n_unique_labels[(sizes > 1) & (n_unique_labels > 1)].index)
    report.n_conflicting_groups = len(conflicting)

    for canonical in list(duplicated.index)[:5]:
        members = frame[frame["canonical_smiles"] == canonical]
        report.duplicate_examples.append(
            {
                "canonical_smiles": canonical,
                "n_records": int(len(members)),
                "original_smiles": sorted(set(members["smiles"])),
                "labels": sorted(set(members["label"])),
                "consistent": canonical not in conflicting,
            }
        )

    kept = frame[~frame["canonical_smiles"].isin(conflicting)].copy()
    report.n_dropped_conflicting = int(len(frame) - len(kept))

    # One record per molecule; first occurrence wins for a deterministic choice.
    kept = kept.drop_duplicates(subset="canonical_smiles", keep="first").reset_index(drop=True)
    kept["scaffold"] = [murcko_scaffold(s) for s in kept["canonical_smiles"]]

    report.n_kept = int(len(kept))
    report.class_counts = {
        int(label): int(count) for label, count in kept["label"].value_counts().items()
    }

    graphs = [dataset[int(i)] for i in kept["raw_index"]]
    for graph, label in zip(graphs, kept["label"]):
        # Normalise the label to a flat float target for BCE training.
        graph.y = torch.tensor([float(label)], dtype=torch.float)

    return graphs, kept, report


def size_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Atom- and bond-count distribution summary (Section 3A)."""
    return table[["n_atoms", "n_bonds"]].describe().T


def inspect_graph(graph: Data) -> pd.DataFrame:
    """The single-graph inspection required by Sections 3A and 5."""
    rows = [
        ("x.shape (atom features)", str(tuple(graph.x.shape))),
        ("edge_index.shape (connectivity)", str(tuple(graph.edge_index.shape))),
        ("edge_attr.shape (bond features)", str(tuple(graph.edge_attr.shape))),
        ("y (BBBP label)", str(graph.y.tolist())),
        ("smiles", graph.smiles),
    ]
    return pd.DataFrame(rows, columns=["attribute", "value"])
