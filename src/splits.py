"""Random and Bemis-Murcko scaffold splits, plus their integrity checks (Section 3C)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED, SPLIT_FRACTIONS

SUBSET_ORDER = ("train", "val", "test")


@dataclass(frozen=True)
class Split:
    """Positional indices into the prepared table, one array per subset."""

    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def subsets(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "val": self.val, "test": self.test}

    def __repr__(self) -> str:  # pragma: no cover - display helper
        sizes = ", ".join(f"{k}={len(v)}" for k, v in self.subsets().items())
        return f"Split({self.name}: {sizes})"


def random_split(
    table: pd.DataFrame,
    seed: int = SEED,
    fractions: tuple[float, float, float] = SPLIT_FRACTIONS,
) -> Split:
    """Stratified random 70:15:15 split, stratified on the BBBP label.

    Stratification keeps the class balance of every subset close to the full
    dataset, so a metric difference between subsets reflects difficulty rather
    than a shifted prior.
    """
    train_fraction, val_fraction, test_fraction = fractions
    indices = np.arange(len(table))
    labels = table["label"].to_numpy()

    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=val_fraction + test_fraction,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    # Split the held-out portion in half to get equal validation and test sizes.
    relative_test = test_fraction / (val_fraction + test_fraction)
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=relative_test,
        random_state=seed,
        shuffle=True,
        stratify=labels[holdout_idx],
    )
    return Split("random", np.sort(train_idx), np.sort(val_idx), np.sort(test_idx))


def scaffold_split(
    table: pd.DataFrame,
    fractions: tuple[float, float, float] = SPLIT_FRACTIONS,
    seed: int = SEED,
    balanced: bool = True,
) -> Split:
    """Bemis-Murcko scaffold split: a scaffold never crosses subsets.

    Molecules are grouped by scaffold and each whole group is assigned to one
    subset, filling train, then validation, then test.

    Two orderings of the groups are available:

    `balanced=True` (default, Yang et al. 2019 / Chemprop): every group larger
    than half a subset goes to train, keeping the training set scaffold-rich,
    and the remaining groups are shuffled with the fixed seed before filling.

    `balanced=False`: groups strictly in descending size order, ties broken by
    first appearance. This is fully deterministic but on BBBP it is degenerate:
    once the large groups are consumed, validation and test are filled with
    singleton scaffolds in dataset row order, and because BBBP's rows are
    ordered by class the test subset comes out 100% positive, which leaves
    ROC-AUC undefined. The option is kept so the report can show that result.

    Invalid molecules were already removed during dataset preparation. Acyclic
    molecules have no Bemis-Murcko framework and share one sentinel scaffold,
    so they travel together into a single subset instead of leaking across the
    boundary.
    """
    train_fraction, val_fraction, _ = fractions
    n_total = len(table)
    n_train = int(np.floor(train_fraction * n_total))
    n_val = int(np.floor(val_fraction * n_total))

    groups: dict[str, list[int]] = {}
    for position, scaffold in enumerate(table["scaffold"]):
        groups.setdefault(scaffold, []).append(position)

    by_size = sorted(groups.values(), key=lambda members: (-len(members), members[0]))

    if balanced:
        # A group too large to fit inside a held-out subset would distort it,
        # so those go to train; the rest are shuffled under the fixed seed.
        threshold = n_val / 2
        large = [members for members in by_size if len(members) > threshold]
        small = [members for members in by_size if len(members) <= threshold]
        np.random.default_rng(seed).shuffle(small)
        ordered = large + small
    else:
        ordered = by_size

    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for members in ordered:
        if len(train) + len(members) <= n_train:
            train.extend(members)
        elif len(val) + len(members) <= n_val:
            val.extend(members)
        else:
            test.extend(members)

    return Split(
        "scaffold",
        np.sort(np.asarray(train, dtype=int)),
        np.sort(np.asarray(val, dtype=int)),
        np.sort(np.asarray(test, dtype=int)),
    )


def verify_split(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Check coverage, disjointness and SMILES / scaffold leakage.

    Raises:
        AssertionError: if any structural guarantee fails.
    """
    subsets = split.subsets()
    all_indices = np.concatenate([subsets[name] for name in SUBSET_ORDER])
    index_sets = {name: set(indices.tolist()) for name, indices in subsets.items()}

    complete = set(all_indices.tolist()) == set(range(len(table)))
    no_repeats = len(all_indices) == len(set(all_indices.tolist())) == len(table)

    pairwise_disjoint = all(
        not (index_sets[a] & index_sets[b])
        for i, a in enumerate(SUBSET_ORDER)
        for b in SUBSET_ORDER[i + 1 :]
    )

    smiles_sets = {
        name: set(table.loc[indices, "canonical_smiles"]) for name, indices in subsets.items()
    }
    smiles_disjoint = all(
        not (smiles_sets[a] & smiles_sets[b])
        for i, a in enumerate(SUBSET_ORDER)
        for b in SUBSET_ORDER[i + 1 :]
    )

    scaffold_sets = {
        name: set(table.loc[indices, "scaffold"]) for name, indices in subsets.items()
    }
    scaffold_disjoint = all(
        not (scaffold_sets[a] & scaffold_sets[b])
        for i, a in enumerate(SUBSET_ORDER)
        for b in SUBSET_ORDER[i + 1 :]
    )

    checks = [
        ("Every molecule assigned exactly once", complete and no_repeats),
        ("Subset index sets pairwise disjoint", pairwise_disjoint),
        ("No canonical SMILES shared across subsets", smiles_disjoint),
        ("No scaffold shared across subsets", scaffold_disjoint),
    ]

    for description, passed in checks:
        if description.startswith("No scaffold") and split.name != "scaffold":
            continue  # Expected to fail for a random split; reported, not asserted.
        assert passed, f"{split.name} split failed check: {description}"

    return pd.DataFrame(
        [(split.name, description, "PASS" if passed else "FAIL") for description, passed in checks],
        columns=["split", "check", "result"],
    )


def summarize_split(table: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Per-subset molecule counts, class balance and scaffold counts."""
    rows = []
    n_total = len(table)
    for name, indices in split.subsets().items():
        subset = table.loc[indices]
        n = len(subset)
        n_positive = int(subset["label"].sum())
        rows.append(
            {
                "split": split.name,
                "subset": name,
                "n_molecules": n,
                "fraction": round(n / n_total, 4),
                "n_positive": n_positive,
                "positive_proportion": round(n_positive / n, 4) if n else 0.0,
                "n_unique_scaffolds": int(subset["scaffold"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def scaffold_leakage(table: pd.DataFrame, split: Split) -> int:
    """How many test scaffolds also appear in training.

    This is the quantity that explains why a random split flatters a model: a
    shared scaffold means a close chemical analogue sits on both sides of the
    boundary, so the test molecule is partly memorised rather than predicted.
    """
    train_scaffolds = set(table.loc[split.train, "scaffold"])
    test_scaffolds = set(table.loc[split.test, "scaffold"])
    return len(train_scaffolds & test_scaffolds)
