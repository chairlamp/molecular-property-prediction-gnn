"""All rendering for the report: tables, molecules, distributions, curves, matrices.

Keeping every rendering function here means the analysis modules stay free of
presentation code, and the notebook can call one function per figure.
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from torch_geometric.data import Data

from .chem import to_mol
from .errors import ErrorCase
from .evaluate import EvalResult, pr_points, roc_points
from .train import GNNRun

# Colour-blind-safe qualitative colours used consistently across figures.
POSITIVE_COLOUR = "#1f78b4"
NEGATIVE_COLOUR = "#e66101"
ACCENT_COLOUR = "#4d4d4d"
CLASS_NAMES = {0: "non-penetrating", 1: "penetrating"}

BOND_STYLE = {
    Chem.BondType.SINGLE: (1.4, "-"),
    Chem.BondType.DOUBLE: (2.6, "-"),
    Chem.BondType.TRIPLE: (3.6, "-"),
    Chem.BondType.AROMATIC: (2.0, "--"),
}


def show_table(frame: pd.DataFrame):
    """Render a DataFrame without its index, deterministically.

    A bare pandas `Styler` writes a freshly randomised table id and its own
    object address into the notebook on every execution. The content is
    identical but the file is not, so re-running an executed notebook produces
    a large diff that hides whether anything actually changed. Deriving the id
    from the content and returning rendered HTML keeps an executed notebook
    byte-reproducible, which is what makes "re-run it and compare" a usable
    check.
    """
    from IPython.display import HTML

    digest = hashlib.sha1(frame.to_csv(index=False).encode()).hexdigest()[:10]
    return HTML(frame.style.hide(axis="index").set_uuid(digest).to_html())


def molecule_grid(
    smiles: list[str],
    labels: list[int],
    extra_lines: list[str] | None = None,
    mols_per_row: int = 3,
    sub_image_size: tuple[int, int] = (320, 300),
):
    """RDKit grid of structures legended with label and SMILES."""
    mols, legends = [], []
    for position, (smi, label) in enumerate(zip(smiles, labels)):
        mol = to_mol(smi)
        if mol is None:
            continue
        mols.append(mol)
        legend = f"y={label} ({CLASS_NAMES[int(label)]})\n{_wrap(smi, 34)}"
        if extra_lines is not None:
            legend = f"{extra_lines[position]}\n{legend}"
        legends.append(legend)

    return Draw.MolsToGridImage(
        mols,
        legends=legends,
        molsPerRow=mols_per_row,
        subImgSize=sub_image_size,
        useSVG=False,
    )


def _wrap(text: str, width: int) -> str:
    return "\n".join(text[i : i + width] for i in range(0, len(text), width))


def plot_size_distributions(table: pd.DataFrame) -> Figure:
    """Atom- and bond-count distributions, overall and by class."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    for axis, column, title in (
        (axes[0], "n_atoms", "Atoms per molecule"),
        (axes[1], "n_bonds", "Bonds per molecule"),
    ):
        upper = int(table[column].quantile(0.99))
        bins = np.linspace(0, max(upper, 10), 40)
        for label, colour in ((1, POSITIVE_COLOUR), (0, NEGATIVE_COLOUR)):
            values = table.loc[table["label"] == label, column]
            axis.hist(
                values,
                bins=bins,
                alpha=0.65,
                color=colour,
                label=f"y={label} ({CLASS_NAMES[label]})",
            )
        median = table[column].median()
        axis.axvline(median, color=ACCENT_COLOUR, linestyle=":", linewidth=1.3)
        axis.annotate(
            f"median {median:.0f}",
            xy=(median, axis.get_ylim()[1] * 0.92),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=ACCENT_COLOUR,
        )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(column)
        axis.set_ylabel("molecules")
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_structure_and_graph(smiles: str, graph: Data, label: int | None = None) -> Figure:
    """The same molecule as a chemical drawing and as a node-edge graph.

    Node positions come from RDKit's 2D depiction coordinates, so an atom sits
    in the same place in both panels and the correspondence is readable: every
    atom is one node, every bond one edge.
    """
    mol = to_mol(smiles)
    if mol is None:
        raise ValueError(f"cannot draw unparseable SMILES: {smiles!r}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    image = Draw.MolToImage(mol, size=(430, 400))
    axes[0].imshow(image)
    axes[0].axis("off")
    title = "Chemical structure"
    if label is not None:
        title += f"   (y={label}, {CLASS_NAMES[int(label)]})"
    axes[0].set_title(title, fontsize=10)

    AllChem.Compute2DCoords(mol)
    conformer = mol.GetConformer()
    positions = np.array(
        [[conformer.GetAtomPosition(i).x, conformer.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())]
    )

    axis = axes[1]
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        width, style = BOND_STYLE.get(bond.GetBondType(), (1.4, "-"))
        axis.plot(
            positions[[start, end], 0],
            positions[[start, end], 1],
            linestyle=style,
            linewidth=width,
            color="#9a9a9a",
            zorder=1,
        )

    aromatic = np.array([atom.GetIsAromatic() for atom in mol.GetAtoms()])
    axis.scatter(
        positions[~aromatic, 0],
        positions[~aromatic, 1],
        s=320,
        color="white",
        edgecolors=NEGATIVE_COLOUR,
        linewidths=1.6,
        zorder=2,
    )
    axis.scatter(
        positions[aromatic, 0],
        positions[aromatic, 1],
        s=320,
        color="white",
        edgecolors=POSITIVE_COLOUR,
        linewidths=1.6,
        zorder=2,
    )
    for index, atom in enumerate(mol.GetAtoms()):
        axis.annotate(
            f"{atom.GetSymbol()}{index}",
            positions[index],
            ha="center",
            va="center",
            fontsize=7.5,
            zorder=3,
        )

    n_bonds = mol.GetNumBonds()
    axis.set_title(
        f"Node-edge graph: {mol.GetNumAtoms()} nodes (= x rows), "
        f"{n_bonds} bonds = {2 * n_bonds} directed edges",
        fontsize=10,
    )
    axis.set_aspect("equal")
    axis.axis("off")
    axis.annotate(
        "ring/aromatic atoms outlined blue, others orange; dashed = aromatic bond",
        xy=(0.5, -0.02),
        xycoords="axes fraction",
        ha="center",
        fontsize=8,
        color=ACCENT_COLOUR,
    )

    fig.tight_layout()
    return fig


def plot_training_curves(runs: list[GNNRun], split_name: str | None = None) -> Figure:
    """Loss curves and validation ROC-AUC for every seed of one split."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    colours = plt.cm.viridis(np.linspace(0.15, 0.8, max(len(runs), 1)))

    for run, colour in zip(runs, colours):
        frame = run.history.as_frame()
        axes[0].plot(
            frame["epoch"], frame["train_loss"], color=colour, linewidth=1.5,
            label=f"seed {run.seed} train",
        )
        axes[0].plot(
            frame["epoch"], frame["val_loss"], color=colour, linewidth=1.5, linestyle="--",
            label=f"seed {run.seed} val",
        )
        axes[1].plot(
            frame["epoch"], frame["val_roc_auc"], color=colour, linewidth=1.5,
            label=f"seed {run.seed}",
        )
        axes[1].axvline(run.best_epoch, color=colour, linestyle=":", linewidth=1.0)

    axes[0].set_title("Training (solid) and validation (dashed) loss", fontsize=10)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("weighted BCE loss")
    axes[1].set_title("Validation ROC-AUC (dotted = selected epoch)", fontsize=10)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("ROC-AUC")

    for axis in axes:
        axis.legend(fontsize=7.5, frameon=False, ncol=2)
        axis.spines[["top", "right"]].set_visible(False)

    if split_name:
        fig.suptitle(f"{split_name} split", fontsize=11, y=1.03)
    fig.tight_layout()
    return fig


def plot_roc_pr(results: list[EvalResult]) -> Figure:
    """ROC and precision-recall curves for several frozen test evaluations."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colours = plt.cm.tab10(np.linspace(0, 0.9, max(len(results), 1)))

    for result, colour in zip(results, colours):
        fpr, tpr = roc_points(result)
        axes[0].plot(
            fpr, tpr, color=colour, linewidth=1.6,
            label=f"{result.label}  AUC={result.metrics['roc_auc']:.3f}",
        )
        recall, precision = pr_points(result)
        axes[1].plot(
            recall, precision, color=colour, linewidth=1.6,
            label=f"{result.label}  AP={result.metrics['pr_auc']:.3f}",
        )

    axes[0].plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=1.2, label="chance")
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate (sensitivity)")
    axes[0].set_title("ROC - test subsets", fontsize=10)

    if results:
        prevalence = float(np.mean(results[0].y_true))
        axes[1].axhline(prevalence, color="#bbbbbb", linestyle=":", linewidth=1.2,
                        label=f"prevalence={prevalence:.2f}")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall - test subsets", fontsize=10)

    for axis in axes:
        axis.legend(fontsize=7.5, frameon=False, loc="lower left")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.02, 1.02)

    fig.tight_layout()
    return fig


def plot_confusion_matrices(results: list[EvalResult]) -> Figure:
    """One confusion matrix per final test evaluation."""
    n = max(len(results), 1)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.4), squeeze=False)

    for axis, result in zip(axes[0], results):
        matrix = result.confusion()
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        for i in range(2):
            for j in range(2):
                axis.text(
                    j, i, int(matrix[i, j]),
                    ha="center", va="center", fontsize=12,
                    color="white" if matrix[i, j] > matrix.max() * 0.55 else "#1a1a1a",
                )
        axis.set_xticks([0, 1], ["pred 0", "pred 1"], fontsize=8)
        axis.set_yticks([0, 1], ["true 0", "true 1"], fontsize=8)
        axis.set_title(f"{result.label}\nthreshold={result.threshold:.2f}", fontsize=9)

    fig.tight_layout()
    return fig


def plot_similarity_distributions(distributions: dict[str, np.ndarray]) -> Figure:
    """Max Tanimoto-to-training similarity per split strategy."""
    fig, axis = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(0, 1, 36)
    for (name, values), colour in zip(distributions.items(), (POSITIVE_COLOUR, NEGATIVE_COLOUR)):
        axis.hist(values, bins=bins, alpha=0.65, color=colour,
                  label=f"{name} (median {np.median(values):.2f})")
    axis.set_xlabel("max Tanimoto similarity of a test molecule to any training molecule")
    axis.set_ylabel("test molecules")
    axis.set_title("How close are test molecules to the training set?", fontsize=10)
    axis.legend(fontsize=8, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def error_pair_grid(cases: list[ErrorCase], mols_per_row: int = 2):
    """Each error molecule beside its nearest training molecule."""
    mols, legends = [], []
    for case in cases:
        error_mol = to_mol(case.test_smiles)
        neighbour_mol = to_mol(case.neighbour_smiles)
        if error_mol is None or neighbour_mol is None:
            continue
        mols.extend([error_mol, neighbour_mol])
        legends.append(
            f"{case.kind.upper()} (test)\ny={case.test_label}, p={case.test_probability:.2f}"
        )
        legends.append(
            f"nearest train molecule\ny={case.neighbour_label}, "
            f"p={case.neighbour_probability:.2f}, Tanimoto={case.tanimoto_similarity:.2f}"
        )

    return Draw.MolsToGridImage(
        mols,
        legends=legends,
        molsPerRow=mols_per_row,
        subImgSize=(340, 300),
        useSVG=False,
    )
