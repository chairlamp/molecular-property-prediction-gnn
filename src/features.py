"""Categorical encoding of atom and bond features (Section 3B).

PyTorch Geometric stores every atom and bond feature as an integer *category
code*, not as a quantity: `atomic_num` code 6 is carbon, and the fact that it
sits between 5 and 7 carries no order a model should exploit. We therefore map
each column through its own trainable embedding table and sum the results,
which is the encoding used by the OGB reference GNNs.

Embeddings were chosen over one-hot vectors because the atom-feature columns
together span 187 categories; one-hot would give a sparse 187-dimensional input
that the first linear layer has to compress anyway, while embeddings learn that
compression directly and keep every column's codes unordered.
"""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn
from torch_geometric.utils.smiles import e_map, x_map

# Number of categories per column, read from PyTorch Geometric so the encoders
# can never drift out of sync with the dataset's own feature definitions.
ATOM_CARDINALITIES: list[int] = [len(values) for values in x_map.values()]
BOND_CARDINALITIES: list[int] = [len(values) for values in e_map.values()]

ATOM_COLUMNS: list[str] = list(x_map.keys())
BOND_COLUMNS: list[str] = list(e_map.keys())

_ATOM_MEANINGS = {
    "atomic_num": "Element (periodic-table number); identifies the chemical element.",
    "chirality": "Local stereochemistry tag at the atom (CW / CCW / unspecified).",
    "degree": "Number of bonded heavy-atom neighbours.",
    "formal_charge": "Assigned formal charge, offset so the code is non-negative.",
    "num_hs": "Number of attached hydrogens (implicit plus explicit).",
    "num_radical_electrons": "Count of unpaired electrons on the atom.",
    "hybridization": "Orbital hybridization state (SP, SP2, SP3, ...).",
    "is_aromatic": "Whether the atom belongs to an aromatic system.",
    "is_in_ring": "Whether the atom is part of any ring.",
}

_BOND_MEANINGS = {
    "bond_type": "Bond order / kind (single, double, triple, aromatic, ...).",
    "stereo": "Bond stereochemistry (E/Z, cis/trans, none).",
    "is_conjugated": "Whether the bond is part of a conjugated system.",
}


def feature_table() -> pd.DataFrame:
    """Column-by-column description of the graph's categorical features."""
    rows = [
        ("x", index, name, cardinality, _ATOM_MEANINGS[name])
        for index, (name, cardinality) in enumerate(zip(ATOM_COLUMNS, ATOM_CARDINALITIES))
    ]
    rows += [
        ("edge_attr", index, name, cardinality, _BOND_MEANINGS[name])
        for index, (name, cardinality) in enumerate(zip(BOND_COLUMNS, BOND_CARDINALITIES))
    ]
    return pd.DataFrame(rows, columns=["tensor", "column", "feature", "n_categories", "meaning"])


class CategoricalEncoder(nn.Module):
    """Sum of one trainable embedding per categorical column."""

    def __init__(self, cardinalities: list[int], embedding_dim: int):
        super().__init__()
        self.cardinalities = cardinalities
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, embedding_dim) for cardinality in cardinalities
        )
        for embedding in self.embeddings:
            nn.init.xavier_uniform_(embedding.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.numel() == 0:
            # Molecules such as [Na+] have no bonds; keep the dimension contract.
            dim = self.embeddings[0].embedding_dim
            return features.new_zeros((features.size(0), dim), dtype=torch.float)

        codes = features.long()
        encoded = None
        for index, embedding in enumerate(self.embeddings):
            # Clamp guards against a category code outside the published range.
            column = codes[:, index].clamp(min=0, max=self.cardinalities[index] - 1)
            term = embedding(column)
            encoded = term if encoded is None else encoded + term
        return encoded


class AtomEncoder(CategoricalEncoder):
    """Encode the 9 categorical atom-feature columns of `data.x`."""

    def __init__(self, embedding_dim: int):
        super().__init__(ATOM_CARDINALITIES, embedding_dim)


class BondEncoder(CategoricalEncoder):
    """Encode the 3 categorical bond-feature columns of `data.edge_attr`."""

    def __init__(self, embedding_dim: int):
        super().__init__(BOND_CARDINALITIES, embedding_dim)
