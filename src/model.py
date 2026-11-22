"""Bond-aware message-passing network for graph-level classification (Section 3E).

Architecture: atom/bond embedding encoders -> `num_layers` GINEConv blocks ->
global mean pooling -> MLP head -> one logit per molecule.

GINEConv is used because it adds the edge representation to the neighbour
representation *inside* the message, so bond features take part in message
passing rather than being appended after the fact:

    h_v <- MLP( (1 + eps) * h_v + sum_{u in N(v)} ReLU(h_u + e_uv) )
"""

from __future__ import annotations

import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_mean_pool

from .config import GNN, GNNConfig
from .features import AtomEncoder, BondEncoder


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class MolecularGNN(nn.Module):
    """Small GINE network predicting one BBBP probability per molecule."""

    def __init__(self, cfg: GNNConfig = GNN):
        super().__init__()
        self.cfg = cfg
        hidden = cfg.hidden_dim

        self.atom_encoder = AtomEncoder(hidden)
        # One bond encoder per layer, as in the OGB reference GNNs: each round
        # of message passing can read the bond features it needs at that depth.
        self.bond_encoders = nn.ModuleList(BondEncoder(hidden) for _ in range(cfg.num_layers))
        self.convs = nn.ModuleList(
            GINEConv(nn=_mlp(hidden, 2 * hidden, hidden), train_eps=True)
            for _ in range(cfg.num_layers)
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(cfg.num_layers))
        self.dropout = nn.Dropout(cfg.dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, batch: Batch) -> torch.Tensor:
        """Return one raw logit per graph, shape [num_graphs]."""
        h = self.atom_encoder(batch.x)

        for conv, bond_encoder, norm in zip(self.convs, self.bond_encoders, self.norms):
            edge_embedding = bond_encoder(batch.edge_attr)
            h = conv(h, batch.edge_index, edge_embedding)
            h = norm(h)
            h = torch.relu(h)
            h = self.dropout(h)

        # Graph-level readout: mean over atoms gives a size-invariant molecule
        # vector, so a large molecule is not scored differently just for being
        # large.
        pooled = global_mean_pool(h, batch.batch)
        return self.head(pooled).view(-1)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def architecture_frame(self) -> pd.DataFrame:
        """Component-by-component parameter counts for the report."""
        groups = {
            "Atom encoder (9 embedding tables)": self.atom_encoder,
            f"Bond encoders ({self.cfg.num_layers} x 3 embedding tables)": self.bond_encoders,
            f"GINEConv blocks (x{self.cfg.num_layers})": self.convs,
            "Batch-norm layers": self.norms,
            "Classification head": self.head,
        }
        rows = [
            (name, sum(p.numel() for p in module.parameters() if p.requires_grad))
            for name, module in groups.items()
        ]
        rows.append(("Total trainable parameters", self.n_parameters))
        return pd.DataFrame(rows, columns=["component", "n_parameters"])
