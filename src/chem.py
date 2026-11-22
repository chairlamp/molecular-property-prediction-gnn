"""RDKit primitives used across the pipeline.

Every cheminformatics operation the project needs lives here: SMILES
canonicalization, Bemis-Murcko scaffolds and Morgan fingerprints. Keeping them
in one module means the baseline, the splits and the error analysis all compute
them identically.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from .config import FINGERPRINT, FingerprintConfig

# RDKit prints parse failures to stderr; we count them explicitly instead.
RDLogger.DisableLog("rdApp.*")

# Sentinel scaffold for molecules with no ring system (Bemis-Murcko is empty).
ACYCLIC_SCAFFOLD = "<acyclic>"


def to_mol(smiles: str) -> Chem.Mol | None:
    """Parse SMILES, returning None when RDKit rejects it."""
    if not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def canonical_smiles(smiles: str) -> str | None:
    """Canonical isomeric SMILES, or None if the string cannot be parsed.

    Canonicalization is what lets us detect the same molecule written two
    different ways, which a raw string comparison would miss.
    """
    mol = to_mol(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES for a molecule.

    Acyclic molecules have an empty Bemis-Murcko framework. They are mapped to
    a single sentinel group so that they are never split across subsets, which
    keeps the scaffold split's "same scaffold, same subset" guarantee total.
    """
    mol = to_mol(smiles)
    if mol is None:
        return ACYCLIC_SCAFFOLD
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold if scaffold else ACYCLIC_SCAFFOLD


def _generator(cfg: FingerprintConfig):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=cfg.radius,
        fpSize=cfg.n_bits,
        includeChirality=cfg.use_chirality,
    )


def morgan_bitvect(smiles: str, cfg: FingerprintConfig = FINGERPRINT):
    """Morgan fingerprint as an RDKit bit vector (for Tanimoto similarity)."""
    mol = to_mol(smiles)
    if mol is None:
        raise ValueError(f"cannot fingerprint unparseable SMILES: {smiles!r}")
    return _generator(cfg).GetFingerprint(mol)


def morgan_matrix(smiles_list: list[str], cfg: FingerprintConfig = FINGERPRINT) -> np.ndarray:
    """Stack Morgan fingerprints into a dense (n_molecules, n_bits) array."""
    generator = _generator(cfg)
    rows = []
    for smiles in smiles_list:
        mol = to_mol(smiles)
        if mol is None:
            raise ValueError(f"cannot fingerprint unparseable SMILES: {smiles!r}")
        rows.append(generator.GetFingerprintAsNumPy(mol))
    return np.asarray(rows, dtype=np.float32)


def tanimoto(query_fp, reference_fps: list) -> np.ndarray:
    """Tanimoto similarity of one fingerprint against many."""
    return np.asarray(
        DataStructs.BulkTanimotoSimilarity(query_fp, reference_fps), dtype=np.float64
    )
