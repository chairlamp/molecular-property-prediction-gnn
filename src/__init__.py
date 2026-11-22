"""BBBP molecular property prediction with graph neural networks.

Module map:
    config    - seeds, paths, hyperparameters (one source of truth)
    chem      - RDKit primitives: canonical SMILES, scaffolds, fingerprints
    data      - dataset loading, quality control, deduplication
    features  - categorical atom/bond encoders
    batching  - DataLoader construction and batch integrity checks
    splits    - stratified random and Bemis-Murcko scaffold splits
    baseline  - Morgan fingerprint + logistic regression
    model     - GINEConv message-passing network
    train     - training loop, early stopping, threshold freezing
    evaluate  - metrics, threshold selection, comparison table
    errors    - false positives/negatives and Tanimoto neighbours
    viz       - every figure
    pipeline  - composition of the above into the required experiments
"""

__all__ = [
    "batching",
    "baseline",
    "chem",
    "config",
    "data",
    "errors",
    "evaluate",
    "features",
    "model",
    "pipeline",
    "splits",
    "train",
    "viz",
]
