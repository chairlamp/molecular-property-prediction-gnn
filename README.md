# Molecular Property Prediction with Graph Neural Networks (BBBP)

Blood-Brain Barrier Penetration prediction: a bond-aware graph neural network compared against a
Morgan-fingerprint baseline, under both a stratified random split and a Bemis-Murcko scaffold split.

The pipeline lives in `src/` (one module per responsibility) and `notebook.ipynb` is the executed record that
calls it. This is an educational experiment on a public benchmark, **not** a drug-development or clinical
decision tool.

## Run order

```bash
# 1. Create the environment (Python 3.11; torch has no 3.14 wheels yet)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the notebook end to end
jupyter lab notebook.ipynb          # interactive: Kernel > Restart & Run All

# or headless, writing outputs back into the file:
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Run from the **project root**, so that `from src import ...` resolves and `data/` lands in the right place.
The first cell of the notebook inserts the working directory on `sys.path`, so no installation step or
`PYTHONPATH` is needed.

To run everything as a script instead of a notebook:

```python
from src import pipeline
graphs, table, report = pipeline.build_dataset()
splits = pipeline.build_splits(table)
experiments = pipeline.run_experiments(graphs, table, report, splits)
print(experiments.comparison().to_string(index=False))
```

## Data

The BBBP dataset is downloaded and cached automatically by the PyTorch Geometric `MoleculeNet` loader into
`data/MoleculeNet/` on first run, which needs an internet connection. Later runs read the cache. No CSV or
label file needs to be supplied or submitted, and `data/` is in `.gitignore`.

## Runtime

About 2 minutes in total on a CPU laptop: ~70 s for the six GNN runs (3 seeds x 2 splits) plus the two
baselines, and the rest in RDKit fingerprinting and figures. The code selects CUDA when present but otherwise
uses **CPU deliberately** - BBBP molecules are small (median 23 atoms), so kernel-launch overhead dominates
and Apple MPS measured ~36x slower than CPU on this workload.

## Reproducibility

Fixed seed **42** for the random split, the baseline and dataset preparation; GNN seeds **0, 1, 2**. Every
hyperparameter is in [`src/config.py`](src/config.py), the single source of truth.

Re-executing the notebook reproduces it **byte for byte**, apart from the wall-clock timestamps Jupyter
records: two consecutive full runs produced identical outputs, including identical rendered figures. So
`git diff notebook.ipynb` after a re-run shows timing metadata and nothing else, which makes "re-run it and
compare" a usable check rather than a wall of noise.

The scaffold split is also seeded: scaffold groups larger than half a held-out subset go to training, and the
remaining groups are shuffled under seed 42 before filling train, validation and test (Yang et al., 2019).
Ordering scaffold groups purely by size instead is deterministic but degenerate on BBBP - the test subset
comes out 100% positive and ROC-AUC is undefined. `scaffold_split(..., balanced=False)` reproduces that
failure, which Section C of the notebook shows.

## Module map

| File | Responsibility |
|---|---|
| [`src/config.py`](src/config.py) | seeds, paths and every hyperparameter |
| [`src/chem.py`](src/chem.py) | RDKit primitives: canonical SMILES, Bemis-Murcko scaffolds, Morgan fingerprints, Tanimoto |
| [`src/data.py`](src/data.py) | dataset loading, quality control, deduplication, size summaries |
| [`src/features.py`](src/features.py) | trainable embedding encoders for the 9 atom and 3 bond categorical columns |
| [`src/batching.py`](src/batching.py) | DataLoader construction, batch description, integrity checks |
| [`src/splits.py`](src/splits.py) | stratified random and scaffold splits, verification, leakage measurement |
| [`src/baseline.py`](src/baseline.py) | Morgan/ECFP + logistic regression, validation-only selection |
| [`src/model.py`](src/model.py) | GINEConv network, graph pooling, classification head |
| [`src/train.py`](src/train.py) | training loop, early stopping, threshold freezing, multi-seed runs |
| [`src/evaluate.py`](src/evaluate.py) | the six metrics, threshold selection, comparison table |
| [`src/errors.py`](src/errors.py) | false positives/negatives with nearest training neighbours |
| [`src/viz.py`](src/viz.py) | every figure |
| [`src/pipeline.py`](src/pipeline.py) | composition of the above into the required experiments |

## Method summary

- **Quality control.** The source file has 2,050 rows; the PyG loader itself drops 11 molecules RDKit cannot
  sanitize, leaving 2,039. Canonicalization finds 60 molecules occurring more than once (64 redundant
  records), of which 10 groups disagree on the label and are dropped entirely. **1,965 molecules** are
  retained, 76.3% positive.
- **Encoding.** Atom and bond features are integer *category codes*, never treated as continuous. Each column
  gets its own trainable embedding table and the results are summed (the OGB reference encoding).
- **Model.** Atom/bond encoders -> 3 GINEConv blocks with batch norm, ReLU and dropout -> global mean pooling
  -> MLP head -> one logit per molecule. 242,564 trainable parameters. Bond features enter the message itself.
- **Selection discipline.** Hyperparameters and the decision threshold are chosen on validation only
  (ROC-AUC for selection, F1 for the threshold), then frozen. Each test subset is scored exactly once.

## Results

Test-set metrics; GNN values are mean +/- sd over 3 seeds.

| Model | Split | ROC-AUC | PR-AUC | Accuracy | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|---|---|
| Fingerprint + LR | random | 0.889 | 0.951 | 0.878 | 0.960 | 0.614 | 0.923 |
| Fingerprint + LR | scaffold | 0.833 | 0.951 | 0.767 | 0.769 | 0.759 | 0.844 |
| GNN (GINEConv) | random | 0.894 ± 0.006 | 0.962 ± 0.001 | 0.855 ± 0.011 | 0.939 ± 0.032 | 0.586 ± 0.086 | 0.908 ± 0.008 |
| GNN (GINEConv) | scaffold | 0.888 ± 0.024 | 0.968 ± 0.010 | 0.848 ± 0.024 | 0.883 ± 0.027 | 0.691 ± 0.011 | 0.905 ± 0.016 |

Under the random split the two models are indistinguishable on ROC-AUC, so the GNN does not earn its
complexity there. Under the scaffold split the baseline falls by ~0.06 while the GNN holds its mean but widens
its seed spread. The supported claim is therefore narrow: the learned representation degrades less when the
test chemistry is genuinely new - not that a GNN must outperform a fingerprint model.

Test molecules sit much closer to training data under the random split (median max Tanimoto 0.56, 58% above
0.5) than under the scaffold split (0.33, 29%), which is the leakage that makes a random split optimistic.

## Files

```
├── notebook.ipynb      # executed report: Sections A-G with outputs
├── README.md
├── requirements.txt
├── .gitignore          # excludes data/, .venv/, artifacts/
├── src/                # the pipeline (see module map)
└── data/               # created on first run, not committed
```

## References

Wu et al. (2018) *Chem. Sci.* 9(2) 513-530 · Martins et al. (2012) *JCIM* 52(6) 1686-1697 ·
Fey & Lenssen (2019) *ICLR Workshop on Representation Learning on Graphs and Manifolds* ·
Bemis & Murcko (1996) *J. Med. Chem.* 39(15) 2887-2893 · Hu et al. (2020) *ICLR* (GINEConv, atom/bond
encoders) · Yang et al. (2019) *JCIM* 59(8) 3370-3388 (balanced scaffold split) ·
Landrum et al. (2016) RDKit, https://www.rdkit.org/
