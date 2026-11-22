"""Error cases and Tanimoto nearest-neighbour analysis (Section 3G)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .chem import morgan_bitvect, tanimoto
from .evaluate import EvalResult
from .splits import Split

FALSE_POSITIVE = "false positive"
FALSE_NEGATIVE = "false negative"


@dataclass
class ErrorCase:
    """One misclassified test molecule and its closest training analogue."""

    kind: str
    test_index: int
    test_smiles: str
    test_label: int
    test_probability: float
    neighbour_index: int
    neighbour_smiles: str
    neighbour_label: int
    neighbour_probability: float
    tanimoto_similarity: float


def _nearest_training_neighbour(
    query_smiles: str, train_smiles: list[str]
) -> tuple[int, float]:
    """Position within `train_smiles` of the most Tanimoto-similar molecule."""
    query_fp = morgan_bitvect(query_smiles)
    reference_fps = [morgan_bitvect(s) for s in train_smiles]
    similarities = tanimoto(query_fp, reference_fps)
    best = int(np.argmax(similarities))
    return best, float(similarities[best])


def collect_error_cases(
    table: pd.DataFrame,
    split: Split,
    result: EvalResult,
    train_probabilities: np.ndarray | None = None,
    n_per_kind: int = 2,
) -> list[ErrorCase]:
    """Most confident false positives and false negatives, with neighbours.

    The test subset is iterated in the same order the loader produced, so
    `result.y_prob[i]` belongs to `split.test[i]`. Errors are ranked by model
    confidence, because a confident mistake is the informative kind.
    """
    predictions = (result.y_prob >= result.threshold).astype(int)
    truth = result.y_true.astype(int)

    false_positive_positions = np.where((truth == 0) & (predictions == 1))[0]
    false_negative_positions = np.where((truth == 1) & (predictions == 0))[0]

    # Most confident first: highest probability for a FP, lowest for a FN.
    false_positive_positions = false_positive_positions[
        np.argsort(-result.y_prob[false_positive_positions])
    ][:n_per_kind]
    false_negative_positions = false_negative_positions[
        np.argsort(result.y_prob[false_negative_positions])
    ][:n_per_kind]

    train_smiles = list(table.loc[split.train, "canonical_smiles"])
    train_labels = table.loc[split.train, "label"].to_numpy()

    cases: list[ErrorCase] = []
    for kind, positions in (
        (FALSE_POSITIVE, false_positive_positions),
        (FALSE_NEGATIVE, false_negative_positions),
    ):
        for position in positions:
            table_index = int(split.test[position])
            smiles = table.at[table_index, "canonical_smiles"]
            neighbour_position, similarity = _nearest_training_neighbour(smiles, train_smiles)

            neighbour_probability = float("nan")
            if train_probabilities is not None and len(train_probabilities):
                neighbour_probability = float(train_probabilities[neighbour_position])

            cases.append(
                ErrorCase(
                    kind=kind,
                    test_index=table_index,
                    test_smiles=smiles,
                    test_label=int(truth[position]),
                    test_probability=float(result.y_prob[position]),
                    neighbour_index=int(split.train[neighbour_position]),
                    neighbour_smiles=train_smiles[neighbour_position],
                    neighbour_label=int(train_labels[neighbour_position]),
                    neighbour_probability=neighbour_probability,
                    tanimoto_similarity=similarity,
                )
            )
    return cases


def error_frame(cases: list[ErrorCase]) -> pd.DataFrame:
    """Tabular view of the error cases for the report."""
    frame = pd.DataFrame([asdict(case) for case in cases])
    if frame.empty:
        return frame
    for column in ("test_probability", "neighbour_probability", "tanimoto_similarity"):
        frame[column] = frame[column].round(3)
    return frame


def similarity_to_training(
    table: pd.DataFrame, split: Split, subset: str = "test"
) -> np.ndarray:
    """Maximum Tanimoto similarity from each subset molecule to any training one.

    Comparing this distribution between the random and scaffold splits
    quantifies the analogue leakage that makes a random split optimistic.
    """
    train_fps = [morgan_bitvect(s) for s in table.loc[split.train, "canonical_smiles"]]
    target_indices = split.subsets()[subset]
    return np.asarray(
        [
            float(tanimoto(morgan_bitvect(smiles), train_fps).max())
            for smiles in table.loc[target_indices, "canonical_smiles"]
        ]
    )
