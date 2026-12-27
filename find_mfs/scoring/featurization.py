"""
Contains functions for featurizing formulae for
the chemical prior GMM
"""
from __future__ import annotations

import numpy as np
from ..core._formula import Formula
from ..utils.filtering import get_rdbe

# Feature layout (order matters, must match featurize_formula() )
RATIO_FEATURES = ('H', 'O')                    # X/C ratio
COUNT_FEATURES = ('N', 'S', 'P', 'Cl', 'Br', 'I')  # ele counts
# + RDBE, RDBE/C, n_heteroatom_types  (3 extra)
N_FEATURES = len(RATIO_FEATURES) + len(COUNT_FEATURES) + 3

# Column indices of corresponding to halogen count
ROUTING_HALOGENS = ('Cl', 'Br', 'I')
HALOGEN_COLS = tuple(
    len(RATIO_FEATURES) + COUNT_FEATURES.index(h) for h in ROUTING_HALOGENS
)

_HETEROATOMS = {'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'Se', 'Si', 'B'}


def featurize_formula(
        formula: Formula
) -> np.ndarray | None:
    """
    Convert a Formula into a GMM feature vector
    Returns None without carbon (no ratios) or with an element of unknown
    valence (no RDBE); `log_prior` gives those the floor value.
    """
    elem_counts = formula.counts
    c_count = elem_counts.get('C', 0)
    rdbe = get_rdbe(formula)
    if c_count == 0 or rdbe is None:
        return None

    feats = np.empty(N_FEATURES, dtype=np.float64)
    i = 0

    # Ratio features (X / C)
    for elem in RATIO_FEATURES:
        feats[i] = elem_counts.get(elem, 0) / c_count
        i += 1

    # Count features
    for elem in COUNT_FEATURES:
        feats[i] = elem_counts.get(elem, 0)
        i += 1

    # RDBE
    feats[i] = rdbe
    i += 1

    # RDBE / C
    feats[i] = rdbe / c_count
    i += 1

    # Number of distinct heteroatom types
    feats[i] = sum(1 for e in _HETEROATOMS if elem_counts.get(e, 0) > 0)

    return feats


def contains_halogen(
        feature: np.ndarray,
) -> bool:
    return bool(np.any(feature[list(HALOGEN_COLS)] > 0))

def split_matrix_by_halogen(
        feature_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Given a matrix of featurized formulae, separates it
    into two matrices (halofree, halogen)
    """
    halo_mask = feature_matrix[:, list(HALOGEN_COLS)].sum(axis=1) > 0
    return (
        feature_matrix[~halo_mask],
        feature_matrix[halo_mask],
    )
