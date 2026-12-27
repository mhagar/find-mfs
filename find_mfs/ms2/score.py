"""
Raw MS2 reranker logits for a set of candidate formulae.

Chains the pieces in this package: assign subformulae to the MS2 peaks under
each candidate root, featurize, and run the reranker.

## Why this returns logits and not log P(formula | MS2)

MistNet is trained with a softmax-over-candidates NLL, so `softmax(logits)`
genuinely is `P(formula | MS2)` -- but only relative to the candidate set the
softmax ran over. That makes the normalized value set-dependent: it cannot be
cached per formula, and is only valid for a given *set* of mf candidates

So the split is:

* **here**: the per-candidate logit, which is meaningful on its own and stays
  valid through sorting and filtering. Stored in `results.scores['ms2_logit']`.
* **`FormulaSearchResults.ms2_loglik()`**: the normalization, recomputed over
  whatever candidates are currently present

## Cost

~O(n_candidates) network evaluations with an O(peaks^2) constant, which is
far more expensive than the chem / mass / isotope terms. Callers should gate it
to the top candidates under the cheap terms
(see `ms2_top_n` in `find_mfs.scoring.FormulaScorer.score`).
"""

from __future__ import annotations

import numpy as np

from find_mfs.spectra import build_spectrum, SpectrumArray

from .assign import assign_spectrum_batch
from .featurize import Featurizer, score_candidates
from ..core._formula import Formula
from ..core.ion import Ion
from .tables import ION_LST, ION_TO_MASS

# (find-mfs adduct, charge) -> MIST-CF ion string. The reranker's ion one-hot is
# a fixed 7-ion positive-mode vocabulary, so candidates outside it (notably all
# of negative mode) simply get no MS2 term.
_MIST_IONS = {Ion(s): s for s in ION_LST}


def resolve_ion(ion: Ion) -> str | None:
    """
    The reranker's ion string for `ion`, or None.

    None means the reranker has no column for this ion and the candidate simply
    gets no MS2 term -- it is not an error.

    A +zH ion ([M+2H]2+) is scored as the [M+H]+ of the same formula: the
    reranker is z=1 only (score its precursor at `as_protonated_mz`).
    """
    if ion.n == 1 and ion.charge > 1 and ion.delta == {'H': ion.charge}:
        return "[M+H]+"
    return _MIST_IONS.get(ion)


def as_protonated_mz(mz: float, charge: int) -> float:
    """The [M+H]+ m/z of an [M+zH]z+ ion observed at `mz`."""
    return charge * mz - (charge - 1) * ION_TO_MASS["[M+H]+"]


_HALOGENS = ('F', 'Cl', 'Br', 'I')


def ms2_logits(
    model,
    counts: np.ndarray,
    symbols: list[str],
    ion: Ion,
    ms2_peaks: SpectrumArray,
    *,
    precursor_mz: float,
    instrument: str = "unknown",
    frag_ppm: float = 10.0,
    batch_size: int = 256,
    check_octet: bool = True,
) -> np.ndarray:
    """
    MistNet's logit for each candidate: the MS2 model contract (see
    `FormulaScorer`), implemented for a `MistNetNumpy`.

    These are *unnormalized*; `FormulaSearchResults.ms2_loglik()` normalizes
    them over the current candidate set (see the module docstring).

    Args:
        model: a `MistNetNumpy`.
        counts: (N, E) neutral candidate formulae, columns `symbols`.
        symbols: element symbol per column of `counts`.
        ion: the candidates' ion. Outside MistNet's vocabulary -> all NaN.
        ms2_peaks: SpectrumArray of MS2 peaks, already de-isotoped and
            precursor-cropped; sorted and base-peak normalized here.
        precursor_mz: observed precursor m/z. Only affects the result when the
            checkpoint was trained with `cls_mass_diff`.
        instrument: instrument name for the one-hot (see `INSTRUMENT_TO_TYPE`).
        frag_ppm: fragment mass tolerance for subformula assignment.
        batch_size: candidates per forward pass.
        check_octet: apply the octet rule to candidate subformulae.

    Returns:
        Array aligned to the rows of `counts`.
    """
    out = np.full(len(counts), np.nan)
    mist_ion = resolve_ion(ion)
    if mist_ion is None or not len(counts):
        return out
    if ion.charge > 1:
        precursor_mz = as_protonated_mz(precursor_mz, ion.charge)

    formulae = [Formula.from_counts(symbols, row).formula for row in counts.tolist()]
    # dict.fromkeys dedups while preserving order; the assigner needs unique roots
    unique = list(dict.fromkeys(formulae))
    halogen_cols = [j for j, s in enumerate(symbols) if s in _HALOGENS]
    use_halogens = bool(halogen_cols) and bool(counts[:, halogen_cols].any())

    # Rebuild through build_spectrum to sort + base-peak-normalize + drop zeros
    spec = build_spectrum(ms2_peaks['mz'], ms2_peaks['intsy'])
    assignments = assign_spectrum_batch(
        spec, unique, mist_ion,
        use_halogens=use_halogens,
        frag_ppm=frag_ppm,
        check_octet=check_octet,
    )

    feat = Featurizer.from_model(model)
    cands = [
        feat.candidate(
            assignments[f], parentmass=precursor_mz, instrument=instrument, name=f
        )
        for f in unique
    ]
    by_formula = dict(zip(unique, score_candidates(model, cands, batch_size=batch_size)))
    out[:] = [by_formula[f] for f in formulae]
    return out
