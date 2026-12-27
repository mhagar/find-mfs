"""
find_mfs: molecular formulae from mass spectrometry data.

Mass decomposition (Böcker & Lipták's algorithm, as in SIRIUS), chemical
validation, and ranking by a stacked log-posterior (chemical prior, isotope
pattern, mass error, MS2).
"""

from importlib.metadata import version as _version

__version__ = _version("find-mfs")
__author__ = "Mostafa Hagar"

# Core types
from .core import (
    Formula, Ion, FormulaFinder, get_finder, FormulaCandidate, FormulaSearchResults,
)
from .annotate import (
    annotate, AnnotateCtx, Annotation, DEFAULT_IONS, DEFAULT_MAX_COUNTS,
    resolve_search_bounds,
)

# Isotope envelope simulation
from .isotopes.envelope import get_isotope_envelope

# Spectrum grouping + mass-difference network
from .spectra import (
    GroupedSpectrum, NoiseThreshold, group_signals, ION_VOCAB, solve_for_base,
)

# Scoring
from .scoring import FormulaScorer

# Utility funcs
from .utils.filtering import passes_octet_rule, get_rdbe


def find_chnops(
    mz: float,
    ion: Ion | str = '[M]',
    **kwargs,
) -> FormulaSearchResults:
    """
    Find CHNOPS formulae for an m/z: shorthand for
    `get_finder('CHNOPS').find_formulae(mz, ion, **kwargs)`.

    Example:
        >>> find_chnops(613.2391, '[M+H]+', ppm=5, check_octet=True,
        ...             filter_rdbe=(0, 20), max_counts='C*H*N*O*P0S2')
    """
    return get_finder('CHNOPS').find_formulae(mz, ion, **kwargs)


__all__ = [
    # Core types
    "Formula",
    "Ion",
    "FormulaFinder",
    "get_finder",
    "FormulaCandidate",
    "FormulaSearchResults",
    "find_chnops",

    # Annotation
    "annotate",
    "AnnotateCtx",
    "Annotation",
    "DEFAULT_IONS",
    "DEFAULT_MAX_COUNTS",
    "resolve_search_bounds",

    # Isotope envelope simulation
    "get_isotope_envelope",

    # Scoring
    "FormulaScorer",

    # Spectrum grouping + mass-difference network
    "GroupedSpectrum",
    "NoiseThreshold",
    "group_signals",
    "ION_VOCAB",
    "solve_for_base",

    # Utilities
    "passes_octet_rule",
    "get_rdbe",
]
