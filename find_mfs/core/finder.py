"""
`FormulaFinder`: mass decomposition into candidate molecular formulae.

Implements Böcker & Lipták's algorithm with an Extended Residue Table (ERT), as
in SIRIUS:
    Böcker & Lipták, "A Fast and Simple Algorithm for the Money Changing
    Problem", doi: 10.1007/s00453-007-0162-8

A finder is built once per element set (building the ERT is the expensive bit;
CHNOPS and CHNOPS+halogens ship pre-computed) and then queried many times.
`get_finder()` keeps one shared instance per element set.
"""
from __future__ import annotations

import importlib
import math
from functools import lru_cache
from typing import Iterable

import numpy as np

from ._algorithms import decompose_and_score as _decompose_and_score
from ._formula import ELECTRON_MASS, Formula, element_mass
from .ion import Ion, as_ion
from .results import FormulaSearchResults
from ..isotopes.ratios import get_m1_ratio, get_m2_direct
from ..utils.filtering import BOND_ELECTRONS, core_rdbe_is_integer
from ..utils.formulae import to_bounds_dict

# Discretization precision used by SIRIUS.
_PRECISION = 1.0 / 5963.337687

_PRECALCULATED = {
    frozenset('C H N O P S'.split()): 'ert_chnops',
    frozenset('C H N O P S Br Cl I F'.split()): 'ert_chnops_halogens',
}


class FormulaFinder:
    """
    Finds molecular formulae matching an observed m/z.

    Example:
        >>> finder = FormulaFinder('CHNOPS')
        >>> finder.find_formulae(613.2391, '[M+H]+', ppm=5, check_octet=True)
    """

    def __init__(
        self,
        elements: str | Iterable[str] = 'CHNOPS',
        use_precalculated: bool = True,
    ):
        """
        Args:
            elements: Element set, as a string ('CHNOPS') or iterable of symbols.
            use_precalculated: Load the shipped ERT when the element set is
                CHNOPS or CHNOPS+halogens, instead of building it (a few seconds).
        """
        if isinstance(elements, str):
            elements = Formula(elements).counts.keys()
        elements = {str(s) for s in elements}
        if not elements:
            raise ValueError("Empty element set")

        name = _PRECALCULATED.get(frozenset(elements)) if use_precalculated else None
        if name is not None:
            data = importlib.import_module(f'find_mfs.data.{name}').ERT_DATA
            self.symbols: list[str] = [str(s) for s in data['element_symbols']]
            self.real_masses = np.array(data['element_masses'], dtype=np.float64)
            self.integer_masses = np.array(data['element_integer_masses'], dtype=np.int64)
            self.ERT = np.ascontiguousarray(data['ert'], dtype=np.float64)
            self.precision = float(data['precision'])
            self.min_error = float(data['min_error'])
            self.max_error = float(data['max_error'])
        else:
            self._build_ert(elements)

        # Per-element coefficients reused on every query
        self._unknown_bond_e = np.array(
            [i for i, s in enumerate(self.symbols) if s not in BOND_ELECTRONS],
            dtype=np.intp,
        )
        self._rdbe_coeffs = np.array(
            [0.5 * (BOND_ELECTRONS.get(s, 2) - 2) for s in self.symbols],
            dtype=np.float64,
        )
        self._iso_m1_coeffs = np.array([get_m1_ratio(s) for s in self.symbols])
        self._iso_m2_coeffs = np.array([get_m2_direct(s) for s in self.symbols])

    @property
    def element_set(self) -> set[str]:
        return set(self.symbols)

    # --- ERT construction ---------------------------------------------------- #

    def _build_ert(self, elements: set[str]) -> None:
        """Build the Extended Residue Table from scratch (Böcker & Lipták)."""
        Formula({s: 1 for s in elements})  # validates the symbols
        self.symbols = sorted(elements, key=element_mass)
        self.real_masses = np.array([element_mass(s) for s in self.symbols])
        precision = _PRECISION

        # Discretize, then shrink the problem by the masses' GCD
        int_masses = [int(m / precision) for m in self.real_masses]
        d = 0
        for m in int_masses:
            d = math.gcd(d, m)
        precision *= d
        int_masses = [m // d for m in int_masses]

        first = int_masses[0]
        n_elem = len(int_masses)
        ert = np.full((first, n_elem), np.inf)
        ert[0, :] = 0
        for j in range(1, n_elem):
            current = int_masses[j]
            g = math.gcd(first, current)
            for p in range(g):
                if p == 0:
                    n = 0
                else:
                    # Minimum over this residue class in the previous column
                    n = np.inf
                    argmin = p
                    for i in range(p, first, g):
                        if ert[i, j - 1] < n:
                            n = ert[i, j - 1]
                            argmin = i
                    if np.isinf(n):
                        ert[p:first:g, j] = np.inf
                        continue
                    ert[argmin, j] = n
                for _ in range(1, first // g):
                    n += current
                    r = int(n % first)
                    n = min(n, ert[r, j - 1])
                    ert[r, j] = n

        rel_errors = [
            (precision * im - m) / m for im, m in zip(int_masses, self.real_masses)
        ]
        self.ERT = ert
        self.precision = precision
        self.integer_masses = np.array(int_masses, dtype=np.int64)
        self.min_error = min(0.0, *rel_errors)
        self.max_error = max(0.0, *rel_errors)

    # --- search -------------------------------------------------------------- #

    def find_formulae(
        self,
        mz: float,
        ion: Ion | str = '[M]',
        *,
        ppm: float = 5.0,
        da: float = 0.0,
        min_counts: dict[str, int] | str | None = None,
        max_counts: dict[str, int] | str | None = None,
        filter_rdbe: tuple[float, float] | None = None,
        check_octet: bool = False,
        max_results: int = 500_000,
        isotope_prefilter: np.ndarray | None = None,
        iso_prefilter_tol_rel: float = 0.5,
        iso_prefilter_tol_abs: float = 0.3,
    ) -> FormulaSearchResults:
        """
        Find formulae M such that the ion `ion` of M has m/z `mz`.

        Candidates are the neutral analyte (`candidate.formula`); the ion they
        imply is `candidate.ion_formula`. Results are sorted by |ppm error|.

        Args:
            mz: Observed m/z (a neutral mass when `ion` is '[M]').
            ion: The ion species, e.g. '[M+H]+', '[M-H]-', '[M+Na]+'. Default
                '[M]': `mz` is the neutral mass itself. Multimers ('[2M+H]+')
                are not supported: search their neutral mass with '[M]'.
            ppm: Mass tolerance in ppm.
            da: Mass tolerance in Da (of the ion's mass). The wider of the
                `ppm` and `da` windows is used.
            min_counts: Lower element bounds, as a dict ({'C': 5}) or a string
                ("C5"). In a string, unmentioned elements default to 0.
            max_counts: Upper element bounds, dict or string. In a string,
                unmentioned elements are capped at 0 ("C20H40" forbids N, O, ...),
                a bare symbol means 1, and '*' means unbounded ("C*H*O*S2").
            filter_rdbe: Keep only (min, max) ring and double bond equivalents
                (computed for the neutral M).
            check_octet: Keep only M whose ion is even-electron.
            max_results: Cap on raw decompositions. Too low and the true formula
                can be missed on large masses / wide windows.
            isotope_prefilter: Optional observed envelope (SpectrumArray). Drops
                candidates whose approximate M+1/M+2 ratios are far off, during
                decomposition. A speed gate, not scoring: for isotope scoring
                use `FormulaScorer.score(..., ms1_peaks=...)`.
            iso_prefilter_tol_rel / iso_prefilter_tol_abs: Tolerances for the
                isotope prefilter.

        Returns:
            FormulaSearchResults.
        """
        ion = as_ion(ion)
        if ion.n != 1:
            raise ValueError(
                f"Multimer ion {ion.label!r} is not supported; search the "
                f"neutral mass ion.neutral_mass(mz) with ion='[M]' instead"
            )
        if not ppm and not da:
            raise ValueError("ppm and da are both 0: no mass window to search")

        z = ion.charge
        ion_mass = abs(z) * mz if z else mz
        # Neutral-equivalent mass of the core M (electrons put back)
        core_mass = ion_mass - ion.offset + z * ELECTRON_MASS

        min_c = self._as_bounds(min_counts, default=0)
        max_c = self._as_bounds(max_counts, default=math.inf)
        min_values = np.array([min_c[s] for s in self.symbols], dtype=np.int64)
        bounds = np.array([max_c[s] for s in self.symbols], dtype=np.float64) - min_values

        # The window is set on the ion's mass, so |error_ppm| <= ppm exactly.
        # Applied to the core's mass, then shifted by what min_counts account for.
        window = max(ion_mass * ppm / 1e6, da)
        lo, hi = core_mass - window, core_mass + window
        floor_mass = float(np.dot(min_values, self.real_masses))
        min_mass, max_mass = lo - floor_mass, hi - floor_mass
        if max_mass > 0:
            bounds = np.minimum(bounds, np.floor(max_mass / self.real_masses))
        min_int = max(0, math.ceil((1 + self.min_error) * max(0.0, min_mass) / self.precision))
        max_int = max(min_int, math.floor((1 + self.max_error) * max(0.0, max_mass) / self.precision))

        # RDBE / octet filtering runs inside the kernel when every element has a
        # known valence; otherwise afterwards.
        core_integer = core_rdbe_is_integer(ion)
        wants_validation = filter_rdbe is not None or check_octet
        in_kernel = wants_validation and len(self._unknown_bond_e) == 0
        rdbe_min, rdbe_max = filter_rdbe if filter_rdbe is not None else (-np.inf, np.inf)

        iso = self._iso_prefilter_ratios(isotope_prefilter)
        zeros = np.zeros(len(self.symbols))

        raw = _decompose_and_score(
            self.ERT, self.integer_masses, self.real_masses, bounds, min_values,
            min_int, max_int, lo, hi,
            z * ELECTRON_MASS, max_results,
            self._rdbe_coeffs,
            float(rdbe_min) if in_kernel else -np.inf,
            float(rdbe_max) if in_kernel else np.inf,
            check_octet and in_kernel,
            core_integer,
            in_kernel,
            iso is not None,
            self._iso_m1_coeffs if iso is not None else zeros,
            self._iso_m2_coeffs if iso is not None else zeros,
            iso[0] if iso is not None else 0.0,
            iso[1] if iso is not None else 0.0,
            iso_prefilter_tol_rel,
            iso_prefilter_tol_abs,
            ion_mass,
            ion.offset,
            True,
        )

        if len(self._unknown_bond_e):
            # RDBE is undefined for elements without a known valence
            unknown = np.any(raw['counts'][:, self._unknown_bond_e] != 0, axis=1)
            raw['rdbe'][unknown] = np.nan
            if wants_validation:
                rdbe = raw['rdbe']
                keep = (rdbe >= rdbe_min) & (rdbe <= rdbe_max)  # NaN fails
                if check_octet:
                    keep &= _is_integer(rdbe) == core_integer
                raw = {k: v[keep] for k, v in raw.items()}

        return FormulaSearchResults(
            counts=raw['counts'],
            symbols=self.symbols,
            ion_mass=raw['exact_masses'],
            error_ppm=raw['error_ppm'],
            error_da=raw['error_da'],
            rdbe=raw['rdbe'],
            ions=[ion],
            query_mz=mz,
            query_params={
                'mz': mz, 'ion': ion, 'ppm': ppm, 'da': da,
                'min_counts': min_counts, 'max_counts': max_counts,
                'filter_rdbe': filter_rdbe, 'check_octet': check_octet,
                'max_results': max_results,
            },
        )

    def _as_bounds(self, counts, default: float) -> dict[str, float]:
        """min_counts/max_counts (dict, string or None) -> {symbol: bound}."""
        out = {s: default for s in self.symbols}
        if counts is None:
            return out
        if isinstance(counts, str):
            counts = to_bounds_dict(counts, elements=self.symbols)
        for s, c in counts.items():
            if s not in out:
                if c:
                    raise ValueError(
                        f"Element {s!r} is not in this finder's set {self.symbols}"
                    )
                continue
            if default == 0 and c == math.inf:
                c = 0  # '*' as a minimum means no minimum
            out[s] = c
        return out

    @staticmethod
    def _iso_prefilter_ratios(envelope) -> tuple[float, float] | None:
        """Observed (M+1/M0, M+2/M0) from an envelope, or None if unusable."""
        if envelope is None:
            return None
        mz, intsy = envelope['mz'], envelope['intsy']
        # Lowest-mass peak is M0: the tallest may be M+1 for large molecules
        mono = np.argmin(mz)
        delta = mz - mz[mono]
        m1 = intsy[(delta >= 0.9) & (delta <= 1.1)]
        m2 = intsy[(delta >= 1.9) & (delta <= 2.1)]
        m1_ratio = m1[-1] / intsy[mono] if len(m1) else 0.0
        m2_ratio = m2[-1] / intsy[mono] if len(m2) else 0.0
        return (m1_ratio, m2_ratio) if m1_ratio > 0 else None


def _is_integer(rdbe: np.ndarray) -> np.ndarray:
    return (np.rint(2.0 * np.nan_to_num(rdbe)).astype(np.int64) & 1) == 0


# --- shared finder cache ----------------------------------------------------- #
# One FormulaFinder per element set. The key is order-independent, so 'CHNOPS'
# and ['C','H','N','O','P','S'] share an instance.

@lru_cache(maxsize=None)
def _build_finder(key: frozenset, use_precalculated: bool) -> FormulaFinder:
    return FormulaFinder(sorted(key), use_precalculated=use_precalculated)


def get_finder(
    elements: str | Iterable[str] = 'CHNOPS',
    *,
    use_precalculated: bool = True,
) -> FormulaFinder:
    """
    A shared, cached FormulaFinder for an element set. Treat it as read-only.

    Example:
        >>> get_finder('CHNOPS') is get_finder(['C', 'H', 'N', 'O', 'P', 'S'])
        True
    """
    if isinstance(elements, str):
        elements = Formula(elements).counts.keys()
    return _build_finder(frozenset(str(s) for s in elements), use_precalculated)


get_finder.cache_clear = _build_finder.cache_clear
get_finder.cache_info = _build_finder.cache_info
