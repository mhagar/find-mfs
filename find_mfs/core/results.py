"""
`FormulaSearchResults`: candidate formulae for one query, stored as columns.

Everything is numpy arrays (element counts, masses, errors, RDBE, scores), so
sorting and filtering are array operations. `FormulaCandidate` objects are built
only when a row is accessed (indexing, iteration).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator, overload

import numpy as np

from ._formula import ELECTRON_MASS, Formula
from .ion import Ion
from ..utils.filtering import core_rdbe_is_integer
from ..utils.table import render_dataframe, render_table

if TYPE_CHECKING:
    import pandas as pd

# Per-candidate score columns, filled by `FormulaScorer.score()`. NaN = unscored.
SCORE_COLUMNS = ('chem_logprior', 'iso_loglik', 'mass_loglik', 'ms2_logit', 'log_posterior')


@dataclass(slots=True)
class FormulaCandidate:
    """
    One candidate: a read-only snapshot of a row of `FormulaSearchResults`.

    Attributes:
        formula: The neutral analyte M.
        ion: The ion species it was searched as.
        ion_formula: The ion itself (M plus/minus the ion's atoms, charged), used
            for isotope simulation. None if the ion removes atoms M lacks.
        error_ppm / error_da: Theoretical minus observed, on the ion's mass.
        rdbe: Ring and double bond equivalents of M (None if undefined).
        chem_logprior, iso_loglik, mass_loglik, ms2_logit, log_posterior:
            Score terms (None until scored). `log_posterior` holds the
            per-candidate terms only; the MS2 term depends on the whole
            candidate set, see `FormulaSearchResults.log_posterior()`.
    """
    formula: Formula
    ion: Ion
    ion_formula: Formula | None
    error_ppm: float
    error_da: float
    rdbe: float | None
    chem_logprior: float | None = None
    iso_loglik: float | None = None
    mass_loglik: float | None = None
    ms2_logit: float | None = None
    log_posterior: float | None = None


class FormulaSearchResults:
    """
    Candidate formulae for one query, as columns.

    Attributes:
        counts: (N, E) element counts of the neutral analyte, columns `symbols`.
        symbols: Element symbol per column of `counts`.
        ion_mass: (N,) theoretical mass of each candidate's ion.
        error_ppm, error_da: (N,) theoretical minus observed.
        rdbe: (N,) RDBE of the analyte (NaN if undefined).
        ions: Distinct ions in the set; `ion_idx` (N,) indexes into it.
        scores: {column: (N,) float array} for the `SCORE_COLUMNS` that have
            been computed (NaN where a candidate was not scored).
        query_mz: The queried m/z.
        query_params: The search arguments.

    Example:
        >>> results = finder.find_formulae(180.063, '[M]', ppm=5)
        >>> results[0].formula
        >>> results.filter_by_rdbe(0, 10).to_dataframe()
    """

    def __init__(
        self,
        counts: np.ndarray,
        symbols: list[str],
        ion_mass: np.ndarray,
        error_ppm: np.ndarray,
        error_da: np.ndarray,
        rdbe: np.ndarray,
        ions: list[Ion],
        query_mz: float,
        ion_idx: np.ndarray | None = None,
        scores: dict[str, np.ndarray] | None = None,
        query_params: dict | None = None,
    ):
        self.counts = counts
        self.symbols = list(symbols)
        self.ion_mass = ion_mass
        self.error_ppm = error_ppm
        self.error_da = error_da
        self.rdbe = rdbe
        self.ions = list(ions)
        self.ion_idx = (
            np.zeros(len(counts), dtype=np.intp) if ion_idx is None else ion_idx
        )
        self.scores = {} if scores is None else scores
        self.query_mz = query_mz
        self.query_params = {} if query_params is None else query_params

    # --- construction -------------------------------------------------------- #

    @classmethod
    def concat(cls, results: list[FormulaSearchResults]) -> FormulaSearchResults:
        """
        Merge searches of the same m/z (e.g. one per ion) into one candidate set,
        so they can be ranked against each other.

        `query_params` keeps the keys every input agreed on, plus `merged_from`.

        Raises:
            ValueError: If `results` is empty or the searches have different m/z.
        """
        if not results:
            raise ValueError("concat() needs at least one FormulaSearchResults")
        if len({round(r.query_mz, 6) for r in results}) > 1:
            raise ValueError(
                "cannot concat searches of different m/z "
                f"({sorted({r.query_mz for r in results})})"
            )

        symbols = list(dict.fromkeys(s for r in results for s in r.symbols))
        ions = list(dict.fromkeys(i for r in results for i in r.ions))
        counts, ion_idx = [], []
        for r in results:
            c = np.zeros((len(r), len(symbols)), dtype=np.int32)
            c[:, [symbols.index(s) for s in r.symbols]] = r.counts
            counts.append(c)
            remap = np.array([ions.index(i) for i in r.ions], dtype=np.intp)
            ion_idx.append(remap[r.ion_idx])

        score_names = [k for k in SCORE_COLUMNS if any(k in r.scores for r in results)]
        scores = {
            k: np.concatenate([r.scores.get(k, np.full(len(r), np.nan)) for r in results])
            for k in score_names
        }

        params = [r.query_params for r in results]
        shared = {
            k: v for k, v in params[0].items()
            if all(k in p and p[k] == v for p in params)
        }
        shared['merged_from'] = params

        return cls(
            counts=np.concatenate(counts),
            symbols=symbols,
            ion_mass=np.concatenate([r.ion_mass for r in results]),
            error_ppm=np.concatenate([r.error_ppm for r in results]),
            error_da=np.concatenate([r.error_da for r in results]),
            rdbe=np.concatenate([r.rdbe for r in results]),
            ions=ions,
            ion_idx=np.concatenate(ion_idx),
            scores=scores,
            query_mz=results[0].query_mz,
            query_params=shared,
        )

    def take(self, idx) -> FormulaSearchResults:
        """New results holding the rows `idx` (index array, slice or boolean mask)."""
        return FormulaSearchResults(
            counts=self.counts[idx],
            symbols=self.symbols,
            ion_mass=self.ion_mass[idx],
            error_ppm=self.error_ppm[idx],
            error_da=self.error_da[idx],
            rdbe=self.rdbe[idx],
            ions=self.ions,
            ion_idx=self.ion_idx[idx],
            scores={k: v[idx] for k, v in self.scores.items()},
            query_mz=self.query_mz,
            query_params=self.query_params,
        )

    # --- access -------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.counts)

    def __iter__(self) -> Iterator[FormulaCandidate]:
        return (self._candidate(i) for i in range(len(self)))

    @overload
    def __getitem__(self, idx: int) -> FormulaCandidate: ...
    @overload
    def __getitem__(self, idx: slice | np.ndarray) -> FormulaSearchResults: ...

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            n = len(self)
            if not -n <= idx < n:
                raise IndexError(f"index {idx} out of range for {n} candidates")
            return self._candidate(int(idx) % n)
        return self.take(idx)

    def formulas(self) -> list[Formula]:
        """The neutral analyte formula of every candidate."""
        return [
            Formula.from_counts(self.symbols, row, 0, None)
            for row in self.counts.tolist()
        ]

    def ion_of(self, i: int) -> Ion:
        return self.ions[self.ion_idx[i]]

    def ion_formula(self, i: int) -> Formula | None:
        """Candidate i's ion as a Formula, or None if the ion removes atoms it lacks."""
        ion = self.ion_of(i)
        counts = dict(zip(self.symbols, self.counts[i].tolist()))
        for s, d in ion.delta.items():
            counts[s] = counts.get(s, 0) + d
            if counts[s] < 0:
                return None
        return Formula.from_counts(
            tuple(counts), tuple(counts.values()), ion.charge, float(self.ion_mass[i]),
        )

    def _candidate(self, i: int) -> FormulaCandidate:
        ion = self.ion_of(i)
        rdbe = float(self.rdbe[i])
        scores = {
            k: (None if np.isnan(v[i]) else float(v[i])) for k, v in self.scores.items()
        }
        # Neutral mass of M: the ion's mass, minus the ion's atoms, electrons back
        core_mass = float(self.ion_mass[i]) - ion.offset + ion.charge * ELECTRON_MASS
        return FormulaCandidate(
            formula=Formula.from_counts(self.symbols, self.counts[i].tolist(), 0, core_mass),
            ion=ion,
            ion_formula=self.ion_formula(i),
            error_ppm=float(self.error_ppm[i]),
            error_da=float(self.error_da[i]),
            rdbe=None if np.isnan(rdbe) else rdbe,
            **scores,
        )

    def contains_formula(self, query: str | Formula) -> FormulaCandidate | None:
        """The first candidate whose neutral formula is `query` (charge ignored), or None."""
        q = (Formula(query) if isinstance(query, str) else query).counts
        if any(s not in self.symbols for s in q):
            return None
        target = np.array([q.get(s, 0) for s in self.symbols])
        hits = np.flatnonzero((self.counts == target).all(axis=1))
        return self._candidate(int(hits[0])) if len(hits) else None

    # --- display ------------------------------------------------------------- #

    def __repr__(self) -> str:
        ions = ', '.join(i.label for i in self.ions)
        summary = (
            f"FormulaSearchResults(query_mz={self.query_mz:.4f}, "
            f"ions=[{ions}], n_results={len(self)})"
        )
        if not len(self):
            return summary
        return f"{summary}\n\n{self.to_table(max_rows=5)}"

    def to_table(self, max_rows: int | None = None) -> str:
        """Formatted text table (top `max_rows` rows, or all)."""
        shown = self if max_rows is None else self[:max_rows]
        return render_table(list(shown), max_rows=max_rows, total=len(self))

    def to_dataframe(self) -> pd.DataFrame:
        """All candidates as a pandas DataFrame (needs pandas)."""
        return render_dataframe(list(self))

    # --- sorting ------------------------------------------------------------- #

    def sort_by_error(self, reverse: bool = False) -> FormulaSearchResults:
        """Sort by |error| (smallest first; largest first if `reverse`)."""
        order = np.argsort(np.abs(self.error_da), kind='stable')
        return self.take(order[::-1] if reverse else order)

    def sort_by(self, score: str, reverse: bool = False) -> FormulaSearchResults:
        """
        Sort by a score column (best first; worst first if `reverse`).
        Unscored candidates go last.
        """
        if score not in SCORE_COLUMNS:
            raise ValueError(f"Unknown score {score!r}; expected one of {SCORE_COLUMNS}")
        values = self.scores.get(score, np.full(len(self), np.nan))
        return self._sort_desc(values, scored=~np.isnan(values), reverse=reverse)

    def sort_by_posterior(
        self,
        reverse: bool = False,
        ms2_weight: float = 1.0,
        ms2_temperature: float = 1.0,
    ) -> FormulaSearchResults:
        """
        Sort by the full log-posterior, best first (see `log_posterior`). The
        MS2 term is recomputed over the current set, so sorting a filtered
        result ranks correctly. Unscored candidates go last.
        """
        posterior = self.log_posterior(ms2_weight=ms2_weight, ms2_temperature=ms2_temperature)
        scored = np.zeros(len(self), dtype=bool)
        for k in ('log_posterior', 'ms2_logit'):
            if k in self.scores:
                scored |= ~np.isnan(self.scores[k])
        return self._sort_desc(posterior, scored=scored, reverse=reverse)

    def _sort_desc(self, values, scored, reverse) -> FormulaSearchResults:
        idx = np.flatnonzero(scored)
        key = values[idx] if reverse else -values[idx]
        order = idx[np.argsort(key, kind='stable')]
        return self.take(np.concatenate([order, np.flatnonzero(~scored)]))

    # --- set-dependent scores ------------------------------------------------ #

    def ms2_loglik(self, temperature: float = 1.0, unscored: str = 'floor') -> np.ndarray:
        """
        log P(formula | MS2) over the current candidate set.

        The reranker is trained with a softmax over candidates, so normalizing
        its logits across the set turns them into a probability. That makes the
        value set-dependent; this recomputes it for the current rows.

        Args:
            temperature: Softmax temperature (T < 1 sharpens, T > 1 flattens).
            unscored: For candidates without an `ms2_logit` (e.g. skipped by a
                top-N cascade): 'floor' gives them the lowest scored value (they
                can never outrank a scored candidate on MS2 alone), 'nan' marks them.

        Returns:
            Array aligned to the rows; all zeros if nothing was MS2-scored.
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if unscored not in ('floor', 'nan'):
            raise ValueError(f"unscored must be 'floor' or 'nan', got {unscored!r}")

        logits = self.scores.get('ms2_logit', np.full(len(self), np.nan))
        scored = ~np.isnan(logits)
        out = np.zeros(len(self))
        if not scored.any():
            return out
        shifted = logits[scored] / temperature
        shifted -= shifted.max()
        out[scored] = shifted - np.log(np.exp(shifted).sum())
        out[~scored] = out[scored].min() if unscored == 'floor' else np.nan
        return out

    def log_posterior(self, ms2_weight: float = 1.0, ms2_temperature: float = 1.0) -> np.ndarray:
        """
        Full log-posterior: the stored per-candidate terms plus
        `ms2_weight * ms2_loglik(ms2_temperature)`.

        Only `ms2_weight / ms2_temperature` affects the ordering (the softmax's
        normalizer is shared by every candidate); `ms2_temperature=1` is the one
        setting where the MS2 term is a calibrated log-probability. Use
        `ms2_weight=0` to switch MS2 off.
        """
        base = np.nan_to_num(self.scores.get('log_posterior', np.zeros(len(self))))
        if not ms2_weight:
            return base
        return base + ms2_weight * self.ms2_loglik(temperature=ms2_temperature)

    # --- filtering ----------------------------------------------------------- #

    def filter_by_rdbe(self, min_rdbe: float, max_rdbe: float) -> FormulaSearchResults:
        """Keep candidates with min_rdbe <= RDBE <= max_rdbe."""
        return self.take((self.rdbe >= min_rdbe) & (self.rdbe <= max_rdbe))

    def filter_by_octet(self) -> FormulaSearchResults:
        """Keep candidates whose ion is even-electron."""
        is_integer = (np.rint(2.0 * np.nan_to_num(self.rdbe)).astype(np.int64) & 1) == 0
        wanted = np.array([core_rdbe_is_integer(i) for i in self.ions])[self.ion_idx]
        return self.take(~np.isnan(self.rdbe) & (is_integer == wanted))

    def filter_by_error(
        self,
        max_ppm: float | None = None,
        max_da: float | None = None,
    ) -> FormulaSearchResults:
        """Keep candidates within |error| <= max_ppm and/or <= max_da."""
        if max_ppm is None and max_da is None:
            raise ValueError("At least one of max_ppm or max_da must be specified")
        keep = np.ones(len(self), dtype=bool)
        if max_ppm is not None:
            keep &= np.abs(self.error_ppm) <= max_ppm
        if max_da is not None:
            keep &= np.abs(self.error_da) <= max_da
        return self.take(keep)

    def top(self, n: int = 10) -> FormulaSearchResults:
        """The first n candidates in the current order."""
        return self[:n]
