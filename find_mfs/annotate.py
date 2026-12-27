"""
`annotate()`: ranked molecular formulae for one analyte, from its spectra.

    ms1 given -> group MS1 into charge-resolved isotope envelopes, pick the
                 precursor envelope, resolve its ion and the analyte's neutral mass
                 with the mass-difference network (anchored to `ion` if given),
                 flag halogenation, and search the resolved ion
    no ms1    -> search `precursor_mz` as `ion` if given, else as every ion in `ions`

then score (chemical prior + mass + isotope + MS2) and rank.

`find_formulae()` is the mass-only entry point: candidates for one m/z.

Every parameter is passed per call. `annotate()` bundles them into an
`AnnotateCtx` that the internal stages share and that is returned on the
`Annotation`, so a result always records exactly what produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import lru_cache

import numpy as np

from .core.finder import get_finder
from .core.ion import Ion, as_ion, as_ions
from .core.results import FormulaSearchResults
from .ms2.tables import ION_LST
from .scoring import FormulaScorer
from .spectra.envelopes import SpectrumArray, normalize
from .spectra.grouping import GroupedSpectrum, NoiseThreshold, group_signals
from .spectra.ions import ION_VOCAB
from .spectra.network import solve_for_base
from .utils.formulae import parse_counts

# Ions searched when there is no MS1 to resolve the ion from. These are the
# positive-mode ions the MS2 reranker knows about, so the MS2 term applies to all.
DEFAULT_IONS: tuple[Ion, ...] = tuple(Ion(s) for s in ION_LST)

# Default search space when unconstrained by caller
DEFAULT_MAX_COUNTS = 'C*H*N*O*P*S*'

# The elements whose isotope pattern `envelope_is_halogen` can see.
# Only these may appear in `halogen_cap`
_DETECTABLE_HALOGENS = ('Cl', 'Br')


def _as_counts(
        counts: str | dict
) -> dict[str, float]:
    """
    A constraint string or dict -> {symbol: count}, in given order.
    """
    if isinstance(counts, str):
        return parse_counts(counts)
    return dict(counts)


def resolve_search_bounds(
    max_counts: str | dict,
    min_counts: str | dict | None,
    halogen_cap: str | dict | None,
    halogenated: bool,
) -> tuple[str, dict[str, float], dict[str, float]]:
    """
    Converts max_counts/min_counts/halogen_cap/halogenated into
        (elements, max bounds, min bounds) for `finder`

    The element set is derived from `max_counts` (anything with count > 0).
    An element capped at 0 (i.e. "P0") is left out.

    When `halogenated`, the `halogen_cap` entries override matching `max_counts` entries,

    Raises:
        ValueError: If `halogen_cap` names anything but Cl/Br, if nothing is
            allowed, or if `min_counts` requires an element `max_counts` forbids.
    """
    max_d = _as_counts(max_counts)

    if halogen_cap is not None:
        cap = _as_counts(halogen_cap)
        bad = [x for x in cap if x not in _DETECTABLE_HALOGENS]
        if bad or not cap:
            raise ValueError(
                f"halogen_cap may only bound {'/'.join(_DETECTABLE_HALOGENS)} "
                f"(got {halogen_cap!r})"
            )
        if halogenated:
            max_d.update(cap)

    elements = [x for x, n in max_d.items() if n > 0]
    if not elements:
        raise ValueError(f"max_counts allows no elements (got {max_counts!r})")

    min_d = _as_counts(min_counts) if min_counts else {}
    forbidden = [x for x, n in min_d.items() if n > 0 and x not in elements]
    if forbidden:
        raise ValueError(
            f"min_counts requires {forbidden}, which max_counts does not allow"
        )

    return (
        ''.join(elements),
        {x: max_d[x] for x in elements},
        {x: min_d.get(x, 0) for x in elements},
    )


def find_formulae(
    mz: float,
    ion: Ion | str = '[M]',
    *,
    max_counts: str | dict = DEFAULT_MAX_COUNTS,
    min_counts: str | dict | None = None,
    ppm: float = 5.0,
    da: float = 0.0,
    filter_rdbe: tuple[float, float] | None = None,
    check_octet: bool = False,
    max_results: int = 500_000,
) -> FormulaSearchResults:
    """
    Candidate formulae for one m/z, sorted by |ppm error|. For a whole spectrum
    (ion resolution, isotope/MS2 scoring, ranking) use `annotate()`.

    Args:
        mz: Observed m/z (a neutral mass when `ion` is '[M]').
        ion: The ion species, e.g. '[M+H]+', '[M-H]-'. Candidates are the
            neutral M; `candidate.ion_formula` is the ion.
        max_counts: Upper element bounds, string ("C*H*N*O*P0S2") or dict. Also
            defines the element set (every element with a count > 0).
        min_counts: Lower element bounds, same format.
        ppm / da: Mass tolerance; the wider window is used.
        filter_rdbe: Keep only (min, max) RDBE.
        check_octet: Keep only candidates whose ion is even-electron.
        max_results: Cap on raw decompositions.

    Example:
        >>> find_formulae(613.2391, '[M+H]+', ppm=5, check_octet=True,
        ...               max_counts='C*H*N*O*P0S2')
    """
    elements, max_b, min_b = resolve_search_bounds(max_counts, min_counts, None, False)
    return get_finder(elements).find_formulae(
        mz, ion, ppm=ppm, da=da, max_counts=max_b, min_counts=min_b,
        filter_rdbe=filter_rdbe, check_octet=check_octet, max_results=max_results,
    )


@dataclass(frozen=True, slots=True)
class AnnotateCtx:
    """
    Every parameter of one `annotate()` call (documented there). Built by
    `annotate()` from its arguments; returned as `Annotation.ctx`.
    """
    # --- search space ---
    max_counts: str | dict = DEFAULT_MAX_COUNTS
    min_counts: str | dict | None = None
    halogen_cap: str | dict | None = None
    ions: tuple[Ion, ...] = DEFAULT_IONS
    ppm: float = 5.0
    filter_rdbe: tuple[float, float] | None = None
    check_octet: bool = False
    max_results: int = 500_000
    # --- MS1 grouping + mass-difference network ---
    max_charge: int = 3
    isotope_tol: float = 0.02
    # Drop peaks below 5% of the base peak before grouping: near-noise peaks form
    # spurious 0.5-Da ladders (a fake 2+) and coincidental trace adduct networks
    noise: NoiseThreshold | None = field(default_factory=lambda: NoiseThreshold(min_rel=0.05))
    precursor_tol: float = 0.02
    ion_priors: dict[Ion, float] = field(default_factory=lambda: ION_VOCAB)
    intensity_weight: float = 1.0
    include_near_ties: bool = False
    # --- scoring ---
    chem_weight: float = 1.0
    chem_strength: float = 1.0
    chem_softness: float = 1.0
    mass_weight: float = 1.0
    mass_sigma_ppm: float = 5.0
    iso_weight: float = 1.0
    iso_ppm: float = 5.0
    iso_mz_match_da: float = 0.02
    iso_min_rel: float = 0.02
    iso_top_n: int | None = 2000
    instrument: str = 'unknown'
    ms2_weight: float = 1.0
    ms2_temperature: float = 1.0
    ms2_top_n: int | None = 256
    ms2_frag_ppm: float = 10.0
    ms2_batch_size: int = 256


# The AnnotateCtx fields forwarded to FormulaScorer.score()
_SCORE_FIELDS = (
    'chem_weight', 'chem_strength', 'chem_softness', 'mass_weight', 'mass_sigma_ppm',
    'iso_weight', 'iso_ppm', 'iso_mz_match_da', 'iso_min_rel', 'iso_top_n',
    'instrument', 'ms2_top_n', 'ms2_frag_ppm', 'ms2_batch_size',
)

_D = AnnotateCtx()  # annotate()'s defaults are read from here, so they cannot drift


@dataclass(slots=True)
class Annotation:
    """
    Result of `annotate()`.

    Attributes:
        candidates: Ranked FormulaSearchResults (best first).
        ctx: The parameters that produced this result.
        precursor_mz: The precursor m/z used: as given, or the auto-selected
            envelope's monoisotopic m/z.
        ion: The precursor's ion (given or resolved). None when several ions
            were searched without MS1 to decide between them.
        M: The analyte's neutral mass (None when `ion` is None).
        elements: Element set actually searched (after any halogen widening).
        halogen_detected: Whether the precursor envelope carries the excess M+2
            of Cl/Br. None without MS1. Reported whether or not `halogen_cap`
            was set, so callers can say what a halogen-free search missed.
        near_tie_ions: Runner-up ions the network could not rule out, winner
            first. Only searched if `include_near_ties`. Empty without MS1.
        grouped: The MS1 scan partitioned into signal groups, with
            `adduct_label`/`M`/`component_id` filled for the resolved analyte.
            None without MS1.
        base_group_id: Index of the precursor envelope in `grouped`.
    """
    candidates: FormulaSearchResults
    ctx: AnnotateCtx
    precursor_mz: float
    ion: Ion | None
    M: float | None
    elements: str
    halogen_detected: bool | None
    near_tie_ions: list[Ion]
    grouped: GroupedSpectrum | None
    base_group_id: int | None


def annotate(
    ms1: SpectrumArray | None = None,
    ms2: SpectrumArray | None = None,
    *,
    precursor_mz: float | None = None,
    ion: Ion | str | None = None,
    scorer: FormulaScorer | None = None,
    # --- search space ---
    max_counts: str | dict = _D.max_counts,
    min_counts: str | dict | None = _D.min_counts,
    halogen_cap: str | dict | None = _D.halogen_cap,
    ions=_D.ions,
    ppm: float = _D.ppm,
    filter_rdbe: tuple[float, float] | None = _D.filter_rdbe,
    check_octet: bool = _D.check_octet,
    max_results: int = _D.max_results,
    # --- MS1 grouping + mass-difference network ---
    max_charge: int = _D.max_charge,
    isotope_tol: float = _D.isotope_tol,
    noise: NoiseThreshold | None = _D.noise,
    precursor_tol: float = _D.precursor_tol,
    ion_priors: dict[Ion, float] = _D.ion_priors,
    intensity_weight: float = _D.intensity_weight,
    include_near_ties: bool = _D.include_near_ties,
    # --- scoring ---
    chem_weight: float = _D.chem_weight,
    chem_strength: float = _D.chem_strength,
    chem_softness: float = _D.chem_softness,
    mass_weight: float = _D.mass_weight,
    mass_sigma_ppm: float = _D.mass_sigma_ppm,
    iso_weight: float = _D.iso_weight,
    iso_ppm: float = _D.iso_ppm,
    iso_mz_match_da: float = _D.iso_mz_match_da,
    iso_min_rel: float = _D.iso_min_rel,
    iso_top_n: int | None = _D.iso_top_n,
    instrument: str = _D.instrument,
    ms2_weight: float = _D.ms2_weight,
    ms2_temperature: float = _D.ms2_temperature,
    ms2_top_n: int | None = _D.ms2_top_n,
    ms2_frag_ppm: float = _D.ms2_frag_ppm,
    ms2_batch_size: int = _D.ms2_batch_size,
) -> Annotation:
    """
    Rank molecular formulae for one analyte.

    With `ms1`, the precursor envelope is found in the scan (the one matching
    `precursor_mz`, or else the tallest -- in DIA the MS2 is dominated by the most
    intense MS1 species), its ion is resolved by the mass-difference network, and
    that ion is searched. Without `ms1`, `precursor_mz` is searched as `ion`, or as
    every ion in `ions`.

    Args:
        ms1: MS1 peaks: a full scan or just the precursor's envelope.
        ms2: MS2 peaks (de-isotoped, precursor-cropped) for the MS2 term; needs a
            scorer with an MS2 model (`FormulaScorer(ms2_model=MistNetNumpy.default())`).
        precursor_mz: The precursor m/z. Required without `ms1`.
        ion: The precursor's ion, if known ("[M+H]+"). With `ms1` it anchors the
            network: the other envelopes are labelled from the M it implies.
        scorer: A FormulaScorer (holds the chemical prior and MS2 model).
            Defaults to the bundled COCONUT prior, no MS2.

        max_counts: Upper element bounds, string ("C*H*N*O*P0S2") or dict. Also
            defines the element set (every element with a count > 0).
        min_counts: Lower element bounds, same format. Only elements in max_counts.
        halogen_cap: Cl/Br bounds ("Cl4Br3") applied when the precursor envelope
            is flagged halogenated, overriding max_counts for those elements.
            None: never widen. Only Cl and Br are detectable.
        ions: Ions searched when there is no MS1 and no `ion`.
        ppm: Search window for the precursor; also the network's mass tolerance.
        filter_rdbe: Keep only (min, max) RDBE.
        check_octet: Keep only candidates whose ion is even-electron.
        max_results: Cap on raw decompositions per ion.

        max_charge: Highest charge state inferred when grouping MS1.
        isotope_tol: m/z tolerance (Da) for isotope spacings when grouping.
        noise: Which MS1 peaks are grouped (default: >= 5% of the base peak).
            `NoiseThreshold()` or None keeps all.
        precursor_tol: How far (Da) `precursor_mz` may be from an MS1 peak for
            that peak's envelope to count as the precursor. Separate from `ppm`:
            reported precursor m/z values are often rounded or window centres.
        ion_priors: Ion -> prior plausibility for the network. Its keys are the
            ions the network may propose.
        intensity_weight: Exponent on each envelope's relative intensity when
            scoring networks (1 = linear, 0 = intensity-blind).
        include_near_ties: Also search the network's runner-up ions. They imply a
            different M, so without a decisive MS2 term a fragment formula can
            outrank the true one; hence off by default.

        chem_weight / chem_strength / chem_softness: Chemical prior weight and
            gate shape (see `FormulaScorer.score`).
        mass_weight / mass_sigma_ppm: Mass-error term weight and sigma.
        iso_weight / iso_ppm / iso_mz_match_da / iso_min_rel / iso_top_n:
            Isotope term weight, mass tolerance, match window, minimum predicted
            intensity, and how many candidates to simulate.
        instrument: Instrument name, for the MS2 model.
        ms2_weight / ms2_temperature: MS2 term weight and softmax temperature
            (only their ratio affects the ranking).
        ms2_top_n / ms2_frag_ppm / ms2_batch_size: Candidates sent to the MS2
            model, fragment tolerance, batch size.

    Returns:
        Annotation.

    Raises:
        ValueError: Without `ms1` and `precursor_mz`; if `precursor_mz` matches no
            MS1 envelope; on invalid element bounds.

    Note:
        A multiply-charged ion is searched at its own charge against its own
        envelope. A multimer ([2M+H]+) is searched from the resolved M as [M+H]+,
        with no isotope term (its envelope is not the monomer's).
    """
    params = locals()
    ctx = AnnotateCtx(**{
        **{f.name: params[f.name] for f in fields(AnnotateCtx)},
        'ions': tuple(as_ions(ions)),
    })
    ion = None if ion is None else as_ion(ion)
    scorer = scorer if scorer is not None else _default_scorer()

    if ms1 is not None:
        grouped, base, used_mz = _find_precursor(ms1, precursor_mz, ctx)
        sol = solve_for_base(
            grouped, base, ctx.ion_priors, tol_ppm=ctx.ppm,
            intensity_weight=ctx.intensity_weight, base_ion=ion,
        )
        ion, M, near_ties = sol.base_ion, sol.M, sol.near_tie_ions
        halogen_detected = bool(grouped.is_halogen[base])
        chosen = [i for i in (near_ties if ctx.include_near_ties else [ion]) if i.n == 1]
        if ion.n == 1:
            query_mz, search_ions, iso_peaks = used_mz, chosen, grouped.peaks_of(base)
        else:
            protonated = Ion("[M+H]+")
            query_mz, search_ions, iso_peaks = protonated.mz(M), [protonated], None
    else:
        if precursor_mz is None:
            raise ValueError("annotate() needs ms1 or precursor_mz")
        grouped = base = None
        used_mz = query_mz = precursor_mz
        search_ions = [ion] if ion is not None else list(ctx.ions)
        M = ion.neutral_mass(precursor_mz) if ion is not None else None
        near_ties, halogen_detected, iso_peaks = [], None, None

    elements, max_b, min_b = resolve_search_bounds(
        ctx.max_counts, ctx.min_counts, ctx.halogen_cap, bool(halogen_detected),
    )
    finder = get_finder(list(max_b))
    results = FormulaSearchResults.concat([
        finder.find_formulae(
            query_mz, i, ppm=ctx.ppm, max_counts=max_b, min_counts=min_b,
            filter_rdbe=ctx.filter_rdbe, check_octet=ctx.check_octet,
            max_results=ctx.max_results,
        )
        for i in search_ions
    ])

    scorer.score(
        results, ms1_peaks=iso_peaks, ms2_peaks=ms2, precursor_mz=query_mz,
        **{k: getattr(ctx, k) for k in _SCORE_FIELDS},
    )

    return Annotation(
        candidates=results.sort_by_posterior(
            ms2_weight=ctx.ms2_weight, ms2_temperature=ctx.ms2_temperature,
        ),
        ctx=ctx,
        precursor_mz=used_mz,
        ion=ion,
        M=M,
        elements=elements,
        halogen_detected=halogen_detected,
        near_tie_ions=near_ties,
        grouped=grouped,
        base_group_id=base,
    )


def _find_precursor(ms1, precursor_mz, ctx: AnnotateCtx) -> tuple[GroupedSpectrum, int, float]:
    """Group MS1; return (grouped, precursor envelope id, precursor m/z)."""
    grouped = group_signals(
        normalize(ms1),
        max_charge=ctx.max_charge,
        isotope_tol=ctx.isotope_tol,
        noise=ctx.noise,
        detect_halogens=True,  # cheap; reported even when not widening
    )
    if precursor_mz is not None:
        base = grouped.group_containing(precursor_mz, tol=ctx.precursor_tol)
        if base is None:
            raise ValueError(
                f"No isotope envelope within {ctx.precursor_tol} Da of precursor m/z "
                f"{precursor_mz}. Check precursor_tol or the noise threshold."
            )
        return grouped, base, precursor_mz

    # No precursor given: the tallest assigned signal's envelope
    assigned = np.flatnonzero(grouped.group_labels >= 0)
    if len(assigned) == 0:
        raise ValueError(
            "No signal groups in MS1 (empty spectrum or everything below the "
            "noise threshold)."
        )
    tallest = assigned[np.argmax(grouped.spec_arr['intsy'][assigned])]
    base = int(grouped.group_labels[tallest])
    return grouped, base, grouped.mono_mz(base)


@lru_cache(maxsize=1)
def _default_scorer() -> FormulaScorer:
    return FormulaScorer()
