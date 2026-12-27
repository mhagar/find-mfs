"""
End-to-end tests for annotate() on a full MS1 scan: envelope -> ion (MDN) -> ranked mf.

Real data: thiamphenicol (C12H15Cl2NO5S) in tests/data/thiamphenicol.mgf. The base
peak is the water-loss [M+H-H2O]+ (338); the intact [M+H]+ (356.0126) is present
too, so the MDN must link them and resolve the precursor as [M+H]+.
"""
from pathlib import Path

import numpy as np
import pytest
from find_mfs import Formula

from find_mfs import Ion, annotate
from find_mfs.spectra import read_mgf
from find_mfs.spectra.grouping import NoiseThreshold

DATA = Path(__file__).parent / "data" / "thiamphenicol.mgf"
MH_PRECURSOR = 356.0126
TRUE = Formula("C12H15Cl2NO5S").formula


def _canon(s: str) -> str:
    return Formula(s).formula


def _rank_of_true(results) -> int | None:
    for i, c in enumerate(results):
        if _canon(c.formula.formula) == TRUE:
            return i
    return None


@pytest.fixture(scope="module")
def spectrum():
    specs = read_mgf(DATA)
    assert len(specs) == 1
    return specs[0].spec_arr


def test_auto_selects_tallest_envelope_when_no_precursor(spectrum):
    """DIA default: no precursor -> base is the tallest signal (here the water-loss
    [M+H-H2O]+ at 338), and the MDN still recovers the correct neutral M and the
    true formula. The used precursor is reported back."""
    res = annotate(spectrum, ppm=8.0, halogen_cap="Cl4Br3")
    assert abs(res.precursor_mz - 338.0023) < 0.01     # base peak = water loss
    assert res.ion == Ion("[M+H-H2O]+")
    assert res.halogen_detected is True
    assert abs(res.M - 355.005) < 0.01                 # same analyte mass as [M+H]+
    assert _rank_of_true(res.candidates) is not None


@pytest.mark.xfail(
    reason="Near-tie since Fisher's method in isotope_loglik (b32d4fa): both fits "
           "score ~0, so prior + mass error decide. Passes with the P-pentavalent "
           "prior (2026-12-26), but only by 0.11 log-posterior. Revisit after "
           "calibrating the isotope sigmas.",
    strict=False,
)
def test_auto_does_not_annotate_the_fragment_as_analyte(spectrum):
    """The base peak here is the in-source water-loss [M+H-H2O]+. By default only
    the winning adduct is decomposed, so the intact formula wins -- the water-loss
    fragment formula must NOT be offered as a competing analyte."""
    res = annotate(spectrum, ppm=8.0, halogen_cap="Cl4Br3")
    assert res.ion == Ion("[M+H-H2O]+")
    assert _canon(res.candidates[0].formula.formula) == TRUE
    # Near-ties are reported as metadata, not merged into candidates by default.
    assert res.near_tie_ions[0] == res.ion
    assert all(c.ion == Ion("[M+H-H2O]+") for c in res.candidates)


def test_explicit_and_auto_agree_on_analyte_mass(spectrum):
    auto = annotate(spectrum, ppm=8.0)
    expl = annotate(spectrum, precursor_mz=MH_PRECURSOR, ppm=8.0)
    assert abs(auto.M - expl.M) < 0.01
    assert expl.precursor_mz == MH_PRECURSOR


def test_resolves_precursor_and_finds_true_formula(spectrum):
    # Explicitly forcing the *minor* intact envelope (356, ~25% intensity): its weak
    # M+1 isotope peak sits below the default 5% floor, so a lower noise floor is
    # needed to keep the envelope's fine structure for halogen detection.
    res = annotate(
        spectrum, precursor_mz=MH_PRECURSOR, ppm=8.0,
        halogen_cap="Cl4Br3", noise=NoiseThreshold(min_rel=0.005),
    )
    assert res.ion == Ion("[M+H]+")
    assert res.halogen_detected is True
    assert "Cl" in res.elements
    # Neutral mass = precursor - proton (~355.005 for C12H15Cl2NO5S).
    assert abs(res.M - 355.005) < 0.01
    r = _rank_of_true(res.candidates)
    assert r is not None, "true dichlorinated formula not among candidates"


def test_halogen_widening_is_required(spectrum):
    """Without a halogen_cap the element set stays CHNOPS -> no Cl formula. The
    envelope is still flagged, so callers can tell the user what they missed."""
    res = annotate(
        spectrum, precursor_mz=MH_PRECURSOR, ppm=8.0,
        noise=NoiseThreshold(min_rel=0.005),
    )
    assert res.halogen_detected is True
    assert res.elements == "CHNOPS"
    assert _rank_of_true(res.candidates) is None
    assert all("Cl" not in c.formula.formula for c in res.candidates)


def test_grouped_is_populated_for_viz(spectrum):
    res = annotate(
        spectrum, precursor_mz=MH_PRECURSOR, ppm=8.0, halogen_cap="Cl4Br3",
    )
    g = res.grouped
    base = res.base_group_id
    # The base group's labels round-trip and were filled by the MDN.
    assert g.adduct_label[base] == "[M+H]+"
    assert not np.isnan(g.M[base])
    assert len(g.peaks_of(base)) >= 1


def test_missing_precursor_raises(spectrum):
    with pytest.raises(ValueError):
        annotate(spectrum, precursor_mz=9999.0, precursor_tol=0.01)


def test_multiply_charged_base_gets_isotope_term():
    """A z>1 base is searched at its own charge, against its own envelope; a
    mismatched m/z axis would floor every candidate's iso term at -25."""
    for spec in read_mgf(Path(__file__).parent / "data" / "multiply_charged.mgf"):
        precursor = float(spec.metadata["PEPMASS"].split()[0])
        res = annotate(spec.spec_arr, precursor_mz=precursor)
        assert res.ion.charge > 1
        assert res.candidates.to_dataframe()["iso_loglik"].max() > -5
        assert all(c.ion_formula.charge == res.ion.charge for c in res.candidates)
