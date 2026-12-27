"""
Tests for the MDN ion vocabulary and the deconvolution mass model.

The model is M = (D - offset)/n with D = z*mz + z*m_e. These tests pin the three
independent axes (charge in D, adduct in offset, multimer in n) by round-tripping
a known analyte mass through synthetic ion m/z values.
"""
import numpy as np

from find_mfs import Formula, Ion
from find_mfs.core._formula import ELECTRON_MASS
from find_mfs.spectra.ions import ION_VOCAB, deconv_mass

VOCAB = {ion.label: ion for ion in ION_VOCAB}
_H = Formula('H').monoisotopic_mass


def test_vocab_is_ions_with_priors():
    assert all(isinstance(i, Ion) for i in ION_VOCAB)
    assert all(0 < p <= 1 for p in ION_VOCAB.values())
    labels = [i.label for i in ION_VOCAB]
    assert len(labels) == len(set(labels))


def test_mh_recovers_M_with_electron_mass():
    M = 300.0
    mz = M + _H - ELECTRON_MASS          # [M+H]+ observed m/z
    assert deconv_mass(mz, 1) == 300.0 + _H   # electron folded back exactly
    assert VOCAB["[M+H]+"].neutral_mass(mz) == 300.0


def test_multiply_charged_round_trip():
    """[M+2H]2+: charge lives in D, offset is 2*m_H, n=1."""
    M = 512.3
    mz = (M + 2 * _H - 2 * ELECTRON_MASS) / 2
    assert abs(VOCAB["[M+2H]2+"].neutral_mass(mz) - M) < 1e-9
    assert abs(VOCAB["[M+2H]2+"].mz(M) - mz) < 1e-9


def test_multimer_round_trip():
    """[2M+H]+: multimer lives in n=2."""
    M = 250.1
    mz = 2 * M + _H - ELECTRON_MASS
    assert abs(VOCAB["[2M+H]+"].neutral_mass(mz) - M) < 1e-9
    # Read as a monomer [M+H]+ it would (wrongly) imply ~2M -- the two disagree.
    assert VOCAB["[M+H]+"].neutral_mass(mz) > 1.5 * M


def test_offsets_have_expected_signs():
    assert VOCAB["[M+H]+"].offset > 0
    assert VOCAB["[M+Na]+"].offset > VOCAB["[M+H]+"].offset
    assert VOCAB["[M+H-H2O]+"].offset < 0        # net loss
    assert VOCAB["[M]+"].offset == 0.0


def test_deconv_mass_vectorized():
    mz = np.array([100.0, 200.0])
    assert np.allclose(deconv_mass(mz, 1), mz + ELECTRON_MASS)
