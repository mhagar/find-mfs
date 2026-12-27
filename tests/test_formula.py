"""Tests for Formula and Ion, using molmass as the reference implementation."""
import pickle

import molmass
import pytest

from find_mfs import Formula, FormulaFinder, Ion


class TestFormulaParsing:
    @pytest.mark.parametrize("text,counts,charge", [
        ('C6H12O6', {'C': 6, 'H': 12, 'O': 6}, 0),
        ('CH3COOH', {'C': 2, 'H': 4, 'O': 2}, 0),
        ('[C6H13O6]+', {'C': 6, 'H': 13, 'O': 6}, 1),
        ('[C6H14O6]2+', {'C': 6, 'H': 14, 'O': 6}, 2),
        ('C6H11O6-', {'C': 6, 'H': 11, 'O': 6}, -1),
        ('C6H14O6++', {'C': 6, 'H': 14, 'O': 6}, 2),
        ('C12H15Cl2NO5S', {'C': 12, 'H': 15, 'Cl': 2, 'N': 1, 'O': 5, 'S': 1}, 0),
        ('', {}, 0),
    ])
    def test_parse(self, text, counts, charge):
        f = Formula(text)
        assert f.counts == counts
        assert f.charge == charge

    @pytest.mark.parametrize("text", ['C6H12O6(H2O)', 'Xx2', '[13C]H4', 'c6h12'])
    def test_rejects(self, text):
        with pytest.raises(ValueError):
            Formula(text)

    def test_charge_argument(self):
        assert Formula('C6H13O6', charge=1) == Formula('[C6H13O6]+')
        with pytest.raises(ValueError):
            Formula('[C6H13O6]+', charge=-1)

    def test_from_dict(self):
        assert Formula({'C': 6, 'H': 12, 'O': 6, 'N': 0}) == Formula('C6H12O6')
        with pytest.raises(ValueError):
            Formula({'C': -1})


class TestFormulaMatchesMolmass:
    @pytest.mark.parametrize("text", [
        'C6H12O6', 'CH4', 'H3N', 'C5H10N2O3PS2', 'C20H30N5O10PS',
        'C9H11BrN2O2', '[C6H13O6]+', 'C6H11O6-', 'C6H14O6++',
    ])
    def test_mass_and_hill_string(self, text):
        ours, ref = Formula(text), molmass.Formula(text)
        assert ours.monoisotopic_mass == pytest.approx(ref.monoisotopic_mass, abs=1e-9)
        assert ours.formula == ref.formula
        assert ours.charge == ref.charge


class TestFormulaBehaviour:
    def test_from_counts_skips_zeros(self):
        f = Formula.from_counts(['C', 'H', 'N', 'O'], [6, 12, 0, 6])
        assert f.counts == {'C': 6, 'H': 12, 'O': 6}
        assert f == Formula('C6H12O6')
        assert f.monoisotopic_mass == pytest.approx(Formula('C6H12O6').monoisotopic_mass)

    def test_from_counts_trusts_given_mass(self):
        assert Formula.from_counts(['C'], [1], 0, 99.0).monoisotopic_mass == 99.0

    def test_equality_and_hash(self):
        assert Formula('C6H12O6') == Formula('H12C6O6')
        assert Formula('C6H12O6') != Formula('[C6H12O6]+')
        assert len({Formula('C6H12O6'), Formula('H12O6C6')}) == 1

    def test_add(self):
        total = Formula('C6H12O6') + Formula('[Na]+')
        assert total == Formula('[C6H12O6Na]+')
        assert total.monoisotopic_mass == pytest.approx(Formula('[C6H12O6Na]+').monoisotopic_mass)

    def test_str_repr(self):
        f = Formula('C6H12O6')
        assert str(f) == 'C6H12O6'
        assert repr(f) == "Formula('C6H12O6')"

    def test_pickle(self):
        f = Formula('[C6H13O6]+')
        assert pickle.loads(pickle.dumps(f)) == f


class TestIon:
    @pytest.mark.parametrize("label,n,delta,charge", [
        ('[M+H]+', 1, {'H': 1}, 1),
        ('[M-H]-', 1, {'H': -1}, -1),
        ('[M+Na]+', 1, {'Na': 1}, 1),
        ('[M+2H]2+', 1, {'H': 2}, 2),
        ('[M-H2O+H]+', 1, {'H': -1, 'O': -1}, 1),
        ('[M+H-H2O]+', 1, {'H': -1, 'O': -1}, 1),
        ('[2M+Na]+', 2, {'Na': 1}, 1),
        ('[M]+', 1, {}, 1),
        ('[M]', 1, {}, 0),
        ('[M+Cl]-', 1, {'Cl': 1}, -1),
    ])
    def test_parse(self, label, n, delta, charge):
        ion = Ion(label)
        assert (ion.n, ion.delta, ion.charge) == (n, delta, charge)
        assert ion.label == label

    @pytest.mark.parametrize("label", ['M+H', '[M+H]2', '[X+H]+', '[M+Xx]+'])
    def test_rejects(self, label):
        with pytest.raises(ValueError):
            Ion(label)

    def test_equivalent_labels_are_equal(self):
        assert Ion('[M+NH4]+') == Ion('[M+H3N+H]+')
        assert Ion('[M-H2O+H]+') == Ion('[M+H-H2O]+')
        assert Ion('[M+H]+') != Ion('[2M+H]+')
        assert len({Ion('[M+NH4]+'), Ion('[M+H3N+H]+')}) == 1

    @pytest.mark.parametrize("label,ion_formula", [
        ('[M+H]+', '[C6H13O6]+'),
        ('[M-H]-', '[C6H11O6]-'),
        ('[M+Na]+', '[C6H12O6Na]+'),
        ('[M+2H]2+', '[C6H14O6]2+'),
        ('[M]', 'C6H12O6'),
    ])
    def test_mz_round_trip(self, label, ion_formula):
        ion, M = Ion(label), Formula('C6H12O6').monoisotopic_mass
        f = Formula(ion_formula)
        expected_mz = f.monoisotopic_mass / (abs(f.charge) or 1)
        assert ion.mz(M) == pytest.approx(expected_mz, abs=1e-9)
        assert ion.neutral_mass(expected_mz) == pytest.approx(M, abs=1e-9)

    def test_dimer_mz(self):
        M = Formula('C6H12O6').monoisotopic_mass
        assert Ion('[2M+H]+').mz(M) == pytest.approx(Formula('[C12H25O12]+').monoisotopic_mass)


class TestFinderCandidates:
    @pytest.mark.parametrize("mz,ion,check_octet,filter_rdbe", [
        (180.063388, '[M]', False, None),
        (181.071064, '[M+H]+', False, None),
        (180.063388, '[M]', True, (0, 20)),
        (203.053, '[M+Na]+', False, None),
        (179.056, '[M-H]-', False, None),
        (500.0, '[M+H]+', True, (0, 20)),
    ])
    def test_candidates_match_molmass(self, mz, ion, check_octet, filter_rdbe):
        results = FormulaFinder('CHNOPS').find_formulae(
            mz, ion, ppm=10.0, check_octet=check_octet, filter_rdbe=filter_rdbe,
            max_counts='C50H80N10O20P5S3',
        )
        assert len(results) > 0
        for c in results:
            ref = molmass.Formula(c.formula.formula)
            assert c.formula.monoisotopic_mass == pytest.approx(ref.monoisotopic_mass, abs=1e-6)
            if c.ion_formula is not None:
                ref_ion = molmass.Formula(c.ion_formula.formula)
                assert c.ion_formula.monoisotopic_mass == pytest.approx(ref_ion.monoisotopic_mass, abs=1e-6)
                assert c.ion_formula.charge == Ion(ion).charge
