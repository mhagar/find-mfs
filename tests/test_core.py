"""
Tests for core mass decomposition functionality
"""
import numpy as np
import pytest

import find_mfs
from find_mfs import Formula, FormulaFinder, FormulaCandidate, FormulaSearchResults, Ion
from find_mfs.spectra import to_spec_arr
from find_mfs.utils import passes_octet_rule

GLUCOSE = Formula('C6H12O6')


class TestFormulaFinder:
    @staticmethod
    def _exact_glucose_counts():
        return {'C': 6, 'H': 12, 'N': 0, 'O': 6, 'P': 0, 'S': 0}

    @staticmethod
    def _negative_adduct_isotope_query():
        ion_formula = Formula('C6H11O6-')
        observed_envelope = find_mfs.get_isotope_envelope(
            ion_formula,
            mz_tolerance=0.05,
            threshold=0.001,
        )
        return ion_formula.monoisotopic_mass, observed_envelope

    def test_negative_adduct_isotope_scoring(self):
        # Score-not-omit: glucose stays in the results and gets the best
        # isotope log-likelihood when scored against its own [M-H]- envelope.
        finder = FormulaFinder('CHNOPS')
        mz, observed_envelope = self._negative_adduct_isotope_query()

        results = finder.find_formulae(mz, '[M-H]-', ppm=5.0)
        assert len(results) > 0

        find_mfs.FormulaScorer().score(
            results,
            ms1_peaks=to_spec_arr(observed_envelope[:, 0], observed_envelope[:, 1]),
            precursor_mz=mz,
        )

        target = [c for c in results if c.formula == GLUCOSE]
        assert len(target) == 1
        glucose = target[0]
        assert abs(glucose.error_da) < 1e-6
        assert glucose.ion_formula == Formula('[C6H11O6]-')
        assert glucose.iso_loglik is not None
        assert glucose.iso_loglik == np.nanmax(results.scores['iso_loglik'])

    def test_negative_adduct_isotope_scoring_with_octet_filter(self):
        finder = FormulaFinder('CHNOPS')
        mz, observed_envelope = self._negative_adduct_isotope_query()

        results = finder.find_formulae(
            mz, '[M-H]-', ppm=5.0,
            min_counts=self._exact_glucose_counts(),
            max_counts=self._exact_glucose_counts(),
            check_octet=True,
        )
        assert len(results) == 1

        find_mfs.FormulaScorer().score(
            results,
            ms1_peaks=to_spec_arr(observed_envelope[:, 0], observed_envelope[:, 1]),
            precursor_mz=mz,
        )
        assert results[0].formula == GLUCOSE
        assert results[0].iso_loglik is not None
        assert abs(results[0].error_da) < 1e-6

    def test_adduct_octet_filter_unknown_bond_e(self):
        # Se has no known valence, so octet filtering runs after decomposition
        # rather than in the kernel.
        finder = FormulaFinder('CHNOPSSe')
        bounds = {**self._exact_glucose_counts(), 'Se': 0}

        results = finder.find_formulae(
            Formula('C6H11O6-').monoisotopic_mass, '[M-H]-', ppm=5.0,
            min_counts=bounds, max_counts=bounds, check_octet=True,
        )
        assert [c.formula for c in results] == [GLUCOSE]

    def test_unknown_valence_rdbe_is_none(self):
        finder = FormulaFinder('CHOSe')
        dimethyl_selenide = Formula('C2H6Se')
        results = finder.find_formulae(dimethyl_selenide.monoisotopic_mass, ppm=2)
        hit = results.contains_formula(dimethyl_selenide)
        assert hit is not None and hit.rdbe is None

    def test_invalid_ion_counts_are_unscoreable_not_dropped(self):
        # An ion that removes more atoms than a candidate has yields an
        # invalid ion composition. The candidate is NOT dropped; it carries
        # ion_formula=None and its isotope term is floored.
        from find_mfs.scoring.likelihoods import _LOGPROB_FLOOR

        finder = FormulaFinder('C')
        mz = Ion('[M-H]-').mz(Formula('C').monoisotopic_mass)

        results = finder.find_formulae(mz, '[M-H]-', ppm=5.0)
        c_only = [i for i, c in enumerate(results) if c.ion_formula is None]
        assert c_only

        find_mfs.FormulaScorer().score(
            results,
            ms1_peaks=to_spec_arr([mz], [1.0]),
            precursor_mz=mz,
        )
        assert results[c_only[0]].iso_loglik == _LOGPROB_FLOOR

    def test_multimer_ion_rejected(self):
        with pytest.raises(ValueError, match="Multimer"):
            FormulaFinder('CHNOPS').find_formulae(400.0, '[2M+H]+')

    def test_no_window_rejected(self):
        with pytest.raises(ValueError):
            FormulaFinder('CHNOPS').find_formulae(400.0, ppm=0)

    def test_window_is_exact_in_ppm(self):
        # The window is set on the ion's mass, so every hit is within ppm
        results = FormulaFinder('CHNOPS').find_formulae(503.1, '[M+Na]+', ppm=3)
        assert len(results) > 0
        assert np.all(np.abs(results.error_ppm) <= 3 + 1e-9)


class TestFinderConstruction:

    def test_initialization(self):
        finder = FormulaFinder('CHNOPS')
        assert set(finder.symbols) == set('CHNOPS')
        assert finder.ERT is not None

    def test_initialization_with_halogens(self):
        finder = FormulaFinder('CHNOPSBrClIF')
        assert set(finder.symbols) == {'C', 'H', 'N', 'O', 'P', 'S', 'Br', 'Cl', 'I', 'F'}

    def test_built_ert_matches_precalculated(self):
        built = FormulaFinder('CHNOPS', use_precalculated=False)
        shipped = FormulaFinder('CHNOPS')
        assert built.symbols == shipped.symbols
        np.testing.assert_array_equal(built.ERT, shipped.ERT)
        np.testing.assert_array_equal(built.integer_masses, shipped.integer_masses)
        assert built.precision == pytest.approx(shipped.precision)

    def test_invalid_element(self):
        with pytest.raises(ValueError):
            FormulaFinder(['C', 'Xx'])

    def test_simple_decomposition(self):
        results = FormulaFinder('CHNOPS').find_formulae(
            Formula('H2O').monoisotopic_mass, ppm=10.0, max_results=10,
        )
        assert results.contains_formula('H2O') is not None

    def test_element_constraints(self):
        results = FormulaFinder('CHNOPS').find_formulae(
            Formula('C8H16O2').monoisotopic_mass,
            ppm=10.0,
            min_counts={"C": 5},
            max_counts={"C": 10, "H": 20, "O": 5},
        )
        assert len(results) > 0
        for c in results:
            assert 5 <= c.formula.counts['C'] <= 10
            assert c.formula.counts.get('H', 0) <= 20
            assert c.formula.counts.get('O', 0) <= 5

    def test_rdbe_filtering(self):
        min_rdbe, max_rdbe = (2, 10)
        results = FormulaFinder('CHNOPS').find_formulae(
            Formula('C6H6').monoisotopic_mass,
            ppm=100.0, max_results=50, filter_rdbe=(min_rdbe, max_rdbe),
        )
        assert len(results) > 0
        assert np.all((results.rdbe >= min_rdbe) & (results.rdbe <= max_rdbe))
        assert results.contains_formula('C6H6') is not None

    def test_octet_rule_filtering(self):
        # Phenolium: the m/z is itself an even-electron cation, so '[M]+'
        ion = Formula('[C6H7O]+')
        results = FormulaFinder('CHNOPS').find_formulae(
            ion.monoisotopic_mass, '[M]+', ppm=100.0, max_results=50, check_octet=True,
        )
        assert len(results) > 0
        assert all(passes_octet_rule(c.ion_formula) for c in results)
        assert any(c.ion_formula == ion for c in results)

    def test_empty_results(self):
        results = FormulaFinder('CHNOPS').find_formulae(
            1.0, ppm=1.0, min_counts={"C": 1, "H": 1, "O": 1},
        )
        assert len(results) == 0

    def test_error_sorting(self):
        results = FormulaFinder('CHNOPS').find_formulae(
            Formula('CO2').monoisotopic_mass, ppm=100.0, max_results=10,
        )
        errors = np.abs(results.error_ppm)
        assert list(errors) == sorted(errors)


class TestFindFormulae:
    def setup_method(self):
        find_mfs.get_finder.cache_clear()

    def test_basic_functionality(self):
        mz = Ion('[M+H]+').mz(GLUCOSE.monoisotopic_mass)
        results = find_mfs.find_formulae(mz, '[M+H]+', ppm=5.0)
        assert results.contains_formula(GLUCOSE) is not None

    def test_finder_is_cached_and_reused(self):
        find_mfs.find_formulae(180.063, ppm=5.0)
        assert find_mfs.get_finder.cache_info().currsize == 1
        finder1 = find_mfs.get_finder('CHNOPS')

        find_mfs.find_formulae(200.047, ppm=5.0)
        assert find_mfs.get_finder.cache_info().currsize == 1
        assert finder1 is find_mfs.get_finder('CHNOPS')

    def test_with_rdbe_filter(self):
        results = find_mfs.find_formulae(
            Formula('C6H6').monoisotopic_mass, ppm=100.0, filter_rdbe=(2, 10),
        )
        assert len(results) > 0
        assert np.all((results.rdbe >= 2) & (results.rdbe <= 10))

    def test_with_octet_check(self):
        results = find_mfs.find_formulae(
            Formula('[C6H7O]+').monoisotopic_mass, '[M]+', ppm=100.0, check_octet=True,
        )
        assert len(results) > 0
        assert all(passes_octet_rule(c.ion_formula) for c in results)

    def test_with_element_constraints(self):
        mass = Formula('C6H12N2').monoisotopic_mass
        as_dict = find_mfs.find_formulae(
            mass, ppm=100.0,
            min_counts={'C': 5},
            max_counts={'C': 10, 'H': 20, 'N': float('inf'), 'S': 0, 'P': 0},
        )
        as_str = find_mfs.find_formulae(
            mass, ppm=100.0, min_counts='C5', max_counts='C10H20N*S0P0',
        )
        assert as_dict.symbols == as_str.symbols == ['H', 'C', 'N']
        np.testing.assert_array_equal(as_dict.counts, as_str.counts)
        assert as_str.contains_formula('C6H12N2') is not None
        for results in [as_dict, as_str]:
            for c in results:
                counts = c.formula.counts
                assert 5 <= counts['C'] <= 10
                assert counts.get('H', 0) <= 20
                assert 'P' not in counts and 'S' not in counts

    def test_with_adduct(self):
        mz = Formula('[C6H12O6Na]+').monoisotopic_mass
        results = find_mfs.find_formulae(mz, '[M+Na]+', ppm=5.0)
        assert len(results) > 0
        assert all(c.ion == Ion('[M+Na]+') for c in results)
        hit = results.contains_formula(GLUCOSE)
        assert hit is not None
        assert hit.ion_formula == Formula('[C6H12O6Na]+')
        assert hit.formula.monoisotopic_mass == pytest.approx(GLUCOSE.monoisotopic_mass)

    def test_max_counts_defines_the_element_set(self):
        mz = Ion('[M+H]+').mz(Formula('C12H15Cl2NO5S').monoisotopic_mass)
        assert find_mfs.find_formulae(mz, '[M+H]+').contains_formula('C12H15Cl2NO5S') is None
        hits = find_mfs.find_formulae(mz, '[M+H]+', max_counts='C*H*N*O*S*Cl*')
        assert hits.contains_formula('C12H15Cl2NO5S') is not None
        assert 'P' not in hits.symbols

    def test_error_tolerance_da(self):
        results = find_mfs.find_formulae(
            Formula('C10H22O5').monoisotopic_mass, ppm=0, da=0.01,
        )
        assert results.contains_formula('C10H22O5') is not None


class TestFormulaSearchResults:

    def setup_method(self):
        tgt_mz = 613.2391
        ion = Ion('[M]+')
        formulae = [Formula(s) for s in ['C32H41N2O6S2', 'C16H41N10O11S2', 'C31H37N2O11', 'C16H33N14O12']]
        symbols = ['C', 'H', 'N', 'O', 'S']
        ion_mass = np.array([ion.mz(f.monoisotopic_mass) for f in formulae])
        error_da = tgt_mz - ion_mass
        error_ppm = 1e6 * error_da / ion_mass
        i = np.arange(4, dtype=float)

        # Distinct synthetic scores so the sort tests have a deterministic order
        self.results = FormulaSearchResults(
            counts=np.array([[f.counts.get(s, 0) for s in symbols] for f in formulae], dtype=np.int32),
            symbols=symbols,
            ion_mass=ion_mass,
            error_ppm=error_ppm,
            error_da=error_da,
            rdbe=np.full(4, 1.5),
            ions=[ion],
            query_mz=tgt_mz,
            scores={
                'chem_logprior': i,
                'iso_loglik': -i,
                'mass_loglik': -np.abs(error_ppm),
                'log_posterior': i - np.abs(error_ppm),
            },
        )

    def test_sort_by_error(self):
        errors = [abs(c.error_da) for c in self.results.sort_by_error()]
        assert errors == sorted(errors)

    def test_sort_by_error_reverse(self):
        errors = [abs(c.error_da) for c in self.results.sort_by_error(reverse=True)]
        assert errors == sorted(errors, reverse=True)

    def test_sort_by_posterior(self):
        posts = [c.log_posterior for c in self.results.sort_by_posterior()]
        assert posts == sorted(posts, reverse=True)

    def test_sort_by_chem_logprior(self):
        priors = [c.chem_logprior for c in self.results.sort_by('chem_logprior')]
        assert priors == sorted(priors, reverse=True)

    def test_sort_unscored_last(self):
        self.results.scores['ms2_logit'] = np.array([np.nan, 2.0, np.nan, 1.0])
        logits = [c.ms2_logit for c in self.results.sort_by('ms2_logit')]
        assert logits == [2.0, 1.0, None, None]

    def test_sort_returns_new_instance(self):
        sorted_results = self.results.sort_by_error()
        assert isinstance(sorted_results, FormulaSearchResults)
        assert sorted_results is not self.results

    def test_sort_does_not_mutate(self):
        original = self.results.ion_mass.copy()
        self.results.sort_by_error(reverse=True)
        np.testing.assert_array_equal(self.results.ion_mass, original)

    def test_filters(self):
        assert len(self.results.filter_by_rdbe(0, 1)) == 0
        assert len(self.results.filter_by_rdbe(1, 2)) == 4
        assert len(self.results.filter_by_error(max_ppm=0.0)) == 0

    def test_len_and_iter(self):
        assert len(self.results) == 4
        assert len(list(self.results)) == 4

    def test_getitem_index(self):
        assert isinstance(self.results[0], FormulaCandidate)
        assert self.results[-1].formula == Formula('C16H33N14O12')
        with pytest.raises(IndexError):
            self.results[4]

    def test_getitem_slice(self):
        sliced = self.results[0:2]
        assert isinstance(sliced, FormulaSearchResults)
        assert len(sliced) == 2
        assert sliced.query_mz == self.results.query_mz

    def test_candidate_masses(self):
        c = self.results[2]
        assert c.formula.charge == 0
        assert c.formula.monoisotopic_mass == pytest.approx(Formula('C31H37N2O11').monoisotopic_mass)
        assert c.ion_formula == Formula('[C31H37N2O11]+')

    def test_concat_aligns_symbols_and_ions(self):
        finder = FormulaFinder('CHNOPS')
        a = finder.find_formulae(203.0526, '[M+Na]+', ppm=5)
        b = finder.find_formulae(203.0526, '[M+H]+', ppm=5)
        merged = FormulaSearchResults.concat([a, b])
        assert len(merged) == len(a) + len(b)
        assert merged.ions == [Ion('[M+Na]+'), Ion('[M+H]+')]
        assert merged[len(a)].ion == Ion('[M+H]+')
        with pytest.raises(ValueError):
            FormulaSearchResults.concat([a, finder.find_formulae(300.0, ppm=5)])

    def test_to_table(self):
        table = self.results.to_table()
        assert 'Iso.LL' in table and 'Log.Post' in table
        for c in self.results:
            assert c.formula.formula in table

    def test_to_table_max_rows(self):
        assert '... and 2 more' in self.results.to_table(max_rows=2)

    def test_to_dataframe(self):
        df = self.results.to_dataframe()
        assert len(df) == 4
        for col in ('formula', 'ion', 'error_ppm', 'error_da', 'log_posterior'):
            assert col in df.columns

    def test_repr_nonempty(self):
        assert 'n_results=4' in repr(self.results)

    def test_repr_empty(self):
        assert 'n_results=0' in repr(self.results[:0])
