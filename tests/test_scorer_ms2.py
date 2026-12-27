"""
Tests for the MS2 term wired into FormulaScorer.

`score()` populates the per-candidate `ms2_logit` only; the set-normalized term
is applied at ranking time (see tests/test_ms2_posterior.py). These tests cover
the wiring: attachment, the top-N cascade, and the ways the term can be absent.
"""

import numpy as np
import pytest

from find_mfs import FormulaScorer, Ion, get_finder
from find_mfs.ms2 import MistNetNumpy
from find_mfs.ms2.net import bundled_npz_path
from find_mfs.spectra import spec_from_pairs

ARTIFACT = bundled_npz_path()

pytestmark = pytest.mark.skipif(
    not ARTIFACT.exists(), reason="needs the exported MistNet .npz artifact"
)

PRECURSOR = 515.3228
PEAKS = spec_from_pairs(np.array([
    [70.0651, 0.30], [86.0964, 0.55], [110.0713, 0.22], [136.0757, 1.00],
    [166.0862, 0.18], [249.1234, 0.14], [498.3068, 0.42], [515.3228, 0.60],
]))


def _results(ion="[M+H]+", ppm=2.0):
    return get_finder("CHNOPS").find_formulae(PRECURSOR, ion, ppm=ppm)


@pytest.fixture(scope="module")
def scorer():
    return FormulaScorer(ms2_model=MistNetNumpy.from_npz(ARTIFACT))


def test_ms2_model_is_a_constructor_argument(scorer):
    assert scorer.has_ms2
    assert not FormulaScorer().has_ms2
    with pytest.raises(TypeError, match="logits"):
        FormulaScorer(ms2_model=object())


def test_any_object_with_logits_is_an_ms2_model():
    """The contract: one call per ion, count arrays in, one logit (or NaN) per row out."""
    calls = []

    class Stub:
        def logits(self, counts, symbols, ion, ms2_peaks, *, precursor_mz,
                   instrument, frag_ppm, batch_size):
            calls.append((counts.shape, tuple(symbols), ion))
            return counts[:, symbols.index('C')].astype(float)   # more carbon = better

    res = _results("[M+H]+", ppm=10.0)
    FormulaScorer(ms2_model=Stub()).score(
        res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=None,
    )
    assert len(calls) == 1 and calls[0][2] == Ion("[M+H]+")
    assert calls[0][0] == res.counts.shape
    c = res.counts[:, res.symbols.index('C')]
    np.testing.assert_array_equal(res.scores['ms2_logit'], c)


def test_ms2_peaks_without_a_model_is_an_error():
    res = _results()
    with pytest.raises(ValueError, match="no MS2 model"):
        FormulaScorer().score(
            res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS
        )


def test_score_populates_ms2_logit(scorer):
    res = _results()
    scorer.score(
        res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=None
    )
    logits = res.scores['ms2_logit']
    assert not np.isnan(logits).any()
    assert len(set(logits)) > 1, "every candidate got the same logit"


def test_no_ms2_peaks_leaves_the_term_absent(scorer):
    res = _results()
    scorer.score(res, precursor_mz=PRECURSOR)
    assert 'ms2_logit' not in res.scores
    # ...and the posterior is then just the per-candidate terms
    np.testing.assert_allclose(res.log_posterior(), res.scores['log_posterior'])


def test_top_n_limits_the_cascade(scorer):
    res = _results(ppm=10.0)
    n = len(res)
    assert n > 20, "need a decent candidate pool to exercise the cut"

    scorer.score(
        res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS,
        ms2_top_n=10
    )
    scored = np.flatnonzero(~np.isnan(res.scores['ms2_logit']))
    assert len(scored) == 10

    # the cut must be taken on the cheap terms, best-first
    best_base = np.argsort(-res.scores['log_posterior'])[:10]
    assert set(scored) == set(best_base)


def test_unscored_candidates_never_outrank_scored_ones(scorer):
    """The cascade must not reward a candidate for being skipped."""
    res = _results(ppm=10.0)
    scorer.score(
        res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=10
    )
    ll = res.ms2_loglik()
    is_scored = ~np.isnan(res.scores['ms2_logit'])
    assert ll[~is_scored].max() <= ll[is_scored].min()


def test_ion_outside_the_reranker_vocabulary_is_skipped(scorer):
    """Negative mode has no column in the 7-ion head -- skip, don't crash."""
    res = _results("[M-H]-")
    scorer.score(res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS)
    assert np.isnan(res.scores['ms2_logit']).all()
    np.testing.assert_array_equal(res.ms2_loglik(), np.zeros(len(res)))


def test_doubly_protonated_is_scored_as_protonated(scorer):
    """MistNet is z=1 only: [M+2H]2+ gets the [M+H]+ logits of the same formulae."""
    from find_mfs.ms2.score import as_protonated_mz
    mz2 = (PRECURSOR + 1.00727646688) / 2           # [M+2H]2+ of the same M
    assert as_protonated_mz(mz2, 2) == pytest.approx(PRECURSOR, abs=1e-6)
    z1, z2 = _results(), get_finder("CHNOPS").find_formulae(mz2, "[M+2H]2+", ppm=2.0)
    scorer.score(z1, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=None)
    scorer.score(z2, precursor_mz=mz2, ms2_peaks=PEAKS, ms2_top_n=None)
    logit = lambda res: {c.formula.formula: c.ms2_logit for c in res}
    assert logit(z2) == pytest.approx(logit(z1), rel=1e-5)


def test_ms2_changes_the_ranking(scorer):
    res = _results(ppm=10.0)
    scorer.score(res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=None)
    with_ms2 = res.sort_by_posterior(ms2_weight=1.0)[:10].counts
    without = res.sort_by_posterior(ms2_weight=0.0)[:10].counts
    assert not np.array_equal(with_ms2, without)


def test_score_is_idempotent(scorer):
    """Re-scoring the same results must not accumulate or drift."""
    res = _results()
    scorer.score(res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=None)
    first = {k: v.copy() for k, v in res.scores.items()}
    scorer.score(res, precursor_mz=PRECURSOR, ms2_peaks=PEAKS, ms2_top_n=None)
    for k, v in first.items():
        np.testing.assert_array_equal(res.scores[k], v)
