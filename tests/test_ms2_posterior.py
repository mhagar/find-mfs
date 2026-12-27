"""
Tests for the logit/loglik split on the MS2 term.

The MS2 reranker's normalized output is a softmax over the candidate set, so it
is only meaningful relative to the set it was computed over. Storing it on a
candidate meant it silently went stale as soon as the set was filtered
(measured: a normalized set summing to 1.0 summed to 0.26 after filtering).

The invariant these tests pin: **everything stored on a candidate is
per-candidate and stable; everything set-dependent is computed on demand.**
"""

import numpy as np
import pytest

from find_mfs import get_finder


@pytest.fixture
def scored():
    """A results set with per-candidate terms and MS2 logits populated."""
    res = get_finder("CHNOPS").find_formulae(181.0707, '[M+H]+', ppm=50.0)
    n = len(res)
    assert n > 10
    rng = np.random.default_rng(0)
    chem = -np.arange(n) * 0.01
    mass = -np.abs(res.error_ppm) / 10
    res.scores = {
        'ms2_logit': rng.normal(0, 2, n),
        'chem_logprior': chem,
        'mass_loglik': mass,
        'log_posterior': chem + mass,
    }
    return res


def test_loglik_normalizes_over_the_current_set(scored):
    assert np.exp(scored.ms2_loglik()).sum() == pytest.approx(1.0)


def test_loglik_renormalizes_after_filtering(scored):
    """The bug this split exists to fix: a filtered set must still sum to 1."""
    assert np.exp(scored[:5].ms2_loglik()).sum() == pytest.approx(1.0)


def test_logits_survive_filtering_unchanged(scored):
    """The per-candidate half must be stable -- that is why it is stored."""
    before = [c.ms2_logit for c in list(scored)[:5]]
    assert [c.ms2_logit for c in scored[:5]] == before


def test_sorting_does_not_change_the_normalization(scored):
    """Sorting keeps the set intact, so the term must be unaffected."""
    assert np.exp(scored.sort_by_posterior().ms2_loglik()).sum() == pytest.approx(1.0)


def test_temperature_sharpens_and_flattens(scored):
    """Lower T concentrates probability mass; higher T spreads it."""
    def spread(t):
        return np.exp(scored.ms2_loglik(temperature=t)).max()

    assert spread(0.5) > spread(1.0) > spread(4.0)


def test_invalid_temperature_rejected(scored):
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature must be > 0"):
            scored.ms2_loglik(temperature=bad)


def test_unscored_candidates_are_floored_not_favoured(scored):
    """
    An unscored candidate must never outrank a scored one on MS2 evidence.

    Giving unscored candidates 0.0 would do exactly that, since every scored
    log-probability is negative.
    """
    scored.scores['ms2_logit'][0] = np.nan
    ll = scored.ms2_loglik()
    assert ll[0] == ll[1:].min()
    assert ll[0] <= 0.0

    assert np.isnan(scored.ms2_loglik(unscored="nan")[0])

    with pytest.raises(ValueError, match="unscored must be"):
        scored.ms2_loglik(unscored="zero")


def test_no_ms2_evidence_yields_a_zero_term(scored):
    """With nothing scored the term is absent, not -inf."""
    n = len(scored)
    scored.scores = {'log_posterior': np.full(n, -1.0)}
    np.testing.assert_array_equal(scored.ms2_loglik(), np.zeros(n))
    np.testing.assert_allclose(scored.log_posterior(), np.full(n, -1.0))


def test_weight_zero_reproduces_per_candidate_posterior(scored):
    np.testing.assert_allclose(
        scored.log_posterior(ms2_weight=0.0),
        scored.scores['log_posterior'],
    )


def test_weight_and_temperature_are_degenerate_for_ranking(scored):
    """Only w/T affects ordering -- the documented tradeoff."""
    a = scored.sort_by_posterior(ms2_weight=1.0, ms2_temperature=0.5)
    b = scored.sort_by_posterior(ms2_weight=2.0, ms2_temperature=1.0)
    np.testing.assert_array_equal(a.counts, b.counts)


def test_sort_by_posterior_uses_the_ms2_term(scored):
    """Ordering must actually respond to MS2, not silently ignore it."""
    with_ms2 = scored.sort_by_posterior(ms2_weight=5.0)
    without = scored.sort_by_posterior(ms2_weight=0.0)
    assert not np.array_equal(with_ms2.counts, without.counts)
    # and the top hit under a heavy MS2 weight should be the best logit
    best = int(np.argmax(scored.scores['ms2_logit']))
    assert with_ms2[0].formula == scored[best].formula
