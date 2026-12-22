"""jaxent.src.analysis.gci_selection: Sidak threshold, GCI triple, held-out scores and rule D."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from jaxent.src.analysis.gci_selection import (
    ess_fraction,
    gci_triple,
    heldout_scores,
    kl_divergence,
    select_min,
    select_rule_d,
    sidak_threshold,
)


def test_sidak_threshold_single_cell_is_two_sided_quantile():
    assert sidak_threshold(1) == pytest.approx(norm.ppf(0.975))


def test_sidak_threshold_familywise_level():
    n, t = 120, sidak_threshold(120)
    p_any = 1 - (2 * norm.cdf(t) - 1) ** n
    assert p_any == pytest.approx(0.05, abs=1e-12)


def test_gci_triple_passes_standard_normal():
    z = np.random.default_rng(0).standard_normal(400)
    assert gci_triple(z)["gci_code"] == "P"


def test_gci_triple_flags_inflated_residuals():
    z = 3.0 * np.random.default_rng(1).standard_normal(400)
    assert "q" in gci_triple(z)["gci_code"]


def test_ess_and_kl_uniform():
    w = np.full(50, 1 / 50)
    assert ess_fraction(w) == pytest.approx(1.0)
    assert kl_divergence(w) == pytest.approx(0.0, abs=1e-12)


def test_kl_matches_definition_with_unnormalised_log_p0():
    rng = np.random.default_rng(2)
    w = rng.random(20); w /= w.sum()
    p0 = rng.random(20); p0 /= p0.sum()
    want = float(np.sum(w * np.log(w / p0)))
    assert kl_divergence(w, np.log(p0) + 7.0) == pytest.approx(want)


def test_heldout_scores_values_and_group_flags():
    y = np.zeros(6)
    pred = np.array([0, 0, 0, 0, 10, 10.0])
    sigma = np.ones(6)
    s = heldout_scores(y, pred, sigma, np.full(4, 0.25), groups=[1, 1, 2, 2, 3, 3])
    assert s["n_flags"] == 2 and s["group_flags"] == 1
    assert s["ho_chi2"] == pytest.approx(200 / 6)
    assert s["F"] == pytest.approx(100.0)


def test_rule_d_ess_filter_flags_then_F():
    c = pd.DataFrame(dict(ESS=[1.0, 0.5, 0.3, 0.05], n_flags=[3, 1, 1, 0], F=[10.0, 8.0, 7.0, 1.0]))
    assert select_rule_d(c) == 2          # the 0-flag candidate is below ESS 10 %; tie on 1 flag -> min F
    assert select_min(c, "F") == 3


def test_rule_d_requires_an_eligible_candidate():
    with pytest.raises(ValueError):
        select_rule_d(pd.DataFrame(dict(ESS=[0.01], n_flags=[0], F=[0.0])))
