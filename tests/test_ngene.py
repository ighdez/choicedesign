"""Comparison with results published for Ngene, for the same designs and priors.

Sources
-------
- Ngene 1.4 User Manual & Reference Guide (ChoiceMetrics, 2024): figures 7.5
  and 7.6 (one constant) and 7.13 (dummy coding and two constants).
- Ngene forum, reply by M. Bliemer of 30 October 2023 (effects coding and an
  opt-out alternative): https://forum.choice-metrics.com/viewtopic.php?p=4267
"""

import numpy as np
import pandas as pd
import pytest

from choicedesign.criteria import (
    MNLModel, _aerr, _cerr, _covariance, _db_derr, _derr, _prior_draws, _sample_sizes, _serr,
    _utility_balance)
from choicedesign.expressions import ASC, Attribute, Constant, Parameter


def _manual_constant():
    names = ['a1', 'b1', 'a2', 'c2']
    design = pd.DataFrame([
        [2, 0, 0, 2], [0, 0, 1, 8], [1, 0, 2, 8], [1, 0, 1, 4],
        [2, 1, 0, 4], [0, 0, 2, 8], [2, 0, 0, 4], [1, 1, 1, 6],
        [0, 1, 2, 2], [1, 1, 2, 2], [0, 1, 1, 6], [2, 1, 0, 6]], columns=names)
    a1, b1, a2, c2 = [Attribute(n, design[n].unique().tolist()) for n in names]
    b2, b3, b4 = Parameter('b2', 1.2), Parameter('b3', 2.5), Parameter('b4', 1.1)
    V = {1: ASC('b1', -0.2) + b2 * a1 + b3 * b1, 2: b2 * a2 + b4 * c2}
    return design, V


def _manual_dummy():
    names = ['a1', 'b1', 'a2', 'c2']
    design = pd.DataFrame([
        [1, 1, 0, 4], [0, 0, 2, 2], [2, 0, 1, 6], [1, 0, 0, 6],
        [2, 1, 0, 4], [0, 0, 1, 4], [2, 1, 1, 2], [1, 1, 2, 8],
        [0, 1, 1, 8], [0, 1, 2, 8], [2, 0, 0, 6], [1, 0, 2, 2]], columns=names)
    a1, b1, a2, c2 = [Attribute(n, design[n].unique().tolist()) for n in names]
    d0, d1 = Parameter('b2(d0)', 1.2), Parameter('b2(d1)', 0.8)
    b3, b4 = Parameter('b3', 2.5), Parameter('b4', 0.4)
    V = {1: ASC('b11', -0.2) + d0 * (a1 == 0) + d1 * (a1 == 1) + b3 * b1,
         2: ASC('b12', 0.3) + d0 * (a2 == 0) + d1 * (a2 == 1) + b4 * c2,
         3: Constant(0)}
    return design, V


def _forum_effects():
    attributes = ['training', 'monitoring', 'he', 'typing']
    names = [f'{alt}_{a}' for alt in ('appa', 'appb') for a in attributes]
    rows = ['33331211', '21323313', '31212212', '23313122', '11223233', '33222111',
            '33122233', '22131331', '23323223', '21133221', '32312323', '32122121',
            '23221113', '12322311', '31322221', '33112222']
    design = pd.DataFrame([[int(x) for x in r] for r in rows], columns=names)

    priors = {'training': ((-0.53152, 0.22209), (-0.82365, 0.23732)),
              'monitoring': ((0.38913, 0.49741), (-0.00841, 0.46258)),
              'he': ((0.01499, 0.23337), (-0.49564, 0.22903)),
              'typing': ((0.34457, 0.33512), (-0.18257, 0.31939))}
    params = {a: [Parameter(f'{a}(e{i})', *p) for i, p in enumerate(priors[a])]
              for a in attributes}

    # Levels are listed as 3, 2, 1 in Ngene, so 1 is the base level
    def utility(alt):
        total = Constant(0)
        for a in attributes:
            x, (e0, e1) = Attribute(f'{alt}_{a}', [3, 2, 1]), params[a]
            total = total + e0 * ((x == 3) - (x == 1)) + e1 * ((x == 2) - (x == 1))
        return total

    # The prior of the constant is also random in Ngene's Bayesian measures
    constant = ASC('asc_n', -1.70901)
    constant.prior_std = 0.80793
    return design, {1: utility('appa'), 2: utility('appb'), 3: constant}


# D-error, A-error, utility balance and sample size of each parameter
CASES = {
    'manual_constant': (
        _manual_constant, 1.418835, 4.119322, 33.160931,
        [3.056877, 6.177532, 3.688332]),
    'manual_dummy': (
        _manual_dummy, 0.708842, 1.721431, 21.493617,
        [4.145925, 7.046154, 2.476458, 3.091652]),
    'forum_effects': (
        _forum_effects, 0.232158, 0.272145, 45.615398,
        [4.023322, 1.790586, 6.883134, 11599.016977, 4119.106287, 3.82947,
         11.044698, 29.16586]),
}


@pytest.mark.parametrize('case', CASES)
def test_measures_match_ngene(case):
    build, d_error, a_error, balance, sizes = CASES[case]
    design, V = build()
    model = MNLModel(V)
    assert _derr(design, model) == pytest.approx(d_error, abs=1e-6)
    assert _aerr(design, model) == pytest.approx(a_error, abs=1e-6)
    assert _utility_balance(design, model) == pytest.approx(balance, abs=1e-6)
    assert list(_sample_sizes(design, model).values()) == pytest.approx(sizes, rel=1e-6)
    assert _serr(design, model) == pytest.approx(max(sizes), rel=1e-6)


def test_matrices_and_probabilities_match_ngene():
    design, V = _manual_constant()
    model = MNLModel(V)
    order = [[p.name for p in model.params].index(n) for n in ('b1', 'b2', 'b3', 'b4')]
    fisher = model.information_matrix(design)[np.ix_(order, order)]
    np.testing.assert_allclose(fisher, [
        [0.994828, 1.037718, 0.645089, -3.200158],
        [1.037718, 3.312576, 0.358215, -4.301119],
        [0.645089, 0.358215, 0.645089, -2.300861],
        [-3.200158, -4.301119, -2.300861, 12.28791]], atol=1e-6)
    np.testing.assert_allclose(_covariance(design, model), [
        [1.145851, 2.412856, 0.826685],
        [2.412856, 10.050389, 2.303478],
        [0.826685, 2.303478, 1.161725]], atol=1e-6)
    np.testing.assert_allclose(model.probabilities(design)[:, 0], [
        0.5, 3.7e-05, 3.7e-05, 0.009952, 0.574443, 1.1e-05, 0.09975, 0.013387,
        0.091123, 0.24974, 0.00407, 0.130108], atol=1e-6)


def test_c_error_from_ngene_covariance():
    """No published C-error was found: it is derived from Ngene's covariance."""
    design, V = _manual_constant()
    model = MNLModel(V)
    params = {p.name: p for p in model.params}
    var_b2, var_b4, cov = 1.145851, 1.161725, 0.826685
    expected = var_b2 / 1.1**2 + 1.2**2 * var_b4 / 1.1**4 - 2 * 1.2 * cov / 1.1**3
    assert _cerr(design, model, params['b4'], [params['b2']]) == pytest.approx(expected, abs=1e-5)


def test_bayesian_error_is_close_to_ngene():
    """The draws differ from those of Ngene, so the match is approximate."""
    design, V = _forum_effects()
    model = MNLModel(V)
    value = _db_derr(design, model, _prior_draws(model, 5000, np.random.default_rng(0)))
    assert value == pytest.approx(0.280997, rel=0.02)


def test_constant_that_cannot_be_estimated():
    """One constant per alternative: only their differences are identified."""
    design, V = _manual_constant()
    model = MNLModel({1: V[1], 2: V[2] + ASC('other', 0.1)})
    assert _derr(design, model) == np.inf
    assert _aerr(design, model) == np.inf
    assert _serr(design, model) == np.inf
