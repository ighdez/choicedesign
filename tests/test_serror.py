"""Tests for the S-error (sample size)."""

import numpy as np
import pandas as pd
import pytest

from choicedesign.criteria import MNLModel, _serr
from choicedesign.design import EffDesign
from choicedesign.expressions import ASC, Attribute, Parameter

A1, A2 = Attribute('A1', [1, 2, 3]), Attribute('A2', [1, 2, 3])
B1, B2 = Attribute('B1', [1, 2, 4]), Attribute('B2', [1, 2, 4])


def _design(**kwargs):
    return EffDesign(X=[A1, B1, A2, B2], ncs=12, **kwargs)


def _utility(prior_a=-0.4, prior_b=0.2, asc=None):
    a, b = Parameter('a', prior_a), Parameter('b', prior_b)
    V1 = a * A1 + b * B1
    return {1: V1 if asc is None else ASC('asc', asc) + V1, 2: a * A2 + b * B2}


def test_one_parameter_by_hand():
    # Differences in A are 1, 2 and 0. With a prior of 0.5:
    #   P1 = 1 / (1 + exp(-0.5 d))  ->  0.62246, 0.73106, 0.5
    #   I  = sum of P1 (1 - P1) d^2 = 0.235004 + 0.196612 * 4 + 0 = 1.021452
    #   S  = 1.96^2 / (0.5^2 * 1.021452) = 15.0437
    a = Parameter('a', 0.5)
    data = pd.DataFrame({'A1': [2, 3, 2], 'A2': [1, 1, 2]})
    assert _serr(data, MNLModel({1: a * A1, 2: a * A2})) == pytest.approx(15.0437, abs=1e-3)


def test_two_parameters_against_an_independent_calculation():
    design, V = _design(), _utility()
    init = design.gen_initdesign(seed=1)

    # With two alternatives: I = sum of P1 P2 d d', where d is the difference
    d = np.column_stack([init.A1 - init.A2, init.B1 - init.B2])
    P1 = 1 / (1 + np.exp(-d @ [-0.4, 0.2]))
    (iaa, iab), (_, ibb) = (d * (P1 * (1 - P1))[:, None]).T @ d
    det = iaa * ibb - iab ** 2
    size_a = 1.96 ** 2 * (ibb / det) / 0.4 ** 2
    size_b = 1.96 ** 2 * (iaa / det) / 0.2 ** 2

    init.insert(0, 'CS', range(1, 13))
    sizes = design.sample_sizes(init, V)
    assert sizes['a'] == pytest.approx(size_a)
    assert sizes['b'] == pytest.approx(size_b)
    assert list(sizes) == sorted(sizes, reverse=True)
    assert design.evaluate(init, V, criterion='s')[0] == pytest.approx(max(size_a, size_b))


@pytest.mark.parametrize('algorithm, iter_lim', [('swap', 500), ('rsc', 500), ('federov', 8)])
def test_optimise(algorithm, iter_lim, tmp_path):
    design, V = _design(), _utility()
    init = design.gen_initdesign(cond=['A1 + A2 > 2'], seed=1)
    optimal, init_perf, final_perf, _, _ = design.optimise(
        init, V, algorithm=algorithm, criterion='s', iter_lim=iter_lim)
    assert final_perf < init_perf
    assert (optimal.A1 + optimal.A2 > 2).all()
    assert design.evaluate(optimal, V, criterion='s')[0] == final_perf
    assert design.sample_sizes(optimal, V).iloc[0] == final_perf

    design.export_output(tmp_path / 'summary.txt')
    assert 'S-error' in (tmp_path / 'summary.txt').read_text(encoding='utf-8')


def test_blocks_do_not_change_the_sample_sizes():
    design, V = _design(), _utility()
    optimal = design.optimise(design.gen_initdesign(seed=1), V, criterion='s', iter_lim=50)[0]
    expected = design.sample_sizes(optimal, V)
    blocked, _ = design.gen_blocks(optimal.copy(), n_blocks=3, n_iter=10)
    pd.testing.assert_series_equal(design.sample_sizes(blocked, V), expected)


def test_asc_and_zero_priors_are_ignored():
    design = _design()
    init = design.gen_initdesign(seed=1)
    init.insert(0, 'CS', range(1, 13))
    V = _utility(prior_b=0, asc=0.5)
    sizes = design.sample_sizes(init, V)
    assert set(sizes.index) == {'a', 'b'}
    assert sizes['b'] == np.inf
    assert design.evaluate(init, V, criterion='s')[0] == sizes['a'] < np.inf


def test_errors():
    design = _design()
    init = design.gen_initdesign(seed=1)
    with pytest.raises(ValueError, match='prior different from 0'):
        design.optimise(init, _utility(0, 0), criterion='s', iter_lim=10)
    with pytest.raises(ValueError, match='bayes_draws'):
        design.optimise(init, _utility(), criterion='s', bayes_draws=10, iter_lim=10)
    with pytest.raises(ValueError, match='bayes_draws'):
        design.evaluate(init.assign(CS=1), _utility(), criterion='s', bayes_draws=10)


def test_singular_design():
    design, V = _design(), _utility()
    same = pd.DataFrame({'CS': range(1, 13), 'A1': 1, 'B1': 1, 'A2': 1, 'B2': 1})
    assert design.evaluate(same, V, criterion='s')[0] == np.inf
    assert (design.sample_sizes(same, V) == np.inf).all()
