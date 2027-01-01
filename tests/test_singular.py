"""Whether a model can be estimated must not depend on the units of the attributes."""

import numpy as np
import pytest

from choicedesign.criteria import MNLModel, _aerr, _derr, _serr
from choicedesign.design import EffDesign
from choicedesign.expressions import Attribute, Parameter

UNITS = [1e-4, 0.01, 1, 10, 1e4]


def _problem(unit, seed=1, repeated=False, ncs=18):
    """Two alternatives and three attributes. The priors follow the units, so the utilities are the same."""
    x = [[Attribute(f'alt{j}_{a}', [unit * v for v in (1, 2, 3)]) for a in 'ABC'] for j in (1, 2)]
    betas = [Parameter(f'b_{a}', 0.2 / unit) for a in 'ABC']
    V = {j: b[0] + b[1] + b[2] for j, b in ((j, [p * y for p, y in zip(betas, x[j - 1])]) for j in (1, 2))}
    if repeated:
        other = Parameter('b_other', 0.1 / unit)   # the same effect as b_A
        V = {j: v + other * x[j - 1][0] for j, v in V.items()}
    design = EffDesign(X=x[0] + x[1], ncs=ncs)
    return design, design.gen_initdesign(seed=seed), V


@pytest.mark.parametrize('unit', UNITS)
def test_errors_follow_the_units(unit):
    _, init, V = _problem(1)
    _, scaled_init, scaled_V = _problem(unit)
    model, scaled = MNLModel(V), MNLModel(scaled_V)
    assert _derr(scaled_init, scaled) == pytest.approx(_derr(init, model) / unit**2, rel=1e-6)
    assert _aerr(scaled_init, scaled) == pytest.approx(_aerr(init, model) / unit**2, rel=1e-6)
    assert _serr(scaled_init, scaled) == pytest.approx(_serr(init, model), rel=1e-6)   # it has no units


@pytest.mark.parametrize('unit', UNITS)
def test_two_parameters_with_the_same_effect_cannot_be_estimated(unit):
    for seed in range(20):
        _, init, V = _problem(unit, seed, repeated=True)
        assert _derr(init, MNLModel(V)) == np.inf


def test_few_choice_situations_give_an_infinite_error():
    """Issue 6: it must not crash."""
    design, init, V = _problem(1, ncs=3)
    _, first, final, _, _ = design.optimise(init, V, iter_lim=50, seed=1)
    assert first == final == np.inf


def test_quadratic_effects_far_from_zero_can_be_estimated():
    A = [Attribute(f'A{j}', [1000, 1010, 1020]) for j in (1, 2)]
    p, q = Parameter('p', -0.01), Parameter('q', 1e-6)
    V = {j: p * a + q * a**2 for j, a in enumerate(A, start=1)}
    init = EffDesign(X=A, ncs=18).gen_initdesign(seed=1)
    assert _derr(init, MNLModel(V)) < np.inf
