"""Tests for the derivatives stored by MNLModel."""

import numpy as np
import pandas as pd
import pytest

from choicedesign.criteria import MNLModel, _db_derr, _derr, _prior_draws
from choicedesign.expressions import (
    ASC, Attribute, Constant, Expression, Parameter, _get_dependencies, _simplify, exp, log)

A1, A2 = Attribute('A1', [1, 2, 3]), Attribute('A2', [1, 2, 3])
B1, B2 = Attribute('B1', [1, 2, 4]), Attribute('B2', [1, 2, 4])
NAMES = ['A1', 'B1', 'A2', 'B2']


def _linear():
    a, b = Parameter('a', -0.1, 0.05), Parameter('b', 0.2, 0.1)
    return {1: ASC('asc', 0.3) + a * A1 + b * B1, 2: a * A2 + b * B2}


def _dummy():
    a2, a3, b = Parameter('a2', -0.1, 0.05), Parameter('a3', -0.4, 0.1), Parameter('b', 0.2)
    return {1: a2 * (A1 == 2) + a3 * (A1 == 3) + b * B1,
            2: a2 * (A2 == 2) + a3 * (A2 == 3) + b * B2,
            3: Constant(0)}


def _nonlinear():
    # Derivatives depend on the parameters, except the one for 'c'
    a, b, c = Parameter('a', 0.3, 0.05), Parameter('b', -0.2, 0.1), Parameter('c', 0.1)
    return {1: exp(b * A1) + a * b * B1 + c * log(B1),
            2: exp(b * A2) + B2 ** a - c / B2}


UTILITIES = [_linear, _dummy, _nonlinear]


def _design(rng, ncs=12):
    return pd.DataFrame(rng.choice([1.0, 2.0, 4.0], size=(ncs, 4)), columns=NAMES)


def _full_gradient(model, data):
    """Gradient tensor evaluated from scratch, without simplifying."""
    G = np.zeros((len(data), len(model.V), len(model.params)))
    for j, v in enumerate(model.V.values()):
        for k, p in enumerate(model.params):
            G[:, j, k] = v.differentiate(p).evaluate(data)
    return G


@pytest.mark.parametrize('utility', UTILITIES)
def test_gradient_is_correct_after_each_change(utility):
    rng = np.random.default_rng(0)
    model = MNLModel(utility())
    data = _design(rng)
    for step in range(60):
        kind = step % 5
        if kind == 0:      # one value, modifying the same DataFrame
            data.iloc[rng.integers(12), rng.integers(4)] = rng.choice([1.0, 2.0, 4.0])
        elif kind == 1:    # a new DataFrame with one row replaced
            data = data.copy()
            data.iloc[rng.integers(12)] = rng.choice([1.0, 2.0, 4.0], size=4)
        elif kind == 2:    # only the priors
            for p in model.params:
                p.prior += rng.normal(0, 0.01)
        elif kind == 3:    # another number of rows
            data = _design(rng, ncs=int(rng.choice([6, 12])))
            data = pd.concat([data] * (12 // len(data)), ignore_index=True)
            model._eval_gradient_tensor(data.iloc[:5])
        else:              # another column order
            data = data[list(rng.permutation(NAMES))]
        np.testing.assert_allclose(
            model._eval_gradient_tensor(data), _full_gradient(model, data), rtol=1e-12)


@pytest.mark.parametrize('utility', UTILITIES)
def test_stored_derivatives_do_not_change_the_errors(utility):
    rng = np.random.default_rng(1)
    V = utility()
    model = MNLModel(V)
    draws = _prior_draws(model, 10, np.random.default_rng(2))
    for _ in range(10):
        data = _design(rng)
        assert _derr(data, model) == _derr(data, MNLModel(V))
        assert _db_derr(data, model, draws) == _db_derr(data, MNLModel(V), draws)


def test_returned_gradient_can_be_modified():
    data = _design(np.random.default_rng(0))
    model = MNLModel(_linear())
    G = model._eval_gradient_tensor(data)
    expected = G.copy()
    G[:] = 0
    np.testing.assert_array_equal(model._eval_gradient_tensor(data), expected)


def test_linear_derivatives_are_evaluated_once_per_design(monkeypatch):
    calls = []
    evaluate = Attribute.evaluate
    model = MNLModel(_linear())
    assert not model._other_derivs
    monkeypatch.setattr(Attribute, 'evaluate', lambda self, data=None, draws=None: (
        calls.append(self.name), evaluate(self, data, draws))[1])

    data = _design(np.random.default_rng(0))
    model._eval_gradient_tensor(data)
    assert sorted(calls) == sorted(NAMES)

    calls.clear()
    model._eval_gradient_tensor(data)
    assert calls == []

    data.loc[0, 'B2'] += 1
    model._eval_gradient_tensor(data)
    assert calls == ['B2']


def test_power_of_attribute_with_zero_level():
    a, q = Parameter('a', 0.1), Parameter('q', -0.05)
    data = pd.DataFrame({'A1': [0, 1, 2, 0, 1], 'A2': [1, 2, 0, 0, 1]})
    power = MNLModel({1: a * A1 + q * A1 ** 2, 2: a * A2 + q * A2 ** 2})
    product = MNLModel({1: a * A1 + q * A1 * A1, 2: a * A2 + q * A2 * A2})
    assert _derr(data, power) < np.inf
    assert _derr(data, power) == pytest.approx(_derr(data, product))


def test_user_defined_expression():
    class Centred(Expression):
        def evaluate(self, data=None, draws=None):
            return (data['A1'] - data['A1'].mean()).values

    a = Parameter('a', 0.1)
    model = MNLModel({1: a * Centred(), 2: a * A2})
    rng = np.random.default_rng(0)
    for _ in range(5):
        data = _design(rng)
        np.testing.assert_allclose(model._eval_gradient_tensor(data), _full_gradient(model, data))
        assert _derr(data, model) < np.inf


def test_simplify_and_dependencies():
    b = Parameter('b', 0.1)
    assert _simplify((b * A1).differentiate(b)) is A1
    assert _get_dependencies(_simplify((b * (A1 == 2) + b * B1).differentiate(b))) == ({'A1', 'B1'}, False)
    assert _get_dependencies(exp(b * A1)) == ({'A1'}, True)
    assert _get_dependencies(a := Attribute('x', 2)) == ({'x'}, False) and a.name == 'x'
