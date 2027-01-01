"""Tests of the Bayesian D-error (Db-error)."""

import numpy as np
import pytest

from choicedesign import criteria
from choicedesign.criteria import MNLModel, _db_derr, _derr, _prior_draws
from choicedesign.design import EffDesign
from choicedesign.expressions import Attribute, Parameter

PRIORS = {'b_A': (-0.5, 0.3), 'b_B': (0.6, None), 'b_C': (0.4, 0.2)}


def _problem(seed=1):
    """Two alternatives and three attributes; the prior of b_B is known."""
    X = [Attribute(f'alt{j}_{a}', [1, 2, 3]) for j in (1, 2) for a in 'ABC']
    betas = [Parameter(name, *prior) for name, prior in PRIORS.items()]
    V = {j + 1: sum((b * x for b, x in zip(betas[1:], X[3 * j + 1:3 * j + 3])), betas[0] * X[3 * j])
         for j in (0, 1)}
    design = EffDesign(X=X, ncs=12)
    return design, design.gen_initdesign(seed=seed), V, betas


def test_draws_have_one_column_per_uncertain_parameter():
    _, _, V, _ = _problem()
    draws = _prior_draws(MNLModel(V), 20000, np.random.default_rng(0))
    assert draws.shape == (20000, 2)
    assert draws.mean(axis=0) == pytest.approx([-0.5, 0.4], abs=0.01)
    assert draws.std(axis=0) == pytest.approx([0.3, 0.2], abs=0.01)


def test_error_is_the_mean_over_the_draws():
    _, init, V, betas = _problem()
    model = MNLModel(V)
    draws = np.array([[-0.5, 0.4], [-0.9, 0.1], [0.2, 0.6]])
    value = _db_derr(init, model, draws)
    assert value == _db_derr(init, model, draws)

    errors = []
    for a, c in draws:
        betas[0].prior, betas[2].prior = a, c
        errors.append(_derr(init, model))
    assert value == pytest.approx(np.mean(errors), rel=1e-12)


@pytest.mark.parametrize('algorithm, iterations', [('swap', 200), ('rsc', 200), ('federov', 5)])
def test_final_error_is_reproduced_by_evaluate(algorithm, iterations):
    """Every design is compared with the same draws, which depend on the seed."""
    design, init, V, _ = _problem()
    optimal, first, final, _, _ = design.optimise(
        init, V, algorithm=algorithm, bayes_draws=20, iter_lim=iterations, seed=7)
    assert final < first
    assert design.evaluate(init.assign(CS=1), V, bayes_draws=20, seed=7)[0] == pytest.approx(first, rel=1e-9)
    assert design.evaluate(optimal, V, bayes_draws=20, seed=7)[0] == pytest.approx(final, rel=1e-9)


def test_same_seed_same_design():
    results = []
    for _ in range(2):
        design, init, V, _ = _problem()
        results.append(design.optimise(init, V, bayes_draws=10, iter_lim=100, seed=3))
    assert results[0][0].equals(results[1][0])
    assert results[0][2] == results[1][2]


def test_priors_are_not_changed():
    design, init, V, betas = _problem()
    design.optimise(init, V, bayes_draws=10, iter_lim=50, seed=1)
    assert [b.prior for b in betas] == [prior for prior, _ in PRIORS.values()]


def test_priors_are_restored_after_an_error(monkeypatch):
    _, init, V, betas = _problem()
    model = MNLModel(V)

    def fail(design, model):
        raise RuntimeError('stop')

    monkeypatch.setattr(criteria, '_derr', fail)
    with pytest.raises(RuntimeError, match='stop'):
        _db_derr(init, model, np.array([[9.0, 9.0]]))
    assert [b.prior for b in betas] == [prior for prior, _ in PRIORS.values()]


def test_without_uncertain_priors_it_is_the_d_error():
    design, init, V, betas = _problem()
    for b in betas:
        b.prior_std = None
    init = init.assign(CS=1)
    assert design.evaluate(init, V, bayes_draws=10, seed=1)[0] == design.evaluate(init, V)[0]
