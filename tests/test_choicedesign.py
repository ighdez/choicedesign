import tomllib
from pathlib import Path

import numpy as np
import pytest

from choicedesign import __version__
from choicedesign.algorithms import _Progress, _improves
from choicedesign.utils import _parse_condition
from choicedesign.design import EffDesign
from choicedesign.expressions import Attribute, Parameter


def test_version():
    # The version is written in two places: make sure they agree
    pyproject = Path(__file__).parents[1] / 'pyproject.toml'
    project = tomllib.loads(pyproject.read_text(encoding='utf-8'))['project']
    assert __version__ == project['version']


# ---------------------------------------------------------------------------
# _parse_condition unit tests
# ---------------------------------------------------------------------------

NAMES = ['alt1_A', 'alt1_B', 'alt2_A', 'alt2_B']

# 3 rows, 4 columns
DESMAT = np.array([
    [1, 10,   2, 15  ],   # row 0: alt1_A < alt2_A
    [3, 15,   1, 10  ],   # row 1: alt1_A > alt2_A, alt1_B > 10
    [2, 15.5, 1, 10  ],   # row 2: alt1_A > alt2_A, alt1_B > 10
], dtype=float)


def test_parse_condition_binary_attributes():
    f = _parse_condition('alt1_A > alt2_A', NAMES)
    result = f(DESMAT)
    np.testing.assert_array_equal(result, [False, True, True])


def test_parse_condition_binary_numeric():
    f = _parse_condition('alt1_B > 10', NAMES)
    result = f(DESMAT)
    np.testing.assert_array_equal(result, [False, True, True])


def test_parse_condition_ifthen():
    # if alt1_B > 10 then alt2_A < 3  =>  NOT(alt1_B > 10) OR alt2_A < 3
    # row 0: NOT(False) OR True  = True
    # row 1: NOT(True)  OR True  = True
    # row 2: NOT(True)  OR True  = True
    f = _parse_condition('if alt1_B > 10 then alt2_A < 3', NAMES)
    result = f(DESMAT)
    np.testing.assert_array_equal(result, [True, True, True])


def test_parse_condition_ifthen_violated():
    # if alt1_A > 1 then alt2_A < 2  =>  NOT(alt1_A > 1) OR alt2_A < 2
    # row 0: NOT(False) OR False = True   (antecedent false -> implication holds)
    # row 1: NOT(True)  OR True  = True
    # row 2: NOT(True)  OR True  = True
    desmat = np.array([
        [1, 10, 3, 15],   # alt2_A=3, but alt1_A=1 so antecedent is false
        [3, 15, 1, 10],
        [2, 15, 1, 10],
    ], dtype=float)
    f = _parse_condition('if alt1_A > 1 then alt2_A < 2', NAMES)
    result = f(desmat)
    np.testing.assert_array_equal(result, [True, True, True])

    # Now a row that actually violates: alt1_A=3 (>1) and alt2_A=3 (not <2)
    desmat_bad = np.array([[3, 10, 3, 15]], dtype=float)
    assert not np.all(f(desmat_bad))


def test_parse_condition_compound_and():
    # alt1_A > alt2_A & alt1_B > 10
    f = _parse_condition('alt1_A > alt2_A & alt1_B > 10', NAMES)
    result = f(DESMAT)
    np.testing.assert_array_equal(result, [False, True, True])


def test_parse_condition_single_row_slice():
    f = _parse_condition('alt1_A > alt2_A', NAMES)
    assert np.all(f(DESMAT[1:2, :]))   # row 1 satisfies
    assert not np.all(f(DESMAT[0:1, :]))  # row 0 does not


def test_parse_condition_unknown_attribute_raises():
    with pytest.raises(ValueError, match="Unknown attribute 'al1t_A'"):
        _parse_condition('al1t_A > alt2_A', NAMES)


def test_parse_condition_unknown_rhs_raises():
    with pytest.raises(ValueError, match="Unknown attribute 'unknown_col'"):
        _parse_condition('alt1_A > unknown_col', NAMES)


def test_parse_condition_malformed_raises():
    with pytest.raises(ValueError, match="Cannot parse condition"):
        _parse_condition('alt1_A', NAMES)


# ---------------------------------------------------------------------------
# Integration tests: gen_initdesign and optimise respect conditions
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_design():
    alt1_A = Attribute('alt1_A', [1, 2, 3])
    alt1_B = Attribute('alt1_B', [10, 15, 15.5])
    alt2_A = Attribute('alt2_A', [1, 2, 3])
    alt2_B = Attribute('alt2_B', [10, 15, 15.5])
    return EffDesign(X=[alt1_A, alt1_B, alt2_A, alt2_B], ncs=12), alt1_A, alt1_B, alt2_A, alt2_B


def test_initdesign_respects_binary_condition(simple_design):
    design, *_ = simple_design
    init = design.gen_initdesign(cond=['alt1_A > alt2_A'], seed=0)
    desmat = init.to_numpy(dtype=float)
    assert np.all(desmat[:, 0] > desmat[:, 2])


def test_initdesign_respects_ifthen_condition(simple_design):
    design, *_ = simple_design
    init = design.gen_initdesign(cond=['if alt1_B > 10 then alt2_A < 3'], seed=0)
    desmat = init.to_numpy(dtype=float)
    # where alt1_B > 10, alt2_A must be < 3
    mask = desmat[:, 1] > 10
    assert np.all(desmat[mask, 2] < 3)


def test_initdesign_bad_attr_raises(simple_design):
    design, *_ = simple_design
    with pytest.raises(ValueError, match="Unknown attribute"):
        design.gen_initdesign(cond=['al1t_A > alt2_A'])


def test_optimise_respects_conditions(simple_design):
    design, alt1_A, alt1_B, alt2_A, alt2_B = simple_design
    init = design.gen_initdesign(cond=['alt1_A > alt2_A'], seed=0)

    beta_A = Parameter('beta_A', -0.1)
    beta_B = Parameter('beta_B', -0.02)
    V = {1: beta_A * alt1_A + beta_B * alt1_B,
         2: beta_A * alt2_A + beta_B * alt2_B}

    result = design.optimise(init, V=V, time_lim=0.05)
    final = result[0].drop('CS', axis=1).to_numpy(dtype=float)
    assert np.all(final[:, 0] > final[:, 2])


# ---------------------------------------------------------------------------
# Singular initial design (infinite D-error)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('algorithm, iter_lim', [('swap', 300), ('rsc', 300), ('federov', 5)])
def test_optimise_recovers_from_singular_initial_design(algorithm, iter_lim):
    levels = [1, 2, 3]
    alt1_A, alt1_B = Attribute('alt1_A', levels), Attribute('alt1_B', levels)
    alt2_A, alt2_B = Attribute('alt2_A', levels), Attribute('alt2_B', levels)
    beta_A, beta_B = Parameter('beta_A', -0.1), Parameter('beta_B', 0.1)
    V = {1: beta_A * alt1_A + beta_B * alt1_B,
         2: beta_A * alt2_A + beta_B * alt2_B}

    design = EffDesign(X=[alt1_A, alt1_B, alt2_A, alt2_B], ncs=9)
    # With seed=3 the first pair drawn by 'swap' has equal levels
    init = design.gen_initdesign(seed=3)

    # Make A and B perfectly collinear, so the information matrix is singular
    init['alt1_B'] = init['alt1_A']
    init['alt2_B'] = init['alt2_A']

    _, init_perf, final_perf, _, _ = design.optimise(
        init, V, algorithm=algorithm, iter_lim=iter_lim)
    assert init_perf == np.inf
    assert final_perf < np.inf


# ---------------------------------------------------------------------------
# Ties: differences due to rounding are not improvements
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('new, current, expected', [
    (0.5 * (1 - 3e-16), 0.5, False),
    (0.5 * (1 - 1e-10), 0.5, False),
    (0.5 * (1 - 1e-8), 0.5, True),
    (0.5, 0.5, False),
    (0.6, 0.5, False),
    (0.5, np.inf, True),
    (np.inf, np.inf, False),
    (np.inf, 0.5, False),
])
def test_improves(new, current, expected):
    assert _improves(new, current) == expected


@pytest.mark.parametrize('algorithm, iter_lim', [('swap', 50), ('rsc', 50), ('federov', 3)])
@pytest.mark.parametrize('gain, accepted', [(1e-15, False), (1e-3, True)])
def test_ties_do_not_change_the_design(monkeypatch, algorithm, iter_lim, gain, accepted):
    # Every design evaluated is better than the previous one by a relative `gain`
    value = [1.0]

    def criterion(design, model):
        value[0] *= 1 - gain
        return np.float64(value[0])

    monkeypatch.setattr('choicedesign.design._derr', criterion)
    events = []
    _, _, init, result = _optimise_simple(algorithm, iter_lim, callback=events.append)
    changed = not np.array_equal(result[0].drop(columns='CS'), init)
    assert changed == accepted
    assert any(e['event'] == 'improvement' for e in events) == accepted


# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------

ALGORITHMS = [('swap', 300), ('rsc', 300), ('federov', 8)]


def _optimise_simple(algorithm, iter_lim, callback=None):
    levels = [1, 2, 3]
    alt1_A, alt1_B = Attribute('alt1_A', levels), Attribute('alt1_B', levels)
    alt2_A, alt2_B = Attribute('alt2_A', levels), Attribute('alt2_B', levels)
    beta_A, beta_B = Parameter('beta_A', -0.1), Parameter('beta_B', 0.1)
    V = {1: beta_A * alt1_A + beta_B * alt1_B,
         2: beta_A * alt2_A + beta_B * alt2_B}
    design = EffDesign(X=[alt1_A, alt1_B, alt2_A, alt2_B], ncs=9)
    init = design.gen_initdesign(cond=['alt1_A + alt2_A > 2'], seed=1)
    result = design.optimise(init, V, algorithm=algorithm, iter_lim=iter_lim, callback=callback)
    return design, V, init, result


@pytest.mark.parametrize('algorithm, iter_lim', ALGORITHMS)
def test_callback_reports_each_improvement(algorithm, iter_lim):
    events = []
    design, V, init, result = _optimise_simple(algorithm, iter_lim, events.append)
    optimal, init_perf, final_perf, _, _ = result

    assert events[0]['event'] == 'start'
    assert events[0]['perf'] == init_perf
    np.testing.assert_array_equal(events[0]['design'], init)

    improvements = [e for e in events if e['event'] == 'improvement']
    assert improvements
    perfs = [init_perf] + [e['perf'] for e in improvements]
    assert all(new < old for old, new in zip(perfs, perfs[1:]))

    # Each design matches its reported error and satisfies the conditions
    for e in improvements:
        assert (e['design']['alt1_A'] + e['design']['alt2_A'] > 2).all()
        with_cs = e['design'].copy()
        with_cs.insert(0, 'CS', range(1, 10))
        assert design.evaluate(with_cs, V)[0] == pytest.approx(e['perf'])

    # The last one is the design returned by optimise()
    assert improvements[-1]['perf'] == final_perf
    np.testing.assert_array_equal(improvements[-1]['design'], optimal.drop(columns='CS'))


@pytest.mark.parametrize('algorithm, iter_lim', ALGORITHMS)
def test_callback_does_not_change_the_result(algorithm, iter_lim):
    def spoil(info):
        if info['design'] is not None:
            info['design'].iloc[:, :] = 0

    *_, without = _optimise_simple(algorithm, iter_lim)
    *_, with_callback = _optimise_simple(algorithm, iter_lim, spoil)
    np.testing.assert_array_equal(without[0], with_callback[0])
    assert without[1:] == with_callback[1:]


@pytest.mark.parametrize('algorithm, iter_lim', ALGORITHMS)
def test_callback_exception_stops_the_optimisation(algorithm, iter_lim):
    class Stop(Exception):
        pass

    def stop(info):
        if info['event'] == 'improvement':
            raise Stop

    with pytest.raises(Stop):
        _optimise_simple(algorithm, iter_lim, stop)


def test_federov_reports_progress_within_an_iteration(monkeypatch):
    # With no minimum interval, every candidate is reported
    monkeypatch.setattr(_Progress.__init__, '__defaults__', (0.0,))
    events = []
    _optimise_simple('federov', 2, events.append)   # a single iteration
    progress = [e for e in events if e['event'] == 'progress']
    assert len(progress) > 10
    assert all(e['iteration'] == 1 and e['design'] is None for e in progress)


@pytest.mark.parametrize('n_blocks', [2, 3])
def test_blocks_ignore_ties(n_blocks):
    # Exchanging the numbers of two blocks gives the same correlation, except for rounding
    X = [Attribute(name, [1, 2, 3]) for name in ('A', 'B', 'C')]
    design = EffDesign(X=X, ncs=6)
    for seed in range(40):
        init = design.gen_initdesign(seed=seed)
        init.insert(0, 'CS', range(1, 7))
        _, history = design.gen_blocks(init, n_blocks=n_blocks)
        assert all(_improves(new, old) for old, new in zip(history, history[1:]))
