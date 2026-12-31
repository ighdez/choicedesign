"""Tests for utility functions and conditions written as text."""

import numpy as np
import pandas as pd
import pytest

from choicedesign.criteria import MNLModel, _derr
from choicedesign.design import EffDesign
from choicedesign.expressions import ASC, Attribute, Parameter, exp, log
from choicedesign.parsing import parse_utility
from choicedesign.utils import _parse_condition

A1, A2 = Attribute('A1', [1, 2, 3]), Attribute('A2', [1, 2, 3])
B1, B2 = Attribute('B1', [1, 2, 4]), Attribute('B2', [1, 2, 4])
X = [A1, B1, A2, B2]
NAMES = [x.name for x in X]
asc, a, b = ASC('asc', 0.5), Parameter('a', -0.1), Parameter('b', 0.2)
PARAMS = [asc, a, b]
DATA = pd.DataFrame(np.random.default_rng(0).choice([1.0, 2.0, 4.0], size=(12, 4)), columns=NAMES)


@pytest.mark.parametrize('text, expected', [
    ('asc + a * A1 + b * B1', asc + a * A1 + b * B1),
    ('a * (A1 == 2) + b * (A1 == 4)', a * (A1 == 2) + b * (A1 == 4)),
    ('a*(A1!=2) + b*(A1<2) + a*(B1<=2) + b*(B1>2) + a*(B1>=4)',
     a * (A1 != 2) + b * (A1 < 2) + a * (B1 <= 2) + b * (B1 > 2) + a * (B1 >= 4)),
    ('-a * A1 ** 2 - (b - 1) / B1', -a * A1 ** 2 - (b - 1) / B1),
    ('exp(a * A1) + b * log(B1) + 1.5e-1', exp(a * A1) + b * log(B1) + 1.5e-1),
    ('+a * -2 * A1', a * -2 * A1),
    ('  a * A1\n   + b * B1\n', a * A1 + b * B1),
])
def test_text_gives_the_same_utility_as_python(text, expected):
    parsed = parse_utility(text, X, PARAMS)
    np.testing.assert_array_equal(parsed.evaluate(DATA), expected.evaluate(DATA))

    V2 = a * A2 + b * B2
    from_text, from_python = MNLModel({1: parsed, 2: V2}), MNLModel({1: expected, 2: V2})
    assert {id(p) for p in from_text.params} == {id(p) for p in from_python.params}
    assert _derr(DATA, from_text) == _derr(DATA, MNLModel({1: expected, 2: V2}, from_text.params))


def test_text_gives_the_same_design_as_python():
    design = EffDesign(X=X, ncs=12)
    V = {1: asc + a * A1 + b * B1, 2: a * A2 + b * B2, 3: a * 0}
    V_text = {1: parse_utility('asc + a * A1 + b * B1', X, PARAMS),
              2: parse_utility('a * A2 + b * B2', X, PARAMS), 3: parse_utility('0', X, PARAMS)}
    init = design.gen_initdesign(seed=1)
    python = design.optimise(init, V, iter_lim=300, seed=1)
    text = design.optimise(init, V_text, iter_lim=300, seed=1)
    np.testing.assert_array_equal(python[0], text[0])
    assert python[1:] == text[1:]


REJECTED = [
    '__import__("os").system("echo")', 'A1.__class__', 'a.prior', 'A1[0]', '[A1]', '{A1: 1}',
    '(lambda: 1)()', 'exp.__globals__', 'exp(A1)(1)', 'eval(A1)', 'print(1)', 'open("x")',
    'exp(A1, B1)', 'exp()', 'exp(x=A1)', 'exp(*A1)', '"a"', "f'{A1}'", 'b"a"', 'True', 'None', '...', '1j',
    '(A1 := 2)', 'A1 if B1 else A2', '[x for x in A1]', 'A1 and B1', 'not A1', '~A1', 'A1 @ B1',
    'A1 % 2', 'A1 // 2', 'A1 << 2', 'A1 | B1', 'A1 is B1', 'A1 in B1', 'await A1', 'yield',
    'import os', 'A1; B1', 'A1 = 2', 'del A1',
]


@pytest.mark.parametrize('text', REJECTED)
def test_code_is_rejected(text):
    with pytest.raises(ValueError):
        parse_utility(text, X, PARAMS)
    with pytest.raises(ValueError):
        _parse_condition(f'{text} > 1', NAMES)


@pytest.mark.parametrize('text, message', [
    ('a * A1 + beta * B1', "Unknown name 'beta'"),
    ('asc_ + a * A1', "Did you mean 'asc'"),
    ('a * A1 +', 'Cannot parse expression'),
    ('(a * A1', 'Cannot parse expression'),
    ('2A1', 'Cannot parse expression'),
    ('', 'empty'),
    ('   ', 'empty'),
    ('a * A1 ^ 2', r"Use '\*\*' for powers"),
    ('0,5 * A1', 'Use a point for decimals'),
    ('a * (1 < A1 < 3)', 'Chained comparisons'),
    ('sqrt(A1)', "Unknown function 'sqrt'"),
    ('a * A1 # + b * B1', "Unsupported character '#'"),
    ('a\0', 'Cannot parse expression'),
    ('1e999 * A1', 'Number is too large'),
    ('9' * 400, 'Number is too large'),
    ('9' * 9000, 'Cannot parse expression'),
    ('a * A1 + ' * 2000 + 'asc', 'too long'),
    ('+'.join(['A1'] * 1000), 'too complex'),
    ('-' * 1000 + 'A1', 'too complex|Cannot parse'),
    ('(' * 1000 + 'A1' + ')' * 1000, 'Cannot parse expression'),
])
def test_clear_errors(text, message):
    with pytest.raises(ValueError, match=message) as error:
        parse_utility(text, X, PARAMS)
    assert len(str(error.value)) < 400


def test_powers_of_numbers_are_not_expanded():
    with np.errstate(over='ignore'):
        assert parse_utility('9 ** 9 ** 9', X, PARAMS).evaluate() == np.inf


def test_text_must_be_a_string():
    with pytest.raises(TypeError):
        parse_utility(3, X, PARAMS)
    with pytest.raises(TypeError):
        _parse_condition(3, NAMES)


@pytest.mark.parametrize('name', ['travel time', '1A', 'if', '', 'a-b', 'x; y'])
def test_names_that_cannot_be_used(name):
    with pytest.raises(ValueError, match='cannot be used'):
        parse_utility('1', [Attribute(name, [1, 2])], [])


def test_repeated_names():
    with pytest.raises(ValueError, match='more than once'):
        parse_utility('a', [Attribute('a', [1, 2])], [a])


def test_names_with_accents():
    # 'tama\u00f1o' written with one or with two characters for the last 'n~'
    composed, decomposed = 'tama\u00f1o', 'taman\u0303o'
    x = Attribute(decomposed, [1, 2])
    assert parse_utility(composed, [x], []) is x
    assert parse_utility(decomposed, [x], []) is x


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text, expected', [
    ('A1 ** 2 > B1', lambda d: d.A1 ** 2 > d.B1),
    ('exp(A1) > 5 * log(B1) + 3', lambda d: np.exp(d.A1) > 5 * np.log(d.B1) + 3),
    ('(A1 > 1) & (B1 < 4)', lambda d: (d.A1 > 1) & (d.B1 < 4)),
    ('IF (A1 > 1) THEN (B1 < 4)', lambda d: ~(d.A1 > 1) | (d.B1 < 4)),
    ('(A1 > 1) + (B1 > 1) <= 1', lambda d: (d.A1 > 1).astype(int) + (d.B1 > 1) <= 1),
    ('A1 != +2', lambda d: d.A1 != 2),
    ('1 < 2', lambda d: d.A1 == d.A1),
    ('1 > 2', lambda d: d.A1 != d.A1),
])
def test_conditions(text, expected):
    result = _parse_condition(text, NAMES)(DATA.to_numpy())
    assert result.dtype == bool
    np.testing.assert_array_equal(result, expected(DATA))


@pytest.mark.parametrize('text, message', [
    ('A1 > B3', "Unknown attribute 'B3'"),
    ('A1 = 2', "Use '==' to compare"),
    ('A1 > 1 and B1 > 1', "join conditions with '&'"),
    ('A1 > 1 or B1 > 1', "'or'"),
    ('1 < A1 < 3', 'Chained comparisons'),
    ('A1 + B1', 'must be a comparison'),
    ('if A1 > 1', 'if ... then'),
    ('A1 > 1 &', "next to '&'"),
    ('', 'empty'),
    ('A1 > 1 # comment', "Unsupported character '#'"),
])
def test_condition_errors(text, message):
    with pytest.raises(ValueError, match=message):
        _parse_condition(text, NAMES)


def test_condition_suggests_similar_names():
    with pytest.raises(ValueError, match="Unknown attribute 'alt1_cst'.*Did you mean 'alt1_cost'"):
        _parse_condition('alt1_cst > 2', ['alt1_cost', 'alt1_time'])


def test_longest_accepted_utility_can_be_optimised():
    # 199 sums of products: the deepest expression that is accepted
    text = 'a * A1 + b * B1' + ' + a * 0' * 197
    V = {1: parse_utility(text, X, PARAMS), 2: parse_utility('a * A2 + b * B2', X, PARAMS)}
    with pytest.raises(ValueError, match='too complex'):
        parse_utility(text + ' + a * 0', X, PARAMS)
    design = EffDesign(X=X, ncs=12)
    init = design.gen_initdesign(seed=1)
    assert design.optimise(init, V, iter_lim=20)[2] < np.inf
