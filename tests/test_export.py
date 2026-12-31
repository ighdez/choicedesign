"""EffDesign.export_design: each value must be in its alternative."""

import openpyxl
import pytest

from choicedesign.design import EffDesign
from choicedesign.expressions import ASC, Attribute, Expression, Parameter

NAMES = {'alt1_cost': 'Cost', 'alt1_time': 'Time', 'alt2_cost': 'Cost', 'alt2_time': 'Time', 'alt2_park': 'Parking'}


@pytest.fixture
def case():
    X = c1, t1, c2, t2, p2 = [
        Attribute('alt1_cost', [1, 3, 5]), Attribute('alt1_time', [10, 20, 30]),
        Attribute('alt2_cost', [2, 4, 6]), Attribute('alt2_time', [15, 25, 35]), Attribute('alt2_park', [0, 1, 2])]
    b, t, p = Parameter('b', -.1), Parameter('t', -.02), Parameter('p', -.2)
    V = {1: b * c1 + t * t1, 2: b * c2 + t * t2 + p * p2, 3: ASC('none', -1)}
    design = EffDesign(X=X, ncs=6)
    initial = design.gen_initdesign(seed=1)
    initial.insert(0, 'CS', range(1, 7))
    return design, initial, V


def read(path):
    """Return the headers and, for each choice situation, {label: [value per alternative]}."""
    header, *rows = openpyxl.load_workbook(path).active.iter_rows(values_only=True)
    situations = []
    for row in rows:
        if row[0] is None:
            continue
        if str(row[0]).startswith('Choice situation'):
            situations.append({})
        else:
            situations[-1][row[0]] = list(row[1:])
    return list(header[1:]), situations


def expected(design):
    return [{'Cost': [r.alt1_cost, r.alt2_cost], 'Time': [r.alt1_time, r.alt2_time], 'Parking': [None, r.alt2_park]}
            for r in design.itertuples()]


def test_attribute_of_one_alternative_is_placed_in_it(case, tmp_path):
    design, initial, V = case
    design.export_design(initial, NAMES, tmp_path / 'x.xlsx', V=V)
    assert read(tmp_path / 'x.xlsx') == (['Alt 1', 'Alt 2'], expected(initial))


def test_utilities_of_the_last_optimisation_are_used(case, tmp_path):
    design, initial, V = case
    optimal = design.optimise(initial.drop(columns='CS'), V, iter_lim=50, seed=1)[0]
    blocked, _ = design.gen_blocks(optimal, n_blocks=2)
    design.export_design(blocked, NAMES, tmp_path / 'x.xlsx')
    book = openpyxl.load_workbook(tmp_path / 'x.xlsx')
    assert book.sheetnames == ['Block 1', 'Block 2']
    assert read(tmp_path / 'x.xlsx')[1] == expected(blocked[blocked.Block == 1])


def test_order_of_attr_names_does_not_change_the_alternative(case, tmp_path):
    design, initial, V = case
    design.export_design(initial, dict(reversed(NAMES.items())), tmp_path / 'x.xlsx', V=V)
    _, situations = read(tmp_path / 'x.xlsx')
    assert situations == expected(initial)
    assert list(situations[0]) == ['Parking', 'Time', 'Cost']   # rows do follow attr_names


def test_column_used_in_two_alternatives_is_shown_in_both(case, tmp_path):
    design, initial, V = case
    V[1] = V[1] + V[2]
    design.export_design(initial, {'alt2_park': 'Parking'}, tmp_path / 'x.xlsx', V=V)
    assert read(tmp_path / 'x.xlsx')[1][0] == {'Parking': [initial.alt2_park[0]] * 2}


def test_options_still_work(case, tmp_path):
    design, initial, V = case
    design.export_design(initial, NAMES, tmp_path / 'x.xlsx', V=V, opt_out=True, alt_names=['Bus', 'Car'])
    header, situations = read(tmp_path / 'x.xlsx')
    assert header == ['Bus', 'Car', 'Opt-out']
    assert situations == [{k: v + ['-'] for k, v in s.items()} for s in expected(initial)]
    with pytest.raises(ValueError, match='3 entries but 2'):
        design.export_design(initial, NAMES, tmp_path / 'y.xlsx', V=V, alt_names=['a', 'b', 'c'])


def test_level_names(case, tmp_path):
    design, initial, V = case
    names = {'alt2_park': {0: 'Free', 1: 'Paid'}}   # level 2 has no text
    design.export_design(initial, NAMES, tmp_path / 'x.xlsx', V=V, level_names=names)
    values = [s['Parking'][1] for s in read(tmp_path / 'x.xlsx')[1]]
    assert values == [{0: 'Free', 1: 'Paid', 2: 2}[x] for x in initial.alt2_park]
    with pytest.raises(ValueError, match="'alt9' of level_names"):
        design.export_design(initial, NAMES, tmp_path / 'y.xlsx', V=V, level_names={'alt9': {}})


def test_without_utilities_the_order_is_used_only_if_it_is_not_ambiguous(case, tmp_path):
    design, initial, _ = case
    complete = {k: v for k, v in NAMES.items() if v != 'Parking'}
    design.export_design(initial, complete, tmp_path / 'x.xlsx')
    assert read(tmp_path / 'x.xlsx')[1] == [{k: v for k, v in s.items() if k != 'Parking'} for s in expected(initial)]
    with pytest.raises(ValueError, match="alternatives 'Parking' belongs"):
        design.export_design(initial, NAMES, tmp_path / 'y.xlsx')
    assert not (tmp_path / 'y.xlsx').exists()


def test_columns_not_used_in_the_utilities(case, tmp_path):
    design, initial, V = case
    b, c1, c2 = Parameter('b', -.1), Attribute('alt1_cost', []), Attribute('alt2_cost', [])
    V = {1: b * c1, 2: b * c2}
    complete = {k: v for k, v in NAMES.items() if v != 'Parking'}
    design.export_design(initial, complete, tmp_path / 'x.xlsx', V=V)   # Time: one column per alternative
    assert read(tmp_path / 'x.xlsx')[1][0]['Time'] == [initial.alt1_time[0], initial.alt2_time[0]]
    with pytest.raises(ValueError, match='Parking'):
        design.export_design(initial, NAMES, tmp_path / 'y.xlsx', V=V)
    with pytest.raises(ValueError, match="alt2_time.*not used"):
        design.export_design(initial, NAMES, tmp_path / 'y.xlsx', V={1: b * c1 + Attribute('alt1_time', []), 2: b * c2})


def test_two_columns_with_the_same_label_in_one_alternative(case, tmp_path):
    design, initial, V = case
    with pytest.raises(ValueError, match='same display label'):
        design.export_design(initial, NAMES | {'alt2_park': 'Cost'}, tmp_path / 'x.xlsx', V=V)


def test_user_defined_expressions_use_the_order(case, tmp_path):
    class Custom(Expression):
        pass

    design, initial, V = case
    design.export_design(initial, {'alt1_cost': 'Cost', 'alt2_cost': 'Cost'}, tmp_path / 'x.xlsx', V=V | {1: Custom()})
    assert read(tmp_path / 'x.xlsx')[1][0] == {'Cost': [initial.alt1_cost[0], initial.alt2_cost[0]]}
