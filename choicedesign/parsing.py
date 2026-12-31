"""Read utility functions and conditions written as text.

The text is never executed: it is converted to a syntax tree, and only the
elements listed below are accepted. Anything else raises ``ValueError``.

- Numbers and the names of attributes and parameters.
- ``+``, ``-``, ``*``, ``/``, ``**`` and parentheses.
- Comparisons: ``==``, ``!=``, ``<``, ``<=``, ``>`` and ``>=``.
- The functions ``exp()`` and ``log()``.
"""

import ast
import difflib
import keyword
import math
import operator
import unicodedata
import warnings
from typing import List

from choicedesign.expressions import Attribute, Constant, Expression, Neg, Parameter, exp, log

_MAX_LENGTH = 10_000   # characters
_MAX_DEPTH = 200       # nested operations; a sum of n terms has depth n

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_FUNCTIONS = {'exp': exp, 'log': log}


def _normalise(name: str) -> str:
    # Python applies this normalisation to the names it reads
    return unicodedata.normalize('NFKC', name)


def _shorten(text: str) -> str:
    return text if len(text) <= 80 else text[:77] + '...'


def _parse_expression(text: str, names: dict, kind: str = 'name') -> Expression:
    """Convert text to an :class:`~choicedesign.expressions.Expression`.

    Parameters
    ----------
    text : str
        The expression.
    names : dict
        Maps each accepted name to its Attribute or Parameter.
    kind : str
        How to call the names in error messages, e.g. ``'attribute'``.

    Returns
    -------
    Expression
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected a string, got {type(text).__name__}")
    if len(text) > _MAX_LENGTH:
        raise ValueError(f"Expression is too long: {len(text)} characters (maximum {_MAX_LENGTH})")

    text = ' '.join(text.split())
    where = f"in expression '{_shorten(text)}'"
    if not text:
        raise ValueError("Cannot parse expression: it is empty")
    if '#' in text:
        # Python would silently ignore the rest of the text
        raise ValueError(f"Unsupported character '#' {where}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tree = ast.parse(text, mode='eval')
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        detail = error.msg if isinstance(error, SyntaxError) and error.msg else 'invalid text'
        raise ValueError(f"Cannot parse expression: '{_shorten(text)}' ({detail})") from None

    known = {_normalise(name): value for name, value in names.items()}

    def unknown_name(name):
        close = difflib.get_close_matches(name, known, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ''
        return ValueError(
            f"Unknown {kind} '{_shorten(name)}' {where}.{hint} Known {kind}s: {list(names)}")

    def build(node, depth):
        if depth > _MAX_DEPTH:
            raise ValueError(f"Expression is too complex: more than {_MAX_DEPTH} nested operations {where}")

        if isinstance(node, ast.Name):
            if node.id not in known:
                raise unknown_name(node.id)
            return known[node.id]

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            try:
                value = float(node.value)
            except OverflowError:
                value = math.inf
            if not math.isfinite(value):
                raise ValueError(f"Number is too large {where}")
            return Constant(value)

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.BitXor):
                raise ValueError(f"Unsupported operator '^' {where}. Use '**' for powers")
            if type(node.op) in _OPERATORS:
                return _OPERATORS[type(node.op)](build(node.left, depth + 1), build(node.right, depth + 1))
            raise ValueError(f"Unsupported operator {where}: {type(node.op).__name__}")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = build(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return value
            return Constant(-value.value) if isinstance(value, Constant) else Neg(value)

        if isinstance(node, ast.Compare):
            if len(node.ops) > 1:
                raise ValueError(f"Chained comparisons are not supported {where}. Write each one separately")
            if type(node.ops[0]) in _COMPARISONS:
                return _COMPARISONS[type(node.ops[0])](
                    build(node.left, depth + 1), build(node.comparators[0], depth + 1))

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _FUNCTIONS:
                raise ValueError(
                    f"Unknown function '{_shorten(node.func.id)}' {where}. "
                    f"Known functions: {list(_FUNCTIONS)}")
            if len(node.args) != 1 or node.keywords:
                raise ValueError(f"Function '{node.func.id}' takes one argument {where}")
            return _FUNCTIONS[node.func.id](build(node.args[0], depth + 1))

        if isinstance(node, ast.Tuple):
            raise ValueError(f"Unsupported ',' {where}. Use a point for decimals")

        raise ValueError(f"Unsupported element {where}: {type(node).__name__}")

    return build(tree.body, 1)


def parse_utility(text: str, X: List[Attribute], params: List[Parameter]) -> Expression:
    """Read a utility function written as text.

    The result is the same expression that would be obtained by writing the
    function in Python. The text is not executed, so it is safe to read text
    that comes from a file or a form.

    Accepts numbers, the names of attributes and parameters, ``+``, ``-``,
    ``*``, ``/``, ``**``, parentheses, comparisons such as ``(alt1_A == 2)``
    for dummy coding, and the functions ``exp()`` and ``log()``. Line breaks
    are ignored.

    Parameters
    ----------
    text : str
        The utility function, e.g. ``'asc_1 + beta_A * alt1_A'``.
    X : list[Attribute]
        Attributes that can be used in the text, referred to by their ``name``.
    params : list[Parameter]
        Parameters and ASCs that can be used in the text, referred to by their
        ``name``. Use the same objects for all alternatives.

    Returns
    -------
    Expression
        Utility function, to be used in the ``V`` argument of
        :meth:`~choicedesign.design.EffDesign.optimise`.

    Raises
    ------
    ValueError
        If the text is not a valid expression, uses an unknown name or an
        element that is not supported, or if two attributes or parameters
        share the same name.

    Examples
    --------
    >>> from choicedesign.expressions import Attribute, Parameter
    >>> from choicedesign.parsing import parse_utility
    >>> X = [Attribute('alt1_A', [1, 2, 3]), Attribute('alt2_A', [1, 2, 3])]
    >>> params = [Parameter('beta_A', -0.1)]
    >>> V = {1: parse_utility('beta_A * alt1_A', X, params),
    ...      2: parse_utility('beta_A * alt2_A', X, params)}
    """
    names = {}
    seen = set()
    for item in [*X, *params]:
        name = item.name
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(
                f"The name '{_shorten(name)}' cannot be used in a text expression. Use only "
                "letters, numbers and '_', do not start with a number, and avoid Python keywords")
        if _normalise(name) in seen:
            raise ValueError(f"The name '{_shorten(name)}' is used more than once")
        seen.add(_normalise(name))
        names[name] = item

    return _parse_expression(text, names)
