"""Optimality criteria for discrete choice experimental designs.

Provides:

- :class:`MNLModel` — a pre-compiled MNL model used inside the optimisation loop.
- ``_derr`` — D-error (D-efficient design criterion).
- ``_db_derr`` — Db-error (Bayesian D-efficient, averaged over prior draws).
- ``_aerr`` — A-error (average parameter variance).
- ``_cerr`` — C-error (WTP variance via delta method).
- ``_serr`` — S-error (sample size needed for significant parameters).
- ``_utility_balance`` — utility balance ratio.
"""

import numpy as np
import pandas as pd
from typing import List

from choicedesign.expressions import (
    Expression, Parameter, ASC, get_unique_params, _get_dependencies, _simplify)


class _Columns:
    """Design matrix as a NumPy array, with access to columns by name.

    Reading a column this way is much faster than from a DataFrame.
    """

    def __init__(self, data: pd.DataFrame):
        self.x = data.to_numpy()
        self.names = list(data.columns)
        self._by_name = dict(zip(self.names, self.x.T))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, name):
        return self._by_name[name]


class MNLModel:
    """Pre-compiled MNL model for efficient repeated evaluation.

    Symbolic differentiation of the utility functions with respect to
    each parameter is performed **once** at construction time.  All
    subsequent calls (information matrix, probabilities, D-error) are
    pure NumPy operations, making this suitable for the inner loop of
    the swapping algorithm.

    Derivatives that do not depend on the parameters are stored, and only
    those that use a column that changed since the previous design are
    evaluated again. If the utility functions are linear in the parameters,
    this covers all of them, so they are evaluated once per design no matter
    how many Bayesian draws are used.

    Parameters
    ----------
    V : dict[int, Expression]
        Utility functions, e.g. ``{1: V1, 2: V2}``.
    params : list[Parameter], optional
        Ordered list of parameters.  If *None*, extracted automatically
        from ``V`` via :func:`get_unique_params`.
    """

    def __init__(self, V: dict, params: List[Parameter] = None):
        self.V = V
        self.params = params if params is not None else get_unique_params(V)

        # Pre-compute symbolic derivative expressions: deriv_exprs[j][k]
        # so we never pay the Python-tree traversal cost inside the hot loop.
        self._deriv_exprs: List[List[Expression]] = []
        for v_expr in V.values():
            self._deriv_exprs.append(
                [_simplify(v_expr.differentiate(p)) for p in self.params]
            )

        # Classify derivatives: entries (j, k, expression, attribute names)
        # that depend only on the design, and the rest (j, k, expression)
        self._design_derivs = []
        self._other_derivs = []
        known = [_get_dependencies(v)[0] is not None for v in V.values()]
        for j, deriv_row in enumerate(self._deriv_exprs):
            for k, deriv_expr in enumerate(deriv_row):
                attributes, has_params = _get_dependencies(deriv_expr)
                known.append(attributes is not None)
                if has_params:
                    self._other_derivs.append((j, k, deriv_expr))
                else:
                    self._design_derivs.append((j, k, deriv_expr, attributes))

        # User-defined expressions may need the original DataFrame
        self._use_columns = all(known)

        # Last design evaluated and its gradient tensor
        self._last_names = None
        self._last_x = None
        self._G = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare(self, data: pd.DataFrame):
        """Convert the design to the fastest format its expressions accept."""
        return _Columns(data) if self._use_columns else data

    def _eval_utilities(self, data: pd.DataFrame) -> np.ndarray:
        """Evaluate utility functions.

        Returns
        -------
        np.ndarray, shape (ncs, J)
        """
        ncs = len(data)
        J = len(self.V)
        U = np.empty((ncs, J))
        for j, v_expr in enumerate(self.V.values()):
            val = v_expr.evaluate(data)
            U[:, j] = val if not np.isscalar(val) else val
        return U

    def _eval_probs(self, data: pd.DataFrame) -> np.ndarray:
        """Compute MNL choice probabilities.

        Returns
        -------
        np.ndarray, shape (ncs, J)
        """
        U = self._eval_utilities(data)
        # Subtract row-wise max for numerical stability before exp
        U -= U.max(axis=1, keepdims=True)
        eU = np.exp(U)
        return eU / eU.sum(axis=1, keepdims=True)

    def _eval_gradient_tensor(self, data: pd.DataFrame) -> np.ndarray:
        """Evaluate the gradient tensor ∂V_j/∂β_k over all rows.

        Returns
        -------
        np.ndarray, shape (ncs, J, K)
            Entry [n, j, k] = ∂V_j/∂β_k evaluated at design row n.
        """
        columns = data if isinstance(data, _Columns) else _Columns(data)
        x, names = columns.x, columns.names

        if (self._last_x is not None and x.shape == self._last_x.shape
                and names == self._last_names):
            G = self._G
            changed = {names[i] for i in np.flatnonzero((x != self._last_x).any(axis=0))}
        else:
            G = np.zeros((len(x), len(self.V), len(self.params)))
            changed = None   # nothing stored for this design: evaluate all

        # Forget the stored design until G is complete, in case of an error
        self._last_x = None

        if changed is None or changed:
            for j, k, deriv_expr, attributes in self._design_derivs:
                if changed is None or not attributes.isdisjoint(changed):
                    G[:, j, k] = deriv_expr.evaluate(data)

        for j, k, deriv_expr in self._other_derivs:
            G[:, j, k] = deriv_expr.evaluate(data)

        self._G = G
        self._last_names = names
        self._last_x = x.copy()

        return G.copy()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def information_matrix(self, data: pd.DataFrame) -> np.ndarray:
        """Compute the MNL Fisher information matrix.

        The information matrix is:

        .. math::

            I_{kl} = \\sum_n \\left[
                \\sum_j P_{nj}\\, x_{njk}\\, x_{njl}
                - \\left(\\sum_j P_{nj}\\, x_{njk}\\right)
                  \\left(\\sum_j P_{nj}\\, x_{njl}\\right)
            \\right]

        where :math:`x_{njk} = \\partial V_j / \\partial \\beta_k`
        at design row *n*.

        Parameters
        ----------
        data : pd.DataFrame
            Design matrix (rows = choice situations).

        Returns
        -------
        np.ndarray, shape (K, K)
        """
        data = self._prepare(data)
        P = self._eval_probs(data)           # (ncs, J)
        G = self._eval_gradient_tensor(data)  # (ncs, J, K)

        # term1[k,l] = Σ_n Σ_j P_nj · x_njk · x_njl
        term1 = np.einsum('nj,njk,njl->kl', P, G, G)

        # weighted_g[n,k] = Σ_j P_nj · x_njk
        weighted_g = np.einsum('nj,njk->nk', P, G)  # (ncs, K)

        # term2[k,l] = Σ_n (Σ_j P_nj x_njk)(Σ_j P_nj x_njl)
        term2 = np.einsum('nk,nl->kl', weighted_g, weighted_g)

        return term1 - term2

    def probabilities(self, data: pd.DataFrame) -> np.ndarray:
        """Return MNL choice probabilities.

        Returns
        -------
        np.ndarray, shape (ncs, J)
        """
        return self._eval_probs(self._prepare(data))


# ---------------------------------------------------------------------------
# Criteria functions
# ---------------------------------------------------------------------------

def _derr(design: pd.DataFrame, model: MNLModel) -> float:
    """D-error of a design given a compiled MNL model.

    The D-error is defined as:

    .. math::

        D\\text{-error} = \\det\\left(I(\\beta)^{-1}\\right)^{1/K}

    where *K* is the number of **non-ASC** parameters.  When ASCs are
    present in the model their rows and columns are excluded from the
    information matrix before inversion, because ASCs are not part of
    the experimental design being optimised.  Returns ``np.inf`` when
    the (reduced) information matrix is singular or its inverse has a
    non-positive determinant.

    Parameters
    ----------
    design : pd.DataFrame
        Design matrix.
    model : MNLModel
        Pre-compiled MNL model.

    Returns
    -------
    float
    """
    im = model.information_matrix(design)

    # Drop rows/columns that correspond to ASC parameters
    non_asc_idx = [i for i, p in enumerate(model.params) if not isinstance(p, ASC)]
    if len(non_asc_idx) < im.shape[0]:
        ix = np.ix_(non_asc_idx, non_asc_idx)
        im = im[ix]

    if np.isclose(np.linalg.det(im), 0):
        return np.inf

    vce = np.linalg.solve(im, np.eye(im.shape[0]))
    detvce = np.linalg.det(vce)

    if detvce > 0:
        return detvce ** (1 / vce.shape[0])

    return np.inf


def _db_derr(
    design: pd.DataFrame,
    model: MNLModel,
    n_draws: int,
    rng: np.random.Generator,
) -> float:
    """Db-error of a design: expected D-error over uncertain prior distributions.

    For each parameter with a ``prior_std`` set, draws are taken from
    ``Normal(prior, prior_std)``.  The D-error is evaluated for every draw
    and the mean is returned as the Db-error.  Parameters without
    ``prior_std`` (or with ``prior_std=None``) are held fixed.

    Parameters
    ----------
    design : pd.DataFrame
        Design matrix.
    model : MNLModel
        Pre-compiled MNL model.
    n_draws : int
        Number of Monte Carlo draws from the prior distributions.
    rng : np.random.Generator
        NumPy random generator. Pass a single instance from the caller so
        that the full optimisation run uses one coherent random stream.

    Returns
    -------
    float
    """
    uncertain = [p for p in model.params if getattr(p, 'prior_std', None)]

    if not uncertain:
        return _derr(design, model)

    # Store the user-specified prior means before any mutation
    prior_means = {p: p.prior for p in uncertain}

    total = 0.0
    for _ in range(n_draws):
        for p in uncertain:
            p.prior = rng.normal(prior_means[p], p.prior_std)
        total += _derr(design, model)

    # Restore original prior means
    for p in uncertain:
        p.prior = prior_means[p]

    return total / n_draws


def _aerr(design: pd.DataFrame, model: MNLModel) -> float:
    """A-error of a design: average variance across all K non-ASC parameters.

    .. math::

        A\\text{-error} = \\operatorname{trace}\\left(I^{-1}\\right) / K

    Returns ``np.inf`` when the information matrix is singular.
    """
    im = model.information_matrix(design)

    non_asc_idx = [i for i, p in enumerate(model.params) if not isinstance(p, ASC)]
    if len(non_asc_idx) < im.shape[0]:
        ix = np.ix_(non_asc_idx, non_asc_idx)
        im = im[ix]

    if np.isclose(np.linalg.det(im), 0):
        return np.inf

    vce = np.linalg.solve(im, np.eye(im.shape[0]))
    return np.trace(vce) / im.shape[0]


def _cerr(
    design: pd.DataFrame,
    model: MNLModel,
    cost_param: Parameter,
    wtp_params: List[Parameter],
) -> float:
    """C-error of a design: sum of WTP variances (delta method).

    For each ``wtp_param`` β_x the WTP = β_x / β_cost has variance

    .. math::

        c_i^\\top I^{-1} c_i, \\quad
        c_i[x] = 1/\\beta_{\\text{cost}},\\;
        c_i[\\text{cost}] = -\\beta_x / \\beta_{\\text{cost}}^2

    The C-error is the sum over all nominated WTPs.  Returns ``np.inf``
    when the information matrix is singular.

    Parameters
    ----------
    cost_param : Parameter
        The cost (denominator) parameter.
    wtp_params : list[Parameter]
        Parameters whose WTP ratios are to be optimised.
    """
    im = model.information_matrix(design)

    non_asc_params = [p for p in model.params if not isinstance(p, ASC)]
    non_asc_idx = [i for i, p in enumerate(model.params) if not isinstance(p, ASC)]
    if len(non_asc_idx) < im.shape[0]:
        ix = np.ix_(non_asc_idx, non_asc_idx)
        im = im[ix]

    if np.isclose(np.linalg.det(im), 0):
        return np.inf

    vce = np.linalg.solve(im, np.eye(im.shape[0]))

    param_names = [p.name for p in non_asc_params]
    cost_idx = param_names.index(cost_param.name)
    K = len(non_asc_params)

    total = 0.0
    for wtp_p in wtp_params:
        wtp_idx = param_names.index(wtp_p.name)
        c = np.zeros(K)
        c[wtp_idx] = 1.0 / cost_param.prior
        c[cost_idx] = -wtp_p.prior / (cost_param.prior ** 2)
        total += c @ vce @ c

    return total


# Critical value of a two-sided test at the 5 % level
_T_CRITICAL = 1.96


def _sample_sizes(design: pd.DataFrame, model: MNLModel) -> dict:
    """Replications of the design needed for each parameter to be significant.

    For a parameter with prior β_k and variance :math:`(I^{-1})_{kk}`, obtained
    from one replication of the design, the number of replications is

    .. math::

        N_k = \\left(\\frac{1.96}{\\beta_k}\\right)^2 (I^{-1})_{kk}

    Returns
    -------
    dict[Parameter, float]
        Value of each non-ASC parameter. It is ``np.inf`` if its prior is 0 or
        the information matrix is singular.
    """
    im = model.information_matrix(design)

    non_asc_params = [p for p in model.params if not isinstance(p, ASC)]
    non_asc_idx = [i for i, p in enumerate(model.params) if not isinstance(p, ASC)]
    im = im[np.ix_(non_asc_idx, non_asc_idx)]

    if np.isclose(np.linalg.det(im), 0):
        return {p: np.inf for p in non_asc_params}

    variances = np.diag(np.linalg.solve(im, np.eye(im.shape[0])))

    return {
        p: (_T_CRITICAL / p.prior) ** 2 * var if p.prior != 0 and var > 0 else np.inf
        for p, var in zip(non_asc_params, variances)
    }


def _serr(design: pd.DataFrame, model: MNLModel) -> float:
    """S-error of a design: sample size required by the most demanding parameter.

    .. math::

        S\\text{-error} = \\max_k N_k

    where :math:`N_k` is the number of replications of the design needed for
    parameter *k* to be significant at the 5 % level (see ``_sample_sizes``).
    ASCs and parameters with a prior of 0 are excluded: no sample size makes
    the latter significant. Returns ``np.inf`` when the information matrix is
    singular.
    """
    sizes = [n for p, n in _sample_sizes(design, model).items() if p.prior != 0]

    if not sizes:
        raise ValueError(
            "The S-error requires at least one parameter, other than ASCs, with a prior different from 0")

    return np.max(sizes)


def _utility_balance(design: pd.DataFrame, model: MNLModel) -> float:
    """Utility balance ratio of a design.

    A value of 100 % indicates perfectly equal market shares across all
    alternatives (maximum utility balance).  A value near 0 % indicates
    near-strict dominance of one alternative.

    Parameters
    ----------
    design : pd.DataFrame
        Design matrix.
    model : MNLModel
        Pre-compiled MNL model.

    Returns
    -------
    float
        Utility balance ratio in [0, 100].
    """
    P = model.probabilities(design)   # (ncs, J)
    J = P.shape[1]
    ncs = P.shape[0]

    B = P / (1.0 / J)                 # (ncs, J)
    B = np.prod(B, axis=1) * 100      # (ncs,)
    return float(np.sum(B) / ncs)
