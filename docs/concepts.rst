Concepts
========

Discrete choice experiments
----------------------------

A **discrete choice experiment (DCE)** presents respondents with a series of
choice situations, each offering two or more alternatives described by
attribute levels (e.g. cost, travel time, comfort).  The analyst's goal is to
estimate how much respondents value each attribute — the model parameters.

The quality of parameter estimates depends heavily on the design of these
choice situations.  A poor design can produce correlated or unidentifiable
parameters; a good design minimises estimation variance.

D-error and optimality criteria
---------------------------------

ChoiceDesign minimises a scalar measure of design quality derived from the
**Fisher information matrix** :math:`I(\beta)`.

For the multinomial logit (MNL) model, the information matrix entry for
parameters :math:`k` and :math:`l` is:

.. math::

   I_{kl} = \sum_n \left[
       \sum_j P_{nj}\, x_{njk}\, x_{njl}
       - \left(\sum_j P_{nj}\, x_{njk}\right)
         \left(\sum_j P_{nj}\, x_{njl}\right)
   \right]

where :math:`P_{nj}` is the MNL choice probability for alternative *j* in
choice situation *n*, and :math:`x_{njk} = \partial V_j / \partial \beta_k`.

Four optimality criteria are supported:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Criterion
     - Argument
     - Definition
   * - D-error
     - ``criterion='d'``
     - :math:`\det(\Omega)^{1/K}` — minimises the generalised
       variance of all *K* non-ASC parameter estimates.
   * - A-error
     - ``criterion='a'``
     - :math:`\operatorname{trace}(\Omega) / K` — minimises the average
       parameter variance.
   * - C-error
     - ``criterion='c'``
     - Sum of WTP variances computed via the delta method.  Requires
       ``cost_param`` and ``wtp_params``.
   * - S-error
     - ``criterion='s'``
     - :math:`\max_k\, (1.96 / \beta_k)^2\, \Omega_{kk}` — minimises
       the sample size needed for all parameters to be significant.

where :math:`\Omega` is the covariance matrix of the *K* parameters that are not
alternative-specific constants (ASCs).  It is obtained by inverting the
information matrix of **all** the parameters and then dropping the rows and
columns of the ASCs: they are not part of the criteria, but the fact that they
have to be estimated is taken into account.

A lower value is always better.  The errors have no upper bound and depend on
the units of the attributes, so they only allow comparing designs with the same
utility functions, levels and priors.  The algorithm returns ``np.inf`` when the
information matrix is singular (the design is not identified).

**Sample size (S-efficient) designs**

The S-error is the number of times the complete design has to be answered for
every parameter to be significant at the 5 % level, if the priors are the true
values.  It is set by the most demanding parameter.  ASCs and parameters with a
prior of 0 are ignored.

If every respondent answers all the choice situations, the S-error, rounded up,
is a number of respondents.  If the design has blocks and each respondent
answers one of them, multiply it by the number of blocks.
:meth:`~choicedesign.design.EffDesign.sample_sizes` gives the value of each
parameter, for a design obtained with any criterion::

    design.sample_sizes(optimal_design, V={1: V1, 2: V2})

The result is a theoretical minimum that relies on the priors.  With exactly that
sample, the expected t-ratio of the most demanding parameter is 1.96, so it is
significant in only about half of the samples.  Real studies need a larger one.

**Bayesian (Db-efficient) designs**

When parameters are uncertain, set ``prior_std`` on a
:class:`~choicedesign.expressions.Parameter` and pass ``bayes_draws`` to
:meth:`~choicedesign.design.EffDesign.optimise`.  The Db-error is the
expected D-error averaged over Monte Carlo draws from
:math:`\beta_k \sim \mathcal{N}(\text{prior}, \text{prior\_std}^2)`.

The expression system
----------------------

Utility functions are built from a tree of
:class:`~choicedesign.expressions.Expression` nodes.  Python's arithmetic
operators are overloaded so utilities look like standard equations::

    V1 = asc_1 + beta_cost * alt1_cost + beta_time * alt1_time

Every node supports **symbolic differentiation** via
:meth:`~choicedesign.expressions.Expression.differentiate`.
:class:`~choicedesign.criteria.MNLModel` calls this once at construction time
to pre-compile the gradient tensor
:math:`\partial V_j / \partial \beta_k`, avoiding repeated Python tree
traversals inside the optimisation loop.

**Dummy-coded attributes**

Comparison operators return indicator expressions (1.0 / 0.0), not Python
booleans.  This enables dummy coding for categorical attributes directly in
the utility specification::

    # 3-level attribute: level 1 is reference, levels 2 and 3 get dummies
    beta_A_2 = Parameter('beta_A_2', 0.3)
    beta_A_3 = Parameter('beta_A_3', 0.6)

    V1 = beta_A_2 * (alt1_A == 2) + beta_A_3 * (alt1_A == 3)

Condition syntax
-----------------

Conditions are plain strings passed to
:meth:`~choicedesign.design.EffDesign.gen_initdesign` as a list.  They apply
during both initial design generation and the optimisation swaps — only
designs that satisfy all conditions are accepted.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Syntax
     - Meaning
   * - ``'alt1_cost > alt2_cost'``
     - Binary relation between two attributes or an attribute and a value.
   * - ``'if alt1_time > 20 then alt2_time < 30'``
     - Material implication: whenever the antecedent holds, the consequent
       must also hold.
   * - ``'alt1_cost > alt2_cost & alt1_time < alt2_time'``
     - Compound: all sub-conditions joined by ``&`` must hold simultaneously.
   * - ``'(alt1_A + alt1_B + alt1_C) > 0'``
     - Arithmetic expression on the left-hand side.  Any mix of attribute
       names and numeric constants combined with ``+``, ``-``, ``*``, ``/``,
       ``**``, ``exp()``, ``log()`` and parentheses is valid on either side of the comparison.
   * - ``'if (alt1_A + alt1_B) > 0 then alt1_price >= 0'``
     - Arithmetic expression inside an ``if/then`` antecedent or consequent.

Arithmetic expressions can appear on either side of any comparison operator
and can be freely combined with ``if/then`` and ``&``.  They follow the same rules
as :ref:`utility functions written as text <utility-text>`.  ``and``, ``or`` and
``not`` are not supported.

Attribute names in condition strings must exactly match the ``name`` argument
of the corresponding :class:`~choicedesign.expressions.Attribute`.  A typo
raises a ``ValueError`` immediately when
:meth:`~choicedesign.design.EffDesign.gen_initdesign` is called.

Stopping criteria
------------------

At least one stopping criterion must be supplied to
:meth:`~choicedesign.design.EffDesign.optimise`.  They are checked after
every iteration and the first one to trigger stops the algorithm.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Meaning
   * - ``time_lim``
     - Stop after *N* minutes of wall-clock time.
   * - ``iter_lim``
     - Stop after *N* total iterations.
   * - ``noimprov_lim``
     - Stop after *N* consecutive iterations without improvement.

A design only counts as an improvement if it lowers the criterion by more than
one part in 10\ :sup:`9`.  Smaller differences may be due to rounding, which
varies between computers.

Optimisation algorithms
------------------------

Three algorithms are available via the ``algorithm`` argument of
:meth:`~choicedesign.design.EffDesign.optimise`:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Description
   * - ``'swap'`` *(default)*
     - **Random Swapping** — picks a random attribute column and swaps the
       values of two randomly chosen rows.  Fast per iteration; good general
       default.
   * - ``'rsc'``
     - **RSC (Relabelling, Swapping, Cycling)** — applies one of three random
       column moves per iteration.  More diverse search than pure swapping.
   * - ``'federov'``
     - **Modified Federov** — replaces one row at a time with the best
       candidate from the full factorial.  More systematic but slower per
       iteration; works best for small attribute spaces.

Utility balance
----------------

After optimisation, the **utility balance ratio** measures how evenly the
prior parameters distribute expected market share across alternatives.
A ratio of 100 % means all alternatives have equal expected choice
probabilities; a ratio near 0 % indicates near-complete dominance by one
alternative.

Designs with very low utility balance may indicate that the prior values are
poorly calibrated or that the design is too constrained.
