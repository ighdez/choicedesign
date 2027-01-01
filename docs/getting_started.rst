Getting Started
===============

Installation
------------

Install ChoiceDesign from PyPI using pip::

    pip install choicedesign

Or, to install from source with Poetry::

    git clone https://github.com/ighdez/choicedesign.git
    cd choicedesign
    poetry install

Basic workflow
--------------

A ChoiceDesign session has five steps, and three optional ones.

**1. Define attributes**

:class:`~choicedesign.expressions.Attribute` objects represent the columns of the
design matrix.  Each attribute has a name and a list of discrete levels::

    from choicedesign.expressions import Attribute, Parameter, ASC

    alt1_cost = Attribute('alt1_cost', [100, 200, 300])
    alt2_cost = Attribute('alt2_cost', [100, 200, 300])
    alt1_time = Attribute('alt1_time', [10, 20, 30])
    alt2_time = Attribute('alt2_time', [10, 20, 30])

**2. Define parameters**

:class:`~choicedesign.expressions.Parameter` objects carry a prior value used
to evaluate the D-error.  For models with alternative-specific constants use
:class:`~choicedesign.expressions.ASC` — the D-error measures the precision of
the other parameters, taking into account that the constants are also
estimated::

    beta_cost = Parameter('beta_cost', -0.01)
    beta_time = Parameter('beta_time', -0.05)
    asc_1     = ASC('asc_1', 0.5)

**3. Write utility functions**

Utility functions are built by composing expressions with ordinary Python
arithmetic.  The result is passed to :meth:`~choicedesign.design.EffDesign.optimise`
as a dictionary keyed by alternative index::

    V1 = asc_1 + beta_cost * alt1_cost + beta_time * alt1_time
    V2 =         beta_cost * alt2_cost + beta_time * alt2_time

They can also be written as text and read with
:func:`~choicedesign.parsing.parse_utility`; see :ref:`utility-text`.

**4. Create the design object and generate an initial design**

:class:`~choicedesign.design.EffDesign` holds the design configuration.
:meth:`~choicedesign.design.EffDesign.gen_initdesign` generates a random
balanced starting point.  Optionally pass conditions that every row must
satisfy (see :doc:`concepts` for the condition syntax)::

    from choicedesign.design import EffDesign

    design = EffDesign(X=[alt1_cost, alt2_cost, alt1_time, alt2_time], ncs=18)
    init   = design.gen_initdesign(
        cond=['alt1_cost > alt2_cost'],
        seed=42,
    )

**5. Optimise**

At least one stopping criterion is required.  The algorithm keeps the best
design seen so far and prints live progress when ``verbose=True``::

    result = design.optimise(
        init,
        V={1: V1, 2: V2},
        time_lim=2,       # stop after 2 minutes
        verbose=True,
    )

    optimal_design, init_derr, final_derr, n_iter, util_balance = result

The return values are:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Value
     - Description
   * - ``optimal_design``
     - :class:`pandas.DataFrame` with a ``CS`` column and one column per attribute.
   * - ``init_derr``
     - Criterion value of the initial (random) design.
   * - ``final_derr``
     - Criterion value of the optimised design.
   * - ``n_iter``
     - Total number of algorithm iterations.
   * - ``util_balance``
     - Utility balance ratio (100 % = equal expected shares across alternatives).

**6. Optional: blocking**

:meth:`~choicedesign.design.EffDesign.gen_blocks` partitions the choice
situations into blocks while minimising the correlation between the block
column and all attributes::

    blocked_design, corr_history = design.gen_blocks(optimal_design, n_blocks=3)

**7. Optional: export to Excel**

:meth:`~choicedesign.design.EffDesign.export_design` writes the design to an
Excel file in the format seen by survey respondents — one row per attribute,
one column per alternative, one choice situation block per sheet.

Pass an ``attr_names`` dictionary that maps each internal column name to the
display label that should appear in the table.  Columns sharing the same label
are placed in the same row (one cell per alternative).  If the design was
blocked with :meth:`~choicedesign.design.EffDesign.gen_blocks`, one sheet per
block is created automatically::

    attr_names = {
        'alt1_cost': 'Cost',       'alt2_cost': 'Cost',
        'alt1_time': 'Travel time','alt2_time': 'Travel time',
    }

    # Unblocked design — single sheet
    design.export_design(optimal_design, attr_names, 'my_design.xlsx')

    # Blocked design — one sheet per block
    blocked_design, _ = design.gen_blocks(optimal_design, n_blocks=3)
    design.export_design(blocked_design, attr_names, 'my_design_blocked.xlsx')

    # With an opt-out alternative — adds a column with no attribute levels
    design.export_design(optimal_design, attr_names, 'my_design.xlsx', opt_out=True)

    # Custom alternative column headers
    design.export_design(
        optimal_design, attr_names, 'my_design.xlsx',
        alt_names=['Bus', 'Car'],
    )

    # Text instead of the levels of some attributes
    design.export_design(
        optimal_design, attr_names, 'my_design.xlsx',
        level_names={'alt1_cost': {0: 'Free'}, 'alt2_cost': {0: 'Free'}},
    )

Each value is placed in the alternatives whose utility function uses that
column, so attributes that exist only in some alternatives leave an empty cell
in the others.  The utility functions are those of the last call to
:meth:`~choicedesign.design.EffDesign.optimise`.  To export a design that was
not optimised in the same session, pass them with the ``V`` argument::

    design.export_design(saved_design, attr_names, 'my_design.xlsx', V={1: V1, 2: V2})

**8. Optional: save the optimisation summary**

After calling :meth:`~choicedesign.design.EffDesign.optimise`,
:meth:`~choicedesign.design.EffDesign.export_output` writes a plain-text
summary of the run to a file.  The summary includes the design configuration,
stopping criteria used, initial and final criterion values, percentage
improvement, utility balance ratio, iteration count, and elapsed time::

    design.export_output('optimisation_summary.txt')

The method can be called any time after ``optimise()`` has been run.  Calling it
before raises a ``RuntimeError``.

.. _utility-text:

Utility functions as text
--------------------------

:func:`~choicedesign.parsing.parse_utility` reads a utility function from a
string, for example from a file or a form.  It gives the same result as writing
the function in Python.  Attributes and parameters are referred to by their
``name``::

    from choicedesign.parsing import parse_utility

    X      = [alt1_cost, alt2_cost, alt1_time, alt2_time]
    params = [asc_1, beta_cost, beta_time]

    V = {
        1: parse_utility('asc_1 + beta_cost * alt1_cost + beta_time * alt1_time', X, params),
        2: parse_utility('beta_cost * alt2_cost + beta_time * alt2_time', X, params),
    }

The text can contain numbers, names, ``+``, ``-``, ``*``, ``/``, ``**``,
parentheses, comparisons such as ``(alt1_A == 2)`` for dummy coding, and the
functions ``exp()`` and ``log()``.  It is never executed: any other element
raises a ``ValueError`` that explains the problem.  See
:doc:`examples_nb/d_efficient_rum_text` for a complete example.

Following the progress
-----------------------

Pass a function as the ``callback`` argument of
:meth:`~choicedesign.design.EffDesign.optimise` to follow the optimisation while
it runs and to receive every improved design.  It works with the three
algorithms and does not change the result::

    history = []

    def follow(info):
        if info['event'] == 'improvement':
            history.append((info['iteration'], info['perf']))

    result = design.optimise(init, V={1: V1, 2: V2}, time_lim=2, callback=follow)

The function receives a dictionary with these keys:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Description
   * - ``'event'``
     - ``'start'`` (initial design), ``'improvement'`` (a better design was
       found) or ``'progress'`` (about once per second, when there is nothing
       else to report).
   * - ``'iteration'``
     - Current iteration.
   * - ``'elapsed'``
     - Seconds since the algorithm started.
   * - ``'perf'``
     - Criterion value of the best design so far.
   * - ``'design'``
     - A copy of the best design, without the ``CS`` column, or ``None`` in
       ``'progress'`` events.

An exception raised inside the function stops the optimisation and is passed on
to the caller.  See :doc:`examples_nb/d_efficient_rum_callback` for a complete
example.

Evaluating an existing design
------------------------------

:meth:`~choicedesign.design.EffDesign.evaluate` computes the criterion value
and utility balance for any design stored in a DataFrame::

    d_error, ub = design.evaluate(optimal_design, V={1: V1, 2: V2})
