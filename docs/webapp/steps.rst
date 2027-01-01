The six steps
=============

The application divides the work into six steps, which you can visit in any order. The
model is checked as you type, and each problem appears next to the field that has to be
corrected. Some messages are only warnings and do not prevent you from optimising.

Always write numbers with a **decimal point** (``0.5``), because the comma separates the
levels.

1. Attributes
-------------

Each row is one column of the design. An attribute that appears in two alternatives needs
two rows, for example ``alt1_cost`` and ``alt2_cost``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - What to write
   * - Name
     - The name you will use in the utilities. Only letters, numbers and ``_``, without
       spaces, and not starting with a number.
   * - Visible name
     - The name the respondent will see, for example ``Cost``. Use the same one in all
       the alternatives, so that the attribute takes a single row in the choice sets.
   * - Levels
     - Numbers separated by commas, for example ``0, 3, 5``.
   * - Labels
     - The text of each level, in the same order. They are useful for qualitative
       attributes: levels ``1, 2, 3`` and labels ``Bus, Metro, Bicycle``.

2. Parameters
-------------

Parameters are the values you will estimate with the survey data. To build an efficient
design, a value has to be assumed for each of them beforehand, called the **prior**.
Priors usually come from a pilot or from previous studies.

The prior depends on the unit of the attribute. If ``b_cost`` is -0.1 with the cost in
dollars, it is -0.001 with the cost in cents.

- **Standard deviation:** expresses how uncertain you are about the prior. It is only used
  with the Bayesian D-error.
- **ASC:** tick this box for alternative-specific constants. The criterion does not
  measure their precision, but it takes into account that they have to be estimated. At
  least one alternative must have no constant.

3. Utilities
------------

Write one line per alternative, starting with ``V1 =``, ``V2 =``, etc.::

    V1 = b_cost*alt1_cost + b_time*alt1_time
    V2 = b_cost*alt2_cost + b_time*alt2_time
    V3 = asc_none

- **Opt-out:** it is one more utility, like ``V3`` above. It can also be ``V3 = 0``.
- **Qualitative attributes:** write one term per level, except for the reference. With
  three modes, where 1 is the reference::

      b_mode2*(alt1_mode==2) + b_mode3*(alt1_mode==3)

Below the box, **This is how your utilities were understood** shows how each line was read.
You can also name the alternatives.

4. Conditions
-------------

This step is optional. It excludes combinations that make no sense, with one condition per
line. Every choice situation has to satisfy all of them.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Condition
     - Meaning
   * - ``alt1_cost > alt2_cost``
     - The first alternative always costs more.
   * - ``if alt1_mode == 3 then alt1_cost == 0``
     - If the mode is 3 (bicycle), the cost is 0.
   * - ``alt1_cost > 0 & alt2_cost > 0``
     - Both comparisons hold at the same time.

Use only the ones you need: each condition reduces the available combinations and may
increase the error.

5. Design
---------

**Choice situations.** This is the number of rows of the design. A multiple of the number of
levels of each attribute is recommended: with 3 levels, for example, 9, 12 or 18.

**Blocks.** They divide the choice situations among groups of respondents, so that each
person answers fewer. It must be possible to divide the choice situations into equal blocks.

**Algorithm.**

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Algorithm
     - When to use it
   * - Random swapping
     - It is a good starting point, and it is fast.
   * - Relabelling, swapping and cycling
     - It is another fast option, with more varied changes.
   * - Fedorov
     - It tries all the combinations of levels in each iteration. It is slower, but it can
       reach a lower error in few iterations. It does not try to make the levels appear the
       same number of times.

With the data of the example, 300 iterations of Fedorov give a D-error of 0.0449, compared
with 0.0545 for 5,000 iterations of random swapping. If you choose Fedorov, reduce the
iterations.

**Criterion.** The definitions are in :doc:`../background`.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Criterion
     - What it seeks
   * - D-error
     - Joint precision of all the parameters. It is the usual choice.
   * - Bayesian D-error
     - The same, but averaged over many possible values of the priors (the *draws*). It is
       useful when the priors are uncertain. It needs at least one standard deviation, and
       it is slower. With few draws, the error shown can differ from the real one: use more
       for the final design.
   * - A-error
     - The lowest average variance of the parameters.
   * - C-error
     - Precision of the willingness to pay. The cost parameter has to be indicated.
   * - S-error
     - The smallest sample for all the parameters to be significant.

**Limits.** The optimisation ends when it reaches the first one: iterations, iterations
without improvement or minutes. Write at least one.

**Seed.** It is any number, and it fixes the random choices. The same seed gives the same
design, and another seed gives a different one. Try several seeds and keep the design with
the lowest error.

6. Result
---------

Press **Optimise**. You can interrupt it with **Stop**: the best design found so far is kept.

The visible names, the labels, the names of the alternatives and the blocks can be changed
afterwards, without optimising again. If you change anything else, the application warns you
that the result belongs to the previous version.

Common problems
---------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Message
     - Solution
   * - *A level is repeated. If you wrote decimals, use a point.*
     - With decimal commas, ``1,5, 2,5`` is read as the levels 1, 5, 2 and 5. Write
       ``1.5, 2.5``.
   * - *V2 is on the same line as V1.*
     - Start each utility on a new line.
   * - *Line 2 does not start with V1 =, V2 =…*
     - A utility was split into two lines. Write it on a single one.
   * - *V1 ends with “;”.*
     - Remove the mark. Unlike in other programs, there are no separators here.
   * - *V1 cannot be read.*
     - It is almost always a misspelt name. The details suggest the correct one (*Did you
       mean…?*).
   * - *The condition on line 1 cannot be read.*
     - Use ``==`` for “equal to”, and ``&`` instead of ``and``.
   * - *These constants cannot be estimated.*
     - There is a constant in every alternative. Remove one.
   * - *This model needs at least 3 choice situations.*
     - Increase the choice situations. That number is the mathematical minimum, not a
       recommended one.
   * - *The error is still infinite.*
     - The model cannot be estimated with that design. Check whether two parameters have the
       same effect or an attribute has a single level. Otherwise, increase the choice
       situations.
