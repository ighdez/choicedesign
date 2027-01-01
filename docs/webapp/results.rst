Reading the results
===================

The error
---------

The large number is the value of the criterion you chose. **Lower is better**, but no value is
good in itself: it depends on the units, the levels and the priors. For this reason, it only
serves to compare designs of the same model, for example with another seed or another
algorithm.

The chart shows how the error went down. If it is still going down at the end, more iterations
may help. If it has been flat for a long time, try another seed or another algorithm. In the
example, going from 5,000 to 20,000 iterations does not change the D-error (0.0545).

Choice sets
-----------

This tab shows the choice situations as cards. Review them before using the design: the
application does not know whether a combination is credible to your respondents. Also look for
alternatives that are better in every respect, because choosing them is obvious and gives
little information. If you find such cases, add a condition.

Levels
------

This tab shows how many times each level appears. A design is *balanced* when all the levels of
an attribute appear the same number of times.

A design without balance is not an error. It happens for three reasons:

- **Conditions:** to satisfy them, some levels are used more. This is the case of the example:
  the bicycle requires a cost of 0, so that cost appears more often.
- **Choice situations:** their number is not a multiple of the number of levels.
- **Fedorov:** this algorithm does not consider balance.

Minimum sample
--------------

This tab estimates how many respondents you need for each parameter to be significant at 5%.
The number that matters is the largest one. In the example:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Parameter
     - Respondents
   * - ``b_mode2``
     - 88
   * - ``b_mode3``
     - 42
   * - ``b_time``
     - 24
   * - ``b_cost``
     - 20

This means 88 people, 44 per block. If the design has blocks, each person is assumed to answer
one of them.

.. warning::

   This is a theoretical minimum, not a recommended sample size. It assumes that the priors are
   correct. Even then, with exactly that number the parameter is significant only about half of
   the time. Plan for a larger sample.

ASCs do not appear in the table. A parameter with a prior of 0 shows *infinite*: if the effect
were really 0, no sample would be enough to detect it.

Matrix
------

This tab shows the whole design, with one row per choice situation. The ``CS`` column is the
number of the choice situation.

It also shows the **utility balance**. With 100%, all the alternatives would be equally likely to
be chosen, according to the priors. In the example it is 90.7%. A very low value indicates that
one alternative dominates the others: review the priors or the levels.
