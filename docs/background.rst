Experiments and efficient designs
=================================

This page explains the ideas behind ChoiceDesign. They are the same in the web
application and in the Python package.

Discrete choice experiments
----------------------------

A **discrete choice experiment (DCE)** presents respondents with a series of
choice situations, each offering two or more alternatives described by
attribute levels (e.g. cost, travel time, comfort).  The analyst's goal is to
estimate how much respondents value each attribute, i.e., the model parameters.

The quality of parameter estimates depends heavily on the design of these
choice situations.  A poor design can produce correlated or unidentifiable
parameters; a good design minimises estimation variance.

An **efficient design** is one that minimises a measure of that variance, called
the *error* of the design.  To calculate it before collecting data, a value has to
be assumed for each parameter: its **prior**.

D-error and optimality criteria
---------------------------------

The error is a single number derived from the **Fisher information matrix**
:math:`I(\beta)`.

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
   :widths: 15 85

   * - Criterion
     - Definition
   * - D-error
     - :math:`\det(\Omega)^{1/K}`. Minimises the generalised variance of all
       *K* non-ASC parameter estimates.
   * - A-error
     - :math:`\operatorname{trace}(\Omega) / K`. Minimises the average
       parameter variance.
   * - C-error
     - Sum of the variances of the willingness to pay (WTP), computed via the
       delta method.
   * - S-error
     - :math:`\max_k\, (1.96 / \beta_k)^2\, \Omega_{kk}`. Minimises the sample
       size needed for all parameters to be significant.

where :math:`\Omega` is the covariance matrix of the *K* parameters that are not
alternative-specific constants (ASCs).  It is obtained by inverting the
information matrix of **all** the parameters and then dropping the rows and
columns of the ASCs: they are not part of the criteria, but the fact that they
have to be estimated is taken into account.

A lower value is always better.  The errors have no upper bound and depend on
the units of the attributes, so they only allow comparing designs with the same
utility functions, levels and priors.  The error is infinite when the information
matrix is singular, i.e., the model cannot be estimated with that design.

Sample size (S-efficient) designs
----------------------------------

The S-error is the number of times the complete design has to be answered for
every parameter to be significant at the 5 % level, if the priors are the true
values.  It is set by the most demanding parameter.  ASCs and parameters with a
prior of 0 are ignored.

If every respondent answers all the choice situations, the S-error, rounded up,
is a number of respondents.  If the design has blocks and each respondent
answers one of them, multiply it by the number of blocks.

The result is a theoretical minimum that relies on the priors.  With exactly that
sample, the expected t-ratio of the most demanding parameter is 1.96, so it is
significant in only about half of the samples.  Real studies need a larger one.

Bayesian (Db-efficient) designs
--------------------------------

When the priors are uncertain, each one can be described by a normal distribution,
with a mean and a standard deviation, instead of a single value.  The Db-error is the
expected D-error, averaged over random draws from those distributions.

Where to go next
-----------------

- To make a design in the browser, see :doc:`webapp/first_design`.
- To make a design in Python, see :doc:`getting_started`.
