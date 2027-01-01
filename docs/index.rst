.. choicedesign documentation master file, created by
   sphinx-quickstart on Sun Nov  6 12:58:35 2022.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

ChoiceDesign
============

ChoiceDesign builds **efficient designs for discrete choice experiments** (DCE).
It is free and open source, and it can be used in two ways:

- **In the browser**, at `choicedesign.app <https://choicedesign.app>`_. There is
  nothing to install and no programming is needed. Start with
  :doc:`webapp/first_design`.
- **In Python**, with the ``choicedesign`` package. Start with
  :doc:`getting_started`.

Both use the same calculation engine. The design can minimise the D-error (also
in its Bayesian version), the A-error, the C-error or the S-error, and satisfy
conditions on the combinations of levels.  If these terms are new to you, read
:doc:`background` first.

.. toctree::
   :maxdepth: 1
   :caption: Introduction

   background

.. toctree::
   :maxdepth: 1
   :caption: Web application

   webapp/first_design
   webapp/steps
   webapp/results
   webapp/files_limits

.. toctree::
   :maxdepth: 2
   :caption: Python package

   getting_started
   concepts
   examples

.. toctree::
   :maxdepth: 2
   :caption: API reference

.. autosummary::
   :toctree: generated

   choicedesign.design
   choicedesign.expressions
   choicedesign.parsing
   choicedesign.criteria
   choicedesign.algorithms
   choicedesign.utils