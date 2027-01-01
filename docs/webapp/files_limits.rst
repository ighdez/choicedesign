Files, limits and Python
========================

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Button
     - Content
   * - Download Excel
     - The *Matrix* sheet has the whole design. The others have the choice sets, with one
       sheet per block.
   * - Download Python code
     - A program that repeats the design with the ``choicedesign`` package. It is useful to
       document how the design was made.
   * - Save project
     - Everything you wrote and the last result. Open it again with **Open project**.

Privacy
-------

The calculations are done in your browser. Nothing you write leaves your computer, which is also
why the page cannot keep a copy. The designs you create are yours.

Repeating a design
------------------

With the same model, the same seed and the same version of ``choicedesign``, you obtain the same
design, on the web or in Python. The version is shown at the bottom of the page.

There are two exceptions: when you use a limit in minutes and when you press **Stop**. In both
cases the result depends on the speed of the computer. The Python code then includes the design
already obtained, instead of calculating it again.

Limits
------

- The design can have up to 10,000 choice situations.
- Fedorov accepts up to 500,000 combinations of levels. To calculate them, multiply the number of
  levels of all the attributes: the example has 3 × 3 × 3 × 3 × 3 × 3 = 729. Above 2,000, the
  application warns that it can be slow.
- The criterion assumes a multinomial logit model.

When to use Python
------------------

The application is enough for most designs. The package is a better option when:

- the optimisation is long, because it runs about twice as fast in Python as in the browser;
- you want to evaluate an existing design, without optimising it;
- you need the full factorial design;
- you want to generate many designs automatically.

To start, download the Python code of your design and build on it. The instructions are in
:doc:`../getting_started`.

Citing and reporting problems
-----------------------------

The **About** window shows how to cite ChoiceDesign. If something does not work,
`tell us here <https://github.com/ighdez/choicedesign-app/issues>`_.
