=========================================
Command-line interface (``xhermes-grid``)
=========================================

Installing xHermes registers the ``xhermes-grid`` console entry point (also
invocable as ``python -m xhermes.cli``). Every subcommand prints concise output
and exits with status ``0`` on success or ``1`` with an error message on
``stderr``.

.. code-block:: bash

   xhermes-grid <command> [options]

Available subcommands:

- ``init`` — write the compact standard region preset
- ``list`` — inspect annotations in table or JSON form
- ``set`` — create or update an annotation from selectors, indices, or an expression
- ``pick`` — launch the interactive dual-view Matplotlib picker
- ``plot`` — visualise annotations on logical and poloidal views
- ``remove`` — delete an annotation mask and its companion volume
- ``export`` — export annotations to a portable JSON specification
- ``apply`` — apply a JSON specification onto a target grid

``init``
--------

Write the topology-aware standard region preset (core, SOL, PFR, boundaries,
targets, OMP/IMP, and OMP separatrix).

.. code-block:: bash

   xhermes-grid init GRID [-o OUTPUT] [--overwrite]

Options:

- ``-o OUTPUT``, ``--output OUTPUT``: write to a new NetCDF file instead of modifying ``GRID`` in place.
- ``--overwrite``: replace existing annotations if present.

Example:

.. code-block:: bash

   xhermes-grid init tokamak.nc -o tokamak_ann.nc

``list``
--------

List annotations stored in a grid file, together with grid topology, shape,
guard counts, cell counts, domain-only volumes, and descriptions.

.. code-block:: bash

   xhermes-grid list GRID [--all] [--json]

Options:

- ``--all``: include legacy unannotated fields (``is_pump``, ``*_src``).
- ``--json``: emit structured JSON suitable for scripting.

Example:

.. code-block:: bash

   xhermes-grid list tokamak_ann.nc --all
   xhermes-grid list tokamak_ann.nc --json

``set``
-------

Create or update a single named annotation using **exactly one** source mode:
selectors (``--radial`` + ``--poloidal``), explicit indices (``--x`` + ``--y``),
or a boolean mask expression (``--expr``).

.. code-block:: bash

   xhermes-grid set GRID NAME
       (--radial RADIAL --poloidal POLOIDAL | --x X_SPEC --y Y_SPEC | --expr EXPR)
       [--guards | --no-guards] [--exact-name] [--description TEXT]
       [-o OUTPUT] [--overwrite]

Source modes
~~~~~~~~~~~~

1. **Selector mode** (``--radial`` and ``--poloidal``):
   Uses any valid names from :func:`~xhermes.selectors.selector_radial` and
   :func:`~xhermes.selectors.selector_poloidal`. If neither ``--guards`` nor ``--no-guards``
   is given, guards are automatically enabled when either selector name contains
   ``"guard"``.

   .. code-block:: bash

      xhermes-grid set tokamak_ann.nc is_pump --exact-name \
          --radial boundary_xup --poloidal outer_lower_divertor \
          --description "Outer lower baffle pump"

2. **Index mode** (``--x`` and ``--y``):
   Accepts comma-separated indices and Python-style slices (including negative
   indices, step sizes, and ``:`` for the full axis). Guard cells are zeroed by
   default unless ``--guards`` is passed.

   .. code-block:: bash

      # Single radial index, poloidal range [100, 106)
      xhermes-grid set tokamak_ann.nc puff1 --x 37 --y 100:106

      # Disjoint poloidal ranges
      xhermes-grid set tokamak_ann.nc probes --x 18:20 --y 10,25,40:44

3. **Expression mode** (``--expr``):
   Evaluates a safe boolean expression over existing annotations (and legacy
   fields such as ``is_pump`` or ``*_src``) using:

   - ``&`` (intersection / AND)
   - ``|`` (union / OR)
   - ``^`` (symmetric difference / XOR)
   - ``-`` (set difference: ``A - B`` equals ``A & ~B``)
   - ``~`` (complement / NOT)
   - parentheses ``( ... )``

   Shorthand names without the ``region_`` prefix are resolved automatically
   (for example, ``sol_boundary`` resolves to ``region_sol_boundary``). Guard
   cells are zeroed by default unless ``--guards`` is passed.

   .. code-block:: bash

      xhermes-grid set tokamak_ann.nc wall_no_pump \
          --expr "sol_boundary - is_pump - targets" \
          --description "Outer wall cells excluding pump and targets"

Common options
~~~~~~~~~~~~~~

- ``--guards`` / ``--no-guards``: explicitly allow or zero guard cells.
- ``--exact-name``: write ``NAME`` verbatim without prepending ``region_``.
- ``--description TEXT``: store a text description attribute on the mask.
- ``-o OUTPUT``, ``--output OUTPUT``: write to a new NetCDF file.
- ``--overwrite``: allow replacing an existing annotation.

``pick``
--------

Launch the interactive dual-view Matplotlib picker for creating or editing an
annotation. See :doc:`picker` for full usage details.

.. code-block:: bash

   xhermes-grid pick GRID NAME [--exact-name] [--guards] [--description TEXT] [-o OUTPUT]

Example:

.. code-block:: bash

   xhermes-grid pick tokamak_ann.nc puff1 --description "Hand-picked puff"

``plot``
--------

Plot one or more annotations on side-by-side logical ``(Y, X)`` and poloidal
``(R, Z)`` panels.

.. code-block:: bash

   xhermes-grid plot GRID [NAMES ...] [--all] [--save PATH] [--no-show]
       [--no-wall] [--no-separatrix] [--dpi DPI] [--title TITLE]

Options:

- ``NAMES``: zero or more annotation names to plot (shorthand without ``region_`` is accepted). Defaults to all annotations.
- ``--all``: include legacy fields (``is_pump``, ``*_src``).
- ``--save PATH``: save the figure to an image file.
- ``--no-show``: skip opening an interactive Matplotlib window (useful for headless runs).
- ``--no-wall``: hide the ``closed_wall_R`` / ``closed_wall_Z`` outline.
- ``--no-separatrix``: hide the separatrix dashed line.
- ``--dpi DPI``: figure resolution in dots per inch (default ``150``).
- ``--title TITLE``: custom figure title.

Example:

.. code-block:: bash

   xhermes-grid plot tokamak_ann.nc puff1 is_pump --no-show --save puff_pump.png --dpi 200

``remove``
----------

Atomically delete an annotation mask and its companion ``<name>_vol`` scalar
variable.

.. code-block:: bash

   xhermes-grid remove GRID NAME [--exact-name] [-o OUTPUT]

``NAME`` matches either the exact stored variable name or the ``region_``-prefixed
name. Non-annotation grid variables cannot be removed.

Example:

.. code-block:: bash

   xhermes-grid remove tokamak_ann.nc puff1

``export`` and ``apply``
------------------------

Export annotations from a grid into a portable JSON specification and reapply
them onto another grid. See :doc:`specs` for the JSON schema and portability
details.

.. code-block:: bash

   xhermes-grid export GRID [-o SPEC_JSON]
   xhermes-grid apply GRID SPEC_JSON [-o OUTPUT] [--overwrite]

Examples:

.. code-block:: bash

   # Export to a JSON file (omit -o to print to stdout)
   xhermes-grid export tokamak_ann.nc -o annotations.json

   # Reapply onto a higher-resolution grid
   xhermes-grid apply tokamak_fine.nc annotations.json -o tokamak_fine_ann.nc --overwrite
