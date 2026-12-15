==========================
Grid annotations overview
==========================

xHermes provides a workflow for creating, inspecting, plotting, and transferring
2D region masks stored directly inside Hypnotoad NetCDF grid files.

Grid annotations let you define named spatial masks once on a grid—such as bulk
transport zones (core, SOL, PFR), boundary strips, divertor targets, pumping
surfaces (``is_pump``), gas puffs, or midplane diagnostic probes—and reference
them directly in Hermes-3 / BOUT++ input files alongside their precomputed
cell volumes.

Quickstart
----------

Using the ``xhermes-grid`` CLI:

.. code-block:: bash

   # 1. Populate the standard region preset on a grid copy
   xhermes-grid init my_grid.nc -o my_grid_annotated.nc

   # 2. Add a custom puff region by (x, y) indices
   xhermes-grid set my_grid_annotated.nc puff1 --x 37 --y 100:106 \
       --description "Outer wall gas puff"

   # 3. Inspect and plot annotations
   xhermes-grid list my_grid_annotated.nc
   xhermes-grid plot my_grid_annotated.nc region_puff1 region_omp_sep --no-show --save regions.png

Or equivalently from Python:

.. code-block:: python

   import xhermes

   # Write standard region masks and companion volumes
   xhermes.init_default_annotations("my_grid.nc", output="my_grid_annotated.nc")

   # Inspect stored annotations
   for info in xhermes.list_annotations("my_grid_annotated.nc"):
       print(info.name, info.cell_count, info.volume)

   # Plot side-by-side logical and poloidal views
   xhermes.plot_annotations("my_grid_annotated.nc", names=["region_core", "region_omp_sep"])

Using annotations in Hermes-3
-----------------------------

Because annotations are written as standard ``Field2D`` variables (``0.0`` or
``1.0``) with companion scalar volumes ``<name>_vol`` (in :math:`\text{m}^3`),
they can be referenced directly in ``BOUT.inp`` expressions—for example, for
piecewise-constant anomalous transport or volume-normalised volumetric sources:

.. code-block:: ini

   [d+]
   # Spatially varying diffusivity across bulk regions
   anomalous_D = 0.2 * region_core + 0.5 * region_sol + 0.5 * region_pfr

   # Volumetric particle source normalised by the active domain volume of the puff
   source = 1e21 * region_puff1 / region_puff1_vol

NetCDF storage format
---------------------

Naming conventions
~~~~~~~~~~~~~~~~~~

- Valid annotation names must match ``^[A-Za-z_][A-Za-z0-9_]*$``.
- By default, xHermes prepends the ``region_`` prefix unless the name already
  starts with ``region_`` (so ``puff1`` is stored as ``region_puff1``).
- Pass ``--exact-name`` (CLI) or ``exact_name=True`` (Python) to write an exact
  variable name without adding the prefix—useful for legacy Hermes-3 names such
  as ``is_pump``.

Mask variables
~~~~~~~~~~~~~~

Each annotation mask is stored as a 2D ``float64`` NetCDF variable matching the
dimensions of ``Rxy`` (``(nxg, nyg)``), strictly binarised to ``0.0`` and
``1.0``, with the following NetCDF attributes:

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Attribute
     - Example
     - Meaning
   * - ``bout_type``
     - ``"Field2D"``
     - Marks the variable as a 2D BOUT++ field.
   * - ``grid_annotation``
     - ``1``
     - Identifies the variable as an xHermes grid annotation mask.
   * - ``source``
     - ``"xhermes"``
     - Provenance tag for tools that wrote the annotation.
   * - ``volume_var``
     - ``"region_puff1_vol"``
     - Name of the companion scalar volume variable.
   * - ``description``
     - ``"Outer wall gas puff"``
     - Optional human-readable description.
   * - ``recipe_json``
     - JSON string
     - Optional provenance recipe (``selector``, ``indices``, ``expression``, or ``cells``) used by ``export`` / ``apply``.

Companion volume variables
~~~~~~~~~~~~~~~~~~~~~~~~~~

Every annotation ``<name>`` is paired with a scalar ``float64`` variable
``<name>_vol`` carrying attributes ``units="m^3"``, ``grid_annotation_vol=1``,
``mask_var="<name>"``, and ``source="xhermes"``.

Cell volumes are computed assuming toroidal axisymmetry:

.. math::

   dV = dx \, dy \, (2\pi) \, J

and summed **only over interior domain cells** (excluding X and Y guard cells),
even if a custom mask activates guard cells.

Legacy variables
~~~~~~~~~~~~~~~~

Existing grids sometimes contain unannotated 2D masks such as ``is_pump`` or
``*_src``. These are hidden from :func:`~xhermes.annotations.list_annotations` and
``xhermes-grid list`` by default, and can be included with ``include_legacy=True``
or ``--all``. In mask expressions (``xhermes-grid set --expr``), legacy fields
are automatically available to reference.

A legacy ``is_pump`` variable can be migrated into a managed annotation in place
by passing ``--exact-name --overwrite`` (or ``exact_name=True, overwrite=True``).

Write safety and atomicity
~~~~~~~~~~~~~~~~~~~~~~~~~~

All write and remove operations rewrite the NetCDF file atomically via a
temporary file in the target directory followed by ``os.replace``. The rewrite
preserves the source NetCDF data model, dimensions, global/variable attributes,
and variable-length string variables (such as ``hypnotoad_inputs``).

To protect grid files from accidental corruption:

- Writing or removing a non-annotation grid variable (for example ``Rxy``,
  ``Zxy``, ``dx``, ``dy``, ``J``) is always refused—even when ``exact_name=True``
  and ``overwrite=True`` are set (the sole exception is migrating an existing
  ``is_pump`` variable).
- Replacing an existing annotation requires ``overwrite=True`` (Python) or
  ``--overwrite`` (CLI).
- Removing an annotation automatically removes its companion ``<name>_vol``
  scalar as well.

Standard region preset (``init``)
---------------------------------

:func:`~xhermes.annotations.init_default_annotations` (and ``xhermes-grid init``) writes a
compact, topology-aware set of **domain-only** standard annotations derived
from xHermes selectors. All guard cells are zero in the default preset, and the
bulk masks partition the interior domain cleanly with zero overlap or gap:

.. code-block:: python

   region_core + region_sol + region_pfr == domain_cell_mask(grid)

Users who need a custom mask that includes guard cells can still write one
freely—by passing a mask array containing guard cells directly to
:func:`~xhermes.annotations.set_annotation`, using a ``*_guards`` selector,
passing ``--guards`` to ``xhermes-grid set`` or ``xhermes-grid pick``, or
passing ``include_guards=True`` to the mask builder functions.

Preset regions
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 18 24 30

   * - Variable name
     - Radial selector
     - Poloidal selector
     - Notes
   * - ``region_core``
     - ``core``
     - ``core``
     - Core bulk region
   * - ``region_sol``
     - ``sol``
     - ``sol``
     - SOL bulk region
   * - ``region_pfr``
     - ``pfr``
     - ``pfr``
     - PFR bulk region
   * - ``region_core_boundary``
     - ``boundary_xlow``
     - ``core``
     - Innermost core domain cells
   * - ``region_sol_boundary``
     - ``boundary_xup``
     - ``sol``
     - Outermost SOL domain cells
   * - ``region_pfr_boundary``
     - ``boundary_xlow``
     - ``pfr``
     - Innermost PFR domain cells
   * - ``region_targets``
     - ``domain``
     - ``targets``
     - All divertor target domain cells
   * - ``region_inner_target``, ``region_outer_target``
     - ``domain``
     - matching target selector
     - Single-null topologies
   * - ``region_inner_lower_target``, ``region_inner_upper_target``, ``region_outer_upper_target``, ``region_outer_lower_target``
     - ``domain``
     - matching target selector
     - Double-null topologies
   * - ``region_omp``
     - ``domain``
     - ``outer_midplane``
     - Outer midplane straddling pair
   * - ``region_imp``
     - ``domain``
     - ``inner_midplane``
     - Inner midplane straddling pair
   * - ``region_omp_sep``
     - ``separatrix``
     - ``outer_midplane``
     - 2x2 cells straddling OMP separatrix

.. note::

   The grid annotation feature also introduces the ``outer_midplane`` and
   ``inner_midplane`` poloidal selectors and the ``separatrix`` radial selector
   (2-cell straddling slices around ``ixseps1g``) in :func:`~xhermes.selectors.selector_poloidal`
   and :func:`~xhermes.selectors.selector_radial`.
