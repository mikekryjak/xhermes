==========================
Grid annotations overview
==========================

xHermes supports creating, inspecting, plotting, and saving 2D binary region
masks directly on :class:`~xhermes.load.HypnotoadGrid` objects and persisting
them into Hypnotoad NetCDF grid files.

Grid annotations let you define named spatial masks once on a grid—such as bulk
transport zones (core, SOL, PFR), boundary strips, divertor targets, gas puffs,
or midplane diagnostic probes—and reference them directly in Hermes-3 / BOUT++
input files alongside their precomputed domain cell volumes.

Quickstart
----------

All annotation methods operate on an in-memory
:class:`~xhermes.load.HypnotoadGrid` with zero redundant disk I/O, and
:meth:`~xhermes.load.HypnotoadGrid.save` writes changes atomically when ready:

.. code-block:: python

   import numpy as np
   import xhermes

   grid = xhermes.HypnotoadGrid("my_grid.nc")

   # 1. Populate the domain-only standard region preset in memory
   grid.init_default_annotations()

   # 2. Add a custom puff region using NumPy indexing or selector_mask
   puff = np.zeros(grid.domain_mask.shape, dtype=bool)
   puff[37, 100:106] = True
   grid.set_annotation("puff1", puff, description="Outer wall gas puff")

   # 3. Combine masks with standard NumPy boolean operations
   wall = (grid["region_sol_boundary"] > 0.5) & ~(grid["region_targets"] > 0.5)
   grid.set_annotation("wall_no_targets", wall)

   # 4. Inspect and plot side-by-side logical and poloidal views
   for info in grid.list_annotations():
       print(info.name, info.cell_count, info.volume)
   xhermes.plot_annotations(grid, names=["puff1", "omp_sep"])

   # 5. Save atomically to a new grid copy (or omit output to update in place)
   grid.save("my_grid_annotated.nc")

Using annotations in Hermes-3
-----------------------------

Because annotations are stored as standard ``Field2D`` variables (``0.0`` or
``1.0``) with companion scalar volumes ``<name>_vol`` (in :math:`\text{m}^3`),
they can be referenced directly in ``BOUT.inp`` expressions:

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
  starts with ``region_`` (so ``"puff1"`` is stored as ``"region_puff1"``).
- Pass ``exact_name=True`` to store an exact variable name without adding the
  prefix (for example ``"is_pump"``).

Mask and volume variables
~~~~~~~~~~~~~~~~~~~~~~~~~

Each annotation mask is stored as a 2D ``float64`` NetCDF variable matching the
dimensions of ``Rxy`` (``(nxg, nyg)``), strictly validated to contain only
binary ``0.0`` / ``1.0`` (or boolean) values:

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Variable / attribute
     - Value
     - Meaning
   * - ``<name>``: ``bout_type``
     - ``"Field2D"``
     - Marks the variable as a 2D BOUT++ field.
   * - ``<name>``: ``grid_annotation``
     - ``1``
     - Identifies the variable as an xHermes grid annotation mask.
   * - ``<name>``: ``description``
     - string (optional)
     - Human-readable description (omitted when empty).
   * - ``<name>_vol``: ``grid_annotation_vol``
     - ``1``
     - Marks the companion scalar volume variable.
   * - ``<name>_vol``: ``units``
     - ``"m^3"``
     - Units of the companion scalar volume.

Cell volumes are computed assuming toroidal axisymmetry:

.. math::

   dV = dx \, dy \, (2\pi) \, J

(falling back to :math:`J = h_\theta / B_p` when ``J`` is absent) and summed
**only over interior domain cells** (excluding X and Y guard cells), even if a
custom mask activates guard cells.

Write safety and atomicity
~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~xhermes.load.HypnotoadGrid.save` rewrites the NetCDF file atomically via
a temporary file in the target directory followed by ``os.replace``. The copy
preserves the NetCDF data model, dimensions, NetCDF4 compression/chunking
filters, groups, global/variable attributes, and variable-length string
variables (such as ``hypnotoad_inputs``).

To protect grid files from accidental corruption:

- Passing non-binary or ``NaN`` arrays to
  :meth:`~xhermes.load.HypnotoadGrid.set_annotation` raises ``ValueError``.
- Overwriting a non-annotation grid variable (for example ``Rxy``, ``dx``, or
  an existing unannotated mask) is refused unless ``overwrite=True`` and
  ``overwrite_non_annotation=True`` are both passed explicitly.
- Replacing an existing annotation requires ``overwrite=True``.
- Saving to a different existing file path ``grid.save("other.nc")`` refuses to
  overwrite it unless ``overwrite=True`` is passed.
- Removing an annotation deletes ``<name>_vol`` only when it carries
  ``grid_annotation_vol=1``.

Standard region preset
----------------------

:meth:`~xhermes.load.HypnotoadGrid.init_default_annotations` populates a
compact, topology-aware set of **domain-only** standard annotations derived
from :func:`~xhermes.selectors.selector_mask`. All guard cells are zero in the
default preset, and the bulk masks partition the interior domain cleanly with
zero overlap or gap:

.. code-block:: python

   grid["region_core"] + grid["region_sol"] + grid["region_pfr"] == grid.domain_mask

Users who need a custom mask that includes guard cells can still build and
write one freely—via NumPy indexing, :func:`~xhermes.selectors.selector_mask`
with ``include_guards=True`` (or a ``*_guards`` selector), or
:func:`~xhermes.picker.pick_annotation` with ``allow_guards=True``.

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

   This feature also adds the ``outer_midplane`` and ``inner_midplane``
   poloidal selectors, the ``separatrix`` radial selector (2-cell straddling
   slices around ``ixseps1g``), and :func:`~xhermes.selectors.selector_mask`
   for building 2D boolean masks from any valid selector pair.
