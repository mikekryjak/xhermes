==============================
Interactive Matplotlib picker
==============================

When a region is awkward to express purely with topology selectors or index
ranges—such as a shaped baffle pump or a localised gas puff near a wall
corner—you can edit the mask interactively using the dual-view Matplotlib
picker.

Launching the picker
--------------------

Pass either an existing :class:`~xhermes.load.HypnotoadGrid` or a NetCDF grid
file path to :func:`~xhermes.picker.pick_annotation`:

.. code-block:: python

   import xhermes

   picker = xhermes.pick_annotation(
       "tokamak.nc",
       "puff1",
       output="tokamak_annotated.nc",
       description="Outer baffle puff",
   )

   # Edit an existing non-annotation variable (e.g. legacy is_pump) without wiping it
   picker = xhermes.pick_annotation(
       "tokamak.nc",
       "is_pump",
       exact_name=True,
       overwrite_non_annotation=True,
       output="tokamak_annotated.nc",
   )

If the target variable already exists on the grid (and is permitted to be
edited), its current mask is loaded into the picker; otherwise the picker
starts with an empty mask. Protected non-annotation variables fail fast in
``__init__`` unless ``overwrite_non_annotation=True`` is passed explicitly.

Layout and visual cues
----------------------

The picker shares the same logical and poloidal rendering helpers as
:func:`~xhermes.plotting.plot_annotations`:

- **Logical grid (left)**: index space rendered with cell gridlines
  (``pcolormesh``), radial index ``X`` on the horizontal axis and poloidal
  index ``Y`` on the vertical axis (matching :func:`~xhermes.plotting.plot_grid`),
  plus dashed separatrix lines.
- **Poloidal grid (right)**: physical ``(R, Z)`` space rendered as exact cell
  corner polygons (or a scatter plot fallback when corners are absent),
  overlaid with split-branch separatrix curves and the closed wall outline
  (``closed_wall_R`` / ``closed_wall_Z``).

Cell colours distinguish grid states at a glance:

- **White**: unselected interior domain cells.
- **Light grey**: guard cells (locked by default).
- **Pale blue**: reference overlay showing cells belonging to other existing
  annotations on the grid.
- **Magenta**: cells currently active in the annotation being edited.

The top status bar displays the target variable name, active cell count,
domain-only volume in :math:`\text{m}^3`, active editing mode, guard-cell state
(``guards=locked`` or ``guards=on``), ``[SAVED]`` status, and a live hover
readout ``x=..., y=..., R=... m, Z=... m`` updated only when the hovered cell
changes.

Editing tools and controls
--------------------------

Use the radio buttons and action buttons along the bottom control bar:

- **Click**: left-click any cell on either the logical or poloidal panel to
  toggle it on or off. On the poloidal panel, hit-testing checks exact cell
  corner polygons and breaks ties by nearest cell centre.
- **Box + / Box -**: drag a rectangle on either panel to add or erase all
  editable cells whose centres fall inside the box.
- **Lasso + / Lasso -**: draw a freehand polygon on either panel to add or
  erase all editable cells inside the lasso.
- **Undo**: revert the previous edit (no-op edits do not add undo entries).
- **Clear**: deselect all cells in the current mask.
- **Save**: update the mask and ``<name>_vol`` on ``picker.grid`` and
  atomically write the NetCDF file when a source filepath is available.

.. tip::

   Standard Matplotlib pan and zoom toolbar tools work seamlessly on both
   panels: whenever a toolbar navigation mode (pan or zoom) is active, click,
   box, and lasso edits are automatically paused so zooming never modifies the
   mask by accident.

Guard-cell protection
---------------------

By default (``allow_guards=False``), guard cells are locked out of clicking,
box selection, and lasso selection, and poloidal hit-testing prefers interior
domain cells when polygons overlap near boundaries. Pass ``allow_guards=True``
to unlock guard-cell editing.

Programmatic and headless control
---------------------------------

:class:`~xhermes.picker.GridAnnotationPicker` exposes its editing actions as
direct Python methods (pass ``show=False`` to
:func:`~xhermes.picker.pick_annotation`):

.. code-block:: python

   import xhermes

   picker = xhermes.pick_annotation("tokamak.nc", "puff1", show=False)
   picker.toggle_cell(37, 102)
   picker.apply_box(36.0, 37.0, 100.0, 105.0, panel="logical", add=True)
   picker.undo()
   info = picker.save()
   print(info.name, info.cell_count, info.volume)
