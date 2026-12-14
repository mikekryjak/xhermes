==============================
Interactive Matplotlib picker
==============================

When a region is awkward to express purely with topology selectors or index
ranges—such as a shaped baffle pump or a localised gas puff near a wall
corner—you can edit the mask interactively using the dual-view Matplotlib
picker.

Launching the picker
--------------------

From the command line:

.. code-block:: bash

   xhermes-grid pick tokamak.nc puff1 --description "Outer baffle puff"

   # Edit an exact variable name such as is_pump and write to a separate file
   xhermes-grid pick tokamak.nc is_pump --exact-name -o tokamak_annotated.nc

   # Unlock guard cells for editing
   xhermes-grid pick tokamak.nc custom_bulk --guards

Or from Python:

.. code-block:: python

   import xhermes

   picker = xhermes.pick_annotation(
       "tokamak.nc",
       "puff1",
       output="tokamak_annotated.nc",
       description="Outer baffle puff",
   )

If the target annotation already exists in the grid file, its current mask is
loaded into the picker for editing; otherwise the picker starts with an empty
mask.

Layout and visual cues
----------------------

The picker displays two synchronised views of the grid:

- **Logical grid (left)**: index space with poloidal index ``Y`` on the
  horizontal axis and radial index ``X`` on the vertical axis, plus dashed
  separatrix lines.
- **Poloidal grid (right)**: physical ``(R, Z)`` space rendered as exact cell
  corner polygons (via ``Rxy_*_corners`` / ``Zxy_*_corners`` when present, or a
  cell-centre scatter plot fallback), overlaid with the separatrix and closed
  wall outline (``closed_wall_R`` / ``closed_wall_Z``).

Cell colours distinguish grid states at a glance:

- **White**: unselected interior domain cells.
- **Light grey**: guard cells (locked by default).
- **Pale blue**: reference overlay showing cells belonging to other existing
  annotations in the file.
- **Magenta**: cells currently active in the annotation being edited.

The top status bar displays the target variable name, active cell count,
domain-only volume in :math:`\text{m}^3`, active editing mode, guard-cell state
(``guards=locked`` or ``guards=on``), ``[SAVED]`` status, and a live hover
readout ``x=..., y=..., R=... m, Z=... m``.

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
- **Undo**: revert the previous edit (full edit history stack, including
  ``Clear``).
- **Clear**: deselect all cells in the current mask.
- **Save**: atomically write the current mask and companion ``<name>_vol``
  scalar to disk with a ``cells`` provenance recipe. Subsequent saves update
  the written output file.

.. tip::

   Standard Matplotlib pan and zoom toolbar tools work seamlessly on both
   panels: whenever a toolbar navigation mode (pan or zoom) is active, click,
   box, and lasso edits are automatically paused so zooming never modifies the
   mask by accident.

Guard-cell protection
---------------------

By default (``allow_guards=False``), guard cells are locked out of clicking,
box selection, and lasso selection, and poloidal hit-testing prefers interior
domain cells when polygons overlap near boundaries. Pass ``--guards`` (CLI) or
``allow_guards=True`` (Python) to unlock guard-cell editing.

Programmatic and headless control
---------------------------------

:class:`~xhermes.picker.GridAnnotationPicker` exposes its editing actions as direct
Python methods, making it straightforward to script edits or test workflows
without opening a GUI window (pass ``show=False`` to
:func:`~xhermes.picker.pick_annotation`):

.. code-block:: python

   import xhermes

   picker = xhermes.pick_annotation("tokamak.nc", "puff1", show=False)
   picker.toggle_cell(37, 102)
   picker.apply_box(100.0, 105.0, 36.0, 37.0, panel="logical", add=True)
   picker.undo()
   info = picker.save()
   print(info.name, info.cell_count, info.volume)
