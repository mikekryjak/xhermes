=============================
Portable JSON specifications
=============================

Annotations stored on a grid file can be exported to a version-controllable
JSON specification and reapplied onto another grid file—including grids with
different spatial resolutions.

Exporting and applying
----------------------

From the command line:

.. code-block:: bash

   # Export all annotations on source_grid.nc to a JSON file
   xhermes-grid export source_grid.nc -o spec.json

   # Apply the specification onto a fresh or higher-resolution grid
   xhermes-grid apply target_grid.nc spec.json -o target_annotated.nc

From Python:

.. code-block:: python

   import xhermes

   spec = xhermes.export_annotations_spec("source_grid.nc", spec_path="spec.json")
   written = xhermes.apply_annotations_spec(
       "target_grid.nc",
       "spec.json",
       output="target_annotated.nc",
       overwrite=True,
   )

:func:`~xhermes.annotations.apply_annotations_spec` also accepts an in-memory Python
``dict`` directly instead of a file path.

Specification schema (``schema_version: 1``)
--------------------------------------------

An exported JSON specification has the following top-level structure:

.. code-block:: json

   {
     "schema_version": 1,
     "source_grid": "coarse_cdn.nc",
     "topology": "connected-double-null",
     "grid_shape": [12, 32],
     "annotations": [
       {
         "name": "region_core",
         "exact_name": true,
         "guards": true,
         "description": "Core bulk region (fills inner X guards for flat diffusivity)",
         "spec": {
           "type": "selector",
           "radial": "core_guards",
           "poloidal": "core"
         }
       },
       {
         "name": "region_wall_not_target",
         "exact_name": true,
         "guards": false,
         "description": "Outer SOL wall excluding divertor targets",
         "spec": {
           "type": "expression",
           "expression": "sol_boundary - targets"
         }
       },
       {
         "name": "region_puff_clicked",
         "exact_name": true,
         "guards": false,
         "description": "Interactively picked gas puff",
         "spec": {
           "type": "cells",
           "cells": [[9, 10], [9, 11]]
         }
       }
     ]
   }

Hand-authored specifications can also include an optional top-level
``"preset": "default"`` key so that the standard topology-aware region preset
is generated before evaluating custom entries in ``"annotations"``:

.. code-block:: json

   {
     "schema_version": 1,
     "preset": "default",
     "annotations": [
       {
         "name": "is_pump",
         "exact_name": true,
         "guards": false,
         "description": "Outer lower divertor pump",
         "spec": {
           "type": "selector",
           "radial": "boundary_xup",
           "poloidal": "outer_lower_divertor"
         }
       },
       {
         "name": "wall_no_pump",
         "guards": false,
         "description": "SOL wall without pump",
         "spec": {
           "type": "expression",
           "expression": "sol_boundary - is_pump"
         }
       }
     ]
   }

Recipe types and resolution portability
---------------------------------------

Each annotation entry contains a ``spec`` object with one of four ``type``
values:

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - ``spec.type``
     - Required keys
     - Portability across grid resolutions
   * - ``"selector"``
     - ``"radial"``, ``"poloidal"``
     - **Fully resolution-independent.** Re-evaluated against the target grid's
       topology metadata (``ixseps1g``, ``jyseps*``, ``MXG``, ``MYG``).
   * - ``"expression"``
     - ``"expression"``
     - **Resolution-independent** when built from selector-based annotations.
       Evaluated sequentially so later annotations can reference earlier ones
       defined in the same spec or preset.
   * - ``"indices"``
     - ``"x"``, ``"y"``
     - **Index-exact.** Re-parses the radial/poloidal slice strings on the
       target grid; intended for matching grid dimensions.
   * - ``"cells"``
     - ``"cells"`` (list of ``[x, y]`` pairs)
     - **Index-exact.** Used automatically for interactively picked masks and
       masks without a recorded ``recipe_json``; reproduces the exact cells on a
       grid of matching shape.

.. note::

   When :func:`~xhermes.annotations.export_annotations_spec` exports an annotation whose
   ``recipe_json`` is ``selector``, ``indices``, or ``expression``, that recipe
   is preserved verbatim. For annotations created via the interactive picker or
   with custom numpy arrays (no symbolic recipe), export automatically falls
   back to storing explicit ``"cells"`` coordinates.
