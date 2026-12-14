====================
Python API reference
====================

All high-level grid annotation functions and classes are re-exported directly
from the top-level ``xhermes`` package. Lower-level mask builders and helpers
live in ``xhermes.annotations``.

Annotation management and I/O
-----------------------------

.. autoclass:: xhermes.annotations.AnnotationInfo
   :members:

.. autofunction:: xhermes.annotations.init_default_annotations
.. autofunction:: xhermes.annotations.list_annotations
.. autofunction:: xhermes.annotations.load_annotation_masks
.. autofunction:: xhermes.annotations.set_annotation
.. autofunction:: xhermes.annotations.write_annotations
.. autofunction:: xhermes.annotations.remove_annotation

JSON specifications
-------------------

.. autofunction:: xhermes.annotations.export_annotations_spec
.. autofunction:: xhermes.annotations.apply_annotations_spec

Mask builders and geometry helpers
----------------------------------

.. autofunction:: xhermes.annotations.build_mask_from_selector
.. autofunction:: xhermes.annotations.build_mask_from_indices
.. autofunction:: xhermes.annotations.build_mask_from_cells
.. autofunction:: xhermes.annotations.evaluate_mask_expression
.. autofunction:: xhermes.annotations.parse_index_spec
.. autofunction:: xhermes.annotations.mask_to_cells
.. autofunction:: xhermes.annotations.domain_cell_mask
.. autofunction:: xhermes.annotations.compute_cell_volumes
.. autofunction:: xhermes.annotations.compute_mask_volume
.. autofunction:: xhermes.annotations.default_preset_entries
.. autofunction:: xhermes.annotations.resolve_annotation_name
.. autofunction:: xhermes.annotations.volume_var_name

Plotting
--------

.. autofunction:: xhermes.plotting.plot_annotations
.. autofunction:: xhermes.plotting.build_poloidal_vertices

Interactive picker
------------------

.. autofunction:: xhermes.picker.pick_annotation

.. autoclass:: xhermes.picker.GridAnnotationPicker
   :members:
   :undoc-members:

Grid selectors
--------------

.. autofunction:: xhermes.selectors.selector_radial
.. autofunction:: xhermes.selectors.selector_poloidal
.. autofunction:: xhermes.selectors.selector_2d
