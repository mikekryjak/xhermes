====================
Python API reference
====================

Annotations are managed primarily through methods on
:class:`~xhermes.load.HypnotoadGrid`. Plotting, interactive picking, and
2D selector masks are re-exported directly from the top-level ``xhermes``
package.

Grid methods (``HypnotoadGrid``)
--------------------------------

.. autoclass:: xhermes.load.HypnotoadGrid
   :members: cell_volumes, domain_mask, list_annotations, annotation_masks, set_annotation, remove_annotation, init_default_annotations, save

Annotation helpers
------------------

.. autoclass:: xhermes.annotations.AnnotationInfo
   :members:

.. autofunction:: xhermes.annotations.compute_cell_volumes
.. autofunction:: xhermes.annotations.domain_cell_mask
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

.. autofunction:: xhermes.selectors.selector_mask
.. autofunction:: xhermes.selectors.selector_radial
.. autofunction:: xhermes.selectors.selector_poloidal
.. autofunction:: xhermes.selectors.selector_2d
