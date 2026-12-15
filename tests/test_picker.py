from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import xhermes
from xhermes.picker import GridAnnotationPicker

from test_annotations import make_synthetic_grid


def test_picker_click_box_lasso_undo_and_save(tmp_path):
    grid_path = make_synthetic_grid(tmp_path / "picker.nc", topology="cdn")
    grid = xhermes.HypnotoadGrid(str(grid_path))
    grid.init_default_annotations()
    grid.save()

    picker = GridAnnotationPicker(
        grid_path,
        "puff_interactive",
        description="Picked puff",
    )

    # Guard cell (x=0, y=0) is locked out by default
    assert picker.toggle_cell(0, 0) is False
    assert int(np.count_nonzero(picker.get_mask() > 0.5)) == 0

    # Logical panel matches plot_grid: X horizontal (xdata), Y vertical (ydata)
    dom_x, dom_y = 9, 5
    r_pt = float(picker.R[dom_x, dom_y])
    z_pt = float(picker.Z[dom_x, dom_y])
    assert picker.find_poloidal_cell(r_pt, z_pt) == (dom_x, dom_y)
    assert picker.find_logical_cell(float(dom_x), float(dom_y)) == (dom_x, dom_y)

    assert picker.toggle_cell(dom_x, dom_y) is True
    assert picker.get_mask()[dom_x, dom_y] == 1.0

    # Box add on logical panel (x in [8..9], y in [4..6])
    picker.set_mode("Box +")
    added = picker.apply_box(8.0, 9.0, 4.0, 6.0, panel="logical", add=True)
    assert added == 6
    assert int(np.count_nonzero(picker.get_mask() > 0.5)) == 6

    # Re-applying the exact same box is a no-op and must not pollute undo history
    hist_len = len(picker._history)
    picker.apply_box(8.0, 9.0, 4.0, 6.0, panel="logical", add=True)
    assert len(picker._history) == hist_len

    # Box erase one radial column (x == 8)
    picker.set_mode("Box -")
    erased = picker.apply_box(8.0, 8.0, 4.0, 6.0, panel="logical", add=False)
    assert erased == 3
    assert int(np.count_nonzero(picker.get_mask() > 0.5)) == 3

    # Undo brings back the erased column
    assert picker.undo() is True
    assert int(np.count_nonzero(picker.get_mask() > 0.5)) == 6

    # Lasso add on poloidal panel around a domain cell
    target_x, target_y = 3, 7
    rt, zt = float(picker.R[target_x, target_y]), float(picker.Z[target_x, target_y])
    poly = [
        (rt - 0.005, zt - 0.005),
        (rt + 0.005, zt - 0.005),
        (rt + 0.005, zt + 0.005),
        (rt - 0.005, zt + 0.005),
    ]
    picker.set_mode("Lasso +")
    n_lasso = picker.apply_lasso(poly, panel="poloidal", add=True)
    assert n_lasso >= 1
    assert picker.get_mask()[target_x, target_y] == 1.0

    # Save atomically and verify reload
    info = picker.save()
    assert picker.saved is True
    assert info.name == "region_puff_interactive"
    assert info.cell_count == int(np.count_nonzero(picker.get_mask() > 0.5))
    assert info.volume > 0.0

    reloaded = GridAnnotationPicker(grid_path, "puff_interactive")
    assert np.array_equal(reloaded.get_mask(), picker.get_mask())

    # Clear + undo
    reloaded.clear()
    assert int(np.count_nonzero(reloaded.get_mask() > 0.5)) == 0
    assert reloaded.undo() is True
    assert np.array_equal(reloaded.get_mask(), picker.get_mask())

    # Verify saved masks are readable via HypnotoadGrid and plot_annotations
    reloaded_grid = xhermes.HypnotoadGrid(str(grid_path))
    assert "region_puff_interactive" in reloaded_grid.annotation_masks()
    png_out = tmp_path / "picked.png"
    fig, _axes = xhermes.plot_annotations(
        reloaded_grid,
        names=["puff_interactive"],
        save=png_out,
        show=False,
    )
    assert png_out.exists() and png_out.stat().st_size > 0
    plt.close(fig)
    plt.close(picker.fig)
    plt.close(reloaded.fig)


def test_picker_fail_fast_and_preserves_existing_legacy_mask(tmp_path):
    grid_path = make_synthetic_grid(
        tmp_path / "legacy_picker.nc", topology="cdn", include_legacy_pump=True
    )

    # Fails immediately in __init__ when targeting a protected grid variable
    with pytest.raises(ValueError, match="non-annotation"):
        GridAnnotationPicker(grid_path, "Rxy", exact_name=True)

    # Explicit opt-in loads existing is_pump mask instead of starting from zeros
    picker = GridAnnotationPicker(
        grid_path,
        "is_pump",
        exact_name=True,
        overwrite_non_annotation=True,
    )
    assert int(np.count_nonzero(picker.get_mask() > 0.5)) == 2
    plt.close(picker.fig)
