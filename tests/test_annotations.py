from __future__ import annotations

import json
from pathlib import Path
import shutil

from netCDF4 import Dataset as ncDataset
import numpy as np
import numpy.testing as npt
import pytest

import xhermes
from xhermes.annotations import (
    ANNOTATION_ATTR,
    ANNOTATION_VOL_ATTR,
    apply_annotations_spec,
    build_mask_from_cells,
    build_mask_from_indices,
    compute_cell_volumes,
    domain_cell_mask,
    evaluate_mask_expression,
    export_annotations_spec,
    init_default_annotations,
    list_annotations,
    load_annotation_masks,
    remove_annotation,
    set_annotation,
)


def make_synthetic_grid(
    path: Path,
    *,
    topology: str = "cdn",
    nx: int = 12,
    ny_seg: int = 4,
    mxg: int = 2,
    myg: int = 2,
    include_legacy_pump: bool = False,
) -> Path:
    """Create a valid minimal Hypnotoad-style NetCDF grid for LSN or CDN testing."""
    assert mxg == 2, "HypnotoadGrid assumes MXG=2"
    if topology == "cdn":
        # 6 poloidal regions of length ny_seg each:
        # inner_lower_div, inner_core, inner_upper_div, outer_upper_div, outer_core, outer_lower_div
        ny = 6 * ny_seg
        ny_inner = 3 * ny_seg
        jyseps1_1 = ny_seg - 1
        jyseps2_1 = 2 * ny_seg - 1
        jyseps1_2 = 4 * ny_seg - 1
        jyseps2_2 = 5 * ny_seg - 1
        num_targets = 4
    elif topology == "lsn":
        # 3 poloidal regions: inner_div, core (2*ny_seg), outer_div
        ny = 4 * ny_seg
        ny_inner = ny
        jyseps1_1 = ny_seg - 1
        jyseps2_1 = 2 * ny_seg - 1
        jyseps1_2 = jyseps2_1
        jyseps2_2 = 3 * ny_seg - 1
        num_targets = 2
    else:
        raise ValueError(f"Unsupported synthetic topology: {topology}")

    nyg = ny + myg * num_targets
    ixseps1 = mxg + (nx - 2 * mxg) // 2
    ixseps2 = ixseps1

    # Construct monotonic, non-overlapping (R, Z) coordinates with realistic R peaks for LSN midplanes
    x_vals = np.linspace(0.0, 0.2, nx)
    if topology == "lsn":
        # Real LSN R(y) has 4 turning points along separatrix:
        # inner target -> inner X-point (max) -> inner midplane (min) -> outer midplane (max) -> outer X-point (min) -> outer target
        j1_1g = jyseps1_1 + myg
        j2_2g = jyseps2_2 + myg
        knots_y = [0, j1_1g, (j1_1g + j2_2g) // 2 - 1, (j1_1g + j2_2g) // 2 + 2, j2_2g + 1, nyg - 1]
        knots_r = [1.35, 1.49, 1.20, 1.80, 1.51, 1.65]
        knots_z = [-0.80, -0.45, 0.0, 0.0, -0.45, -0.80]
        y_arr = np.arange(nyg, dtype=np.float64)
        R_base = np.interp(y_arr, knots_y, knots_r)
        Z_base = np.interp(y_arr, knots_y, knots_z)
        Rxy = R_base[None, :] + x_vals[:, None] * 0.2
        Zxy = Z_base[None, :] + x_vals[:, None] * 0.05
        dr_half = 0.0015
        dz_half = 0.008
    else:
        # CDN: inner half at R ~ 1.1..1.5, outer half at R ~ 1.9..2.3
        half = nyg // 2
        R_prof = np.concatenate(
            [np.full(half, 1.1), np.full(nyg - half, 1.9)]
        )
        Z_prof = np.concatenate(
            [np.linspace(-0.8, 0.8, half), np.linspace(0.8, -0.8, nyg - half)]
        )
        Rxy = R_prof[None, :] + x_vals[:, None] * 0.4
        Zxy = Z_prof[None, :] + x_vals[:, None] * 0.02
        dr_half = 0.45 * (0.4 * (x_vals[1] - x_vals[0]))
        dz_half = 0.45 * (1.6 / max(half - 1, 1))

    # Cell corners around cell centers
    R_ll = Rxy - dr_half
    R_lr = Rxy + dr_half
    R_ur = Rxy + dr_half
    R_ul = Rxy - dr_half
    Z_ll = Zxy - dz_half
    Z_lr = Zxy - dz_half
    Z_ur = Zxy + dz_half
    Z_ul = Zxy + dz_half

    dx = np.full((nx, nyg), 0.01, dtype=np.float64)
    dy = np.full((nx, nyg), 0.05, dtype=np.float64)
    J = np.linspace(0.8, 1.4, nx, dtype=np.float64)[:, None] * np.ones((1, nyg))

    with ncDataset(str(path), "w", format="NETCDF4") as ds:
        ds.setncattr("grid_id", f"synthetic-{topology}-{nx}x{nyg}")
        ds.createDimension("x", nx)
        ds.createDimension("y", nyg)
        ds.createDimension("closed_wall", 5)

        for k, v in [
            ("nx", nx),
            ("ny", ny),
            ("y_boundary_guards", myg),
            ("ixseps1", ixseps1),
            ("ixseps2", ixseps2),
            ("jyseps1_1", jyseps1_1),
            ("jyseps2_1", jyseps2_1),
            ("jyseps1_2", jyseps1_2),
            ("jyseps2_2", jyseps2_2),
            ("ny_inner", ny_inner),
        ]:
            var = ds.createVariable(k, "i4", ())
            var[...] = v

        # Include a vlen string variable like real Hypnotoad grids
        svar = ds.createVariable("curvature_type", str, ())
        svar[...] = "curl(b/B)"

        wall_r = ds.createVariable("closed_wall_R", "f8", ("closed_wall",))
        wall_z = ds.createVariable("closed_wall_Z", "f8", ("closed_wall",))
        wall_r[...] = [0.9, 2.3, 2.3, 0.9, 0.9]
        wall_z[...] = [-1.0, -1.0, 1.0, 1.0, -1.0]

        for name, arr in [
            ("Rxy", Rxy),
            ("Zxy", Zxy),
            ("Rxy_corners", R_ll),
            ("Rxy_lower_right_corners", R_lr),
            ("Rxy_upper_right_corners", R_ur),
            ("Rxy_upper_left_corners", R_ul),
            ("Zxy_corners", Z_ll),
            ("Zxy_lower_right_corners", Z_lr),
            ("Zxy_upper_right_corners", Z_ur),
            ("Zxy_upper_left_corners", Z_ul),
            ("dx", dx),
            ("dy", dy),
            ("J", J),
        ]:
            v = ds.createVariable(name, "f8", ("x", "y"))
            v.setncattr("bout_type", "Field2D")
            v[...] = arr

        if include_legacy_pump:
            p = ds.createVariable("is_pump", "f8", ("x", "y"))
            p.setncattr("bout_type", "Field2D")
            p[...] = 0.0

    return path


def test_new_midplane_and_separatrix_selectors(tmp_path):
    for topo in ("cdn", "lsn"):
        grid_path = make_synthetic_grid(tmp_path / f"{topo}.nc", topology=topo)
        grid = xhermes.HypnotoadGrid(str(grid_path))

        omp = xhermes.selector_poloidal(grid, "outer_midplane")
        imp = xhermes.selector_poloidal(grid, "inner_midplane")
        sep = xhermes.selector_radial(grid, "separatrix")

        assert isinstance(omp, slice)
        assert isinstance(imp, slice)
        assert isinstance(sep, slice)
        assert omp.stop - omp.start == 2
        assert imp.stop - imp.start == 2
        assert sep.stop - sep.start == 2

        sel = xhermes.selector_2d(grid, "separatrix", "outer_midplane")
        sub = grid["Rxy"][sel]
        assert sub.shape == (2, 2)


@pytest.mark.parametrize("topology", ["cdn", "lsn"])
def test_init_default_annotations_partition_and_volumes(tmp_path, topology):
    grid_path = make_synthetic_grid(tmp_path / f"{topology}.nc", topology=topology)
    written = init_default_annotations(grid_path)
    names = {info.name for info in written}

    assert {
        "region_core",
        "region_sol",
        "region_pfr",
        "region_core_boundary",
        "region_sol_boundary",
        "region_pfr_boundary",
        "region_targets",
        "region_omp",
        "region_imp",
        "region_omp_sep",
    }.issubset(names)

    masks = load_annotation_masks(grid_path)
    grid = xhermes.HypnotoadGrid(str(grid_path))
    dom_mask = domain_cell_mask(grid)
    dv = compute_cell_volumes(grid)

    # Bulk masks must partition the interior domain cleanly with zero overlap/gap and zero guards
    total = masks["region_core"] + masks["region_sol"] + masks["region_pfr"]
    npt.assert_array_equal(total, dom_mask.astype(np.float64))

    # All standard preset masks must be domain-only (zero in all guard cells)
    for info in written:
        assert np.all(masks[info.name][~dom_mask] == 0.0), f"{info.name} leaked into guards"

    # region_omp_sep must select exactly the 2x2 straddling cells
    assert int(np.count_nonzero(masks["region_omp_sep"] > 0.5)) == 4

    # Check NetCDF attributes and domain-only volume calculation
    with ncDataset(str(grid_path), "r") as ds:
        for info in written:
            var = ds.variables[info.name]
            assert var.dtype == np.float64
            assert var.getncattr("bout_type") == "Field2D"
            assert int(var.getncattr(ANNOTATION_ATTR)) == 1
            assert var.getncattr("source") == "xhermes"
            assert "guards" not in var.ncattrs()

            vol_var = ds.variables[f"{info.name}_vol"]
            assert vol_var.shape == ()
            assert int(vol_var.getncattr(ANNOTATION_VOL_ATTR)) == 1
            assert vol_var.getncattr("units") == "m^3"

            expected_vol = float(np.sum(dv[(masks[info.name] > 0.5) & dom_mask]))
            assert float(vol_var[...]) == pytest.approx(expected_vol, rel=1e-12)


def test_user_can_write_mask_with_guards(tmp_path):
    grid_path = make_synthetic_grid(tmp_path / "guards_opt_in.nc", topology="cdn")
    grid = xhermes.HypnotoadGrid(str(grid_path))
    dom_mask = domain_cell_mask(grid)
    dv = compute_cell_volumes(grid)

    # Caller-supplied mask containing guard cells is preserved verbatim
    custom = build_mask_from_indices(grid, "0:4", "0:6", include_guards=True)
    assert np.any((custom > 0.5) & (~dom_mask))
    info = set_annotation(
        grid_path,
        "with_guards",
        custom,
        recipe={"type": "indices", "x": "0:4", "y": "0:6", "include_guards": True},
    )
    assert info.cell_count > info.domain_cell_count
    assert info.volume == pytest.approx(
        float(np.sum(dv[(custom > 0.5) & dom_mask])), rel=1e-12
    )

    # Export and reapply preserves guard cells without storing a guards NetCDF attribute
    with ncDataset(str(grid_path), "r") as ds:
        assert "guards" not in ds.variables["region_with_guards"].ncattrs()

    spec = export_annotations_spec(grid_path)
    assert "guards" not in spec["annotations"][0]
    rebuilt = make_synthetic_grid(tmp_path / "rebuilt_guards.nc", topology="cdn")
    apply_annotations_spec(rebuilt, spec)
    npt.assert_array_equal(
        load_annotation_masks(rebuilt)["region_with_guards"], custom
    )


def test_write_safety_overwrite_and_removal(tmp_path):
    grid_path = make_synthetic_grid(
        tmp_path / "safety.nc", topology="cdn", include_legacy_pump=True
    )
    grid = xhermes.HypnotoadGrid(str(grid_path))
    mask = build_mask_from_indices(grid, "9", "4:7")

    # Refuse to overwrite Hypnotoad geometry variable even with exact_name + overwrite
    with pytest.raises(ValueError, match="non-annotation grid variable"):
        set_annotation(
            grid_path, "Rxy", mask, exact_name=True, overwrite=True
        )

    # Write a new puff annotation (region_puff1)
    info = set_annotation(grid_path, "puff1", mask, description="Test puff")
    assert info.name == "region_puff1"
    assert info.cell_count == 3

    # Refuse overwrite when overwrite=False
    with pytest.raises(FileExistsError):
        set_annotation(grid_path, "puff1", mask, overwrite=False)

    # Succeed with overwrite=True
    mask2 = build_mask_from_indices(grid, "9", "4:9")
    info2 = set_annotation(grid_path, "puff1", mask2, overwrite=True)
    assert info2.cell_count == 5

    # Exact-name migration of legacy is_pump works with overwrite=True
    pump_info = set_annotation(
        grid_path, "is_pump", mask, exact_name=True, overwrite=True
    )
    assert pump_info.name == "is_pump"

    # Refuse removing a geometry variable
    with pytest.raises(ValueError, match="non-annotation"):
        remove_annotation(grid_path, "Rxy", exact_name=True)

    # Removing puff1 removes both region_puff1 and region_puff1_vol
    removed = remove_annotation(grid_path, "puff1")
    assert removed == "region_puff1"
    with ncDataset(str(grid_path), "r") as ds:
        assert "region_puff1" not in ds.variables
        assert "region_puff1_vol" not in ds.variables
        assert "Rxy" in ds.variables


def test_expression_and_json_spec_portability(tmp_path):
    grid_coarse = make_synthetic_grid(tmp_path / "coarse.nc", topology="cdn", nx=12, ny_seg=4)
    grid_fine = make_synthetic_grid(tmp_path / "fine.nc", topology="cdn", nx=16, ny_seg=6)

    init_default_annotations(grid_coarse)
    g = xhermes.HypnotoadGrid(str(grid_coarse))
    masks = load_annotation_masks(grid_coarse)
    expr_mask = evaluate_mask_expression(
        "sol_boundary - targets", masks, g, include_guards=False
    )
    set_annotation(
        grid_coarse,
        "wall_not_target",
        expr_mask,
        recipe={"type": "expression", "expression": "sol_boundary - targets"},
    )

    spec_path = tmp_path / "spec.json"
    spec = export_annotations_spec(grid_coarse, spec_path=spec_path)
    assert spec["schema_version"] == 1
    assert spec_path.exists()

    # Apply the same selector + expression spec onto a higher-resolution grid
    applied = apply_annotations_spec(grid_fine, spec_path)
    assert len(applied) == len(spec["annotations"])
    fine_masks = load_annotation_masks(grid_fine)
    fine_grid = xhermes.HypnotoadGrid(str(grid_fine))
    assert fine_masks["region_core"].shape == (16, 44)
    npt.assert_array_equal(
        fine_masks["region_core"] + fine_masks["region_sol"] + fine_masks["region_pfr"],
        domain_cell_mask(fine_grid).astype(np.float64),
    )

    # Verify explicit cell-based spec round-trips identically on the same grid
    puff_cells = [[9, 10], [9, 11]]
    puff_mask = build_mask_from_cells(g, puff_cells)
    set_annotation(
        grid_coarse,
        "puff_clicked",
        puff_mask,
        recipe={"type": "cells", "cells": puff_cells},
    )
    spec2 = export_annotations_spec(grid_coarse)
    out_copy = tmp_path / "rebuilt.nc"
    make_synthetic_grid(out_copy, topology="cdn", nx=12, ny_seg=4)
    apply_annotations_spec(out_copy, spec2)
    rebuilt_masks = load_annotation_masks(out_copy)
    npt.assert_array_equal(rebuilt_masks["region_puff_clicked"], puff_mask)


def test_real_cdn_grid_smoke(tmp_path):
    real_grid = Path(
        r"c:\Users\vm9857\work\packages\holo-shed\CDN_46895_260129_nowallpump_1e21.nc"
    )
    if not real_grid.exists():
        pytest.skip("Local real CDN sample grid not present")

    copy_path = tmp_path / "cdn_copy.nc"
    shutil.copy2(real_grid, copy_path)

    written = init_default_annotations(copy_path)
    assert len(written) >= 13

    # Verify HypnotoadGrid reloads cleanly, remove_guards works, and vlen strings survive
    grid = xhermes.HypnotoadGrid(str(copy_path))
    assert grid.metadata["topology"] == "connected-double-null"
    assert int(np.count_nonzero(grid["region_omp_sep"] > 0.5)) == 4
    npt.assert_array_equal(
        np.asarray(grid["region_core"])
        + np.asarray(grid["region_sol"])
        + np.asarray(grid["region_pfr"]),
        domain_cell_mask(grid).astype(np.float64),
    )
    stripped = grid.remove_guards()
    assert stripped.metadata["MXG"] == 0
    assert stripped.metadata["MYG"] == 0

    with ncDataset(str(copy_path), "r") as ds:
        assert "hypnotoad_inputs" in ds.variables
        assert "Nd+_src" in ds.variables
        assert "is_pump" in ds.variables
