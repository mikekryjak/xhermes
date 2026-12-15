from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from netCDF4 import Dataset as ncDataset
import numpy as np
import numpy.testing as npt
import pytest

import xhermes
from xhermes.annotations import (
    ANNOTATION_ATTR,
    ANNOTATION_VOL_ATTR,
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
    compress: bool = False,
    include_J: bool = True,
) -> Path:
    """Create a valid minimal Hypnotoad-style NetCDF grid for testing."""
    assert mxg == 2, "HypnotoadGrid assumes MXG=2"
    if topology in ("cdn", "ddn"):
        ny = 6 * ny_seg
        ny_inner = 3 * ny_seg
        jyseps1_1 = ny_seg - 1
        jyseps2_1 = 2 * ny_seg - 1
        jyseps1_2 = 4 * ny_seg - 1
        jyseps2_2 = 5 * ny_seg - 1
        num_targets = 4
    elif topology in ("lsn", "usn"):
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
    ixseps2 = ixseps1 + 1 if topology == "ddn" else ixseps1

    x_vals = np.linspace(0.0, 0.2, nx)
    if topology in ("lsn", "usn"):
        j1_1g = jyseps1_1 + myg
        j2_2g = jyseps2_2 + myg
        knots_y = [
            0,
            j1_1g,
            (j1_1g + j2_2g) // 2 - 1,
            (j1_1g + j2_2g) // 2 + 2,
            j2_2g + 1,
            nyg - 1,
        ]
        if topology == "lsn":
            knots_r = [1.35, 1.49, 1.20, 1.80, 1.51, 1.65]
            knots_z = [-0.80, -0.45, 0.0, 0.0, -0.45, -0.80]
        else:
            # USN: Rxy[0, jyseps1_1] > Rxy[0, jyseps2_2]
            knots_r = [1.65, 1.51, 1.80, 1.20, 1.49, 1.35]
            knots_z = [0.80, 0.45, 0.0, 0.0, 0.45, 0.80]
        y_arr = np.arange(nyg, dtype=np.float64)
        R_base = np.interp(y_arr, knots_y, knots_r)
        Z_base = np.interp(y_arr, knots_y, knots_z)
        Rxy = R_base[None, :] + x_vals[:, None] * 0.2
        Zxy = Z_base[None, :] + x_vals[:, None] * 0.05
        dr_half = 0.0015
        dz_half = 0.008
    else:
        half = nyg // 2
        R_prof = np.concatenate([np.full(half, 1.1), np.full(nyg - half, 1.9)])
        Z_prof = np.concatenate(
            [np.linspace(-0.8, 0.8, half), np.linspace(0.8, -0.8, nyg - half)]
        )
        Rxy = R_prof[None, :] + x_vals[:, None] * 0.4
        Zxy = Z_prof[None, :] + x_vals[:, None] * 0.02
        dr_half = 0.45 * (0.4 * (x_vals[1] - x_vals[0]))
        dz_half = 0.45 * (1.6 / max(half - 1, 1))

    R_ll, R_lr = Rxy - dr_half, Rxy + dr_half
    R_ur, R_ul = Rxy + dr_half, Rxy - dr_half
    Z_ll, Z_lr = Zxy - dz_half, Zxy - dz_half
    Z_ur, Z_ul = Zxy + dz_half, Zxy + dz_half

    dx = np.full((nx, nyg), 0.01, dtype=np.float64)
    dy = np.full((nx, nyg), 0.05, dtype=np.float64)
    J = np.linspace(0.8, 1.4, nx, dtype=np.float64)[:, None] * np.ones((1, nyg))
    Bpxy = np.full((nx, nyg), 0.5, dtype=np.float64)
    hthe = J * Bpxy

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

        svar = ds.createVariable("curvature_type", str, ())
        svar[...] = "curl(b/B)"

        wall_r = ds.createVariable("closed_wall_R", "f8", ("closed_wall",))
        wall_z = ds.createVariable("closed_wall_Z", "f8", ("closed_wall",))
        wall_r[...] = [0.9, 2.3, 2.3, 0.9, 0.9]
        wall_z[...] = [-1.0, -1.0, 1.0, 1.0, -1.0]

        var_kwargs = {"zlib": True, "complevel": 4} if compress else {}
        fields = [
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
            ("Bpxy", Bpxy),
            ("hthe", hthe),
        ]
        if include_J:
            fields.append(("J", J))

        for name, arr in fields:
            v = ds.createVariable(name, "f8", ("x", "y"), **var_kwargs)
            v.setncattr("bout_type", "Field2D")
            v[...] = arr

        if include_legacy_pump:
            p = ds.createVariable("is_pump", "f8", ("x", "y"))
            p.setncattr("bout_type", "Field2D")
            arr_p = np.zeros((nx, nyg), dtype=np.float64)
            arr_p[nx - mxg - 1, myg : myg + 2] = 1.0
            p[...] = arr_p

    return path


def test_new_midplane_separatrix_and_selector_mask(tmp_path, capsys):
    for topo in ("cdn", "ddn", "lsn", "usn"):
        grid_path = make_synthetic_grid(tmp_path / f"{topo}.nc", topology=topo)
        grid = xhermes.HypnotoadGrid(str(grid_path))

        omp = xhermes.selector_poloidal(grid, "outer_midplane")
        imp = xhermes.selector_poloidal(grid, "inner_midplane")
        sep = xhermes.selector_radial(grid, "separatrix")

        assert isinstance(omp, slice) and (omp.stop - omp.start == 2)
        assert isinstance(imp, slice) and (imp.stop - imp.start == 2)
        assert isinstance(sep, slice) and (sep.stop - sep.start == 2)

        sel = xhermes.selector_2d(grid, "separatrix", "outer_midplane")
        assert grid["Rxy"][sel].shape == (2, 2)

        # Non-contiguous radial + poloidal arrays work cleanly in selector_mask without stdout spam
        m = xhermes.selector_mask(grid, "xguards", "pfr")
        assert m.dtype == bool
        assert int(np.count_nonzero(m)) > 0
        assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "topology,myg",
    [("cdn", 2), ("ddn", 2), ("lsn", 2), ("usn", 2), ("cdn", 0)],
)
def test_init_default_annotations_partition_and_volumes(tmp_path, topology, myg):
    grid_path = make_synthetic_grid(
        tmp_path / f"{topology}_myg{myg}.nc", topology=topology, myg=myg
    )
    grid = xhermes.HypnotoadGrid(str(grid_path))
    written = grid.init_default_annotations()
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

    masks = grid.annotation_masks()
    dom_mask = grid.domain_mask
    dv = grid.cell_volumes

    # Bulk masks partition the interior domain cleanly with zero overlap/gap and zero guards
    total = masks["region_core"] + masks["region_sol"] + masks["region_pfr"]
    npt.assert_array_equal(total, dom_mask.astype(np.float64))

    for info in written:
        assert np.all(masks[info.name][~dom_mask] == 0.0), f"{info.name} leaked into guards"
    assert int(np.count_nonzero(masks["region_omp_sep"] > 0.5)) == 4

    # Save atomically and verify minimal NetCDF schema on disk
    grid.save()
    with ncDataset(str(grid_path), "r") as ds:
        for info in written:
            var = ds.variables[info.name]
            assert var.dtype == np.float64
            assert var.getncattr("bout_type") == "Field2D"
            assert int(var.getncattr(ANNOTATION_ATTR)) == 1
            for dropped in ("guards", "source", "volume_var", "recipe_json"):
                assert dropped not in var.ncattrs()

            vol_var = ds.variables[f"{info.name}_vol"]
            assert vol_var.shape == ()
            assert int(vol_var.getncattr(ANNOTATION_VOL_ATTR)) == 1
            assert vol_var.getncattr("units") == "m^3"
            assert "mask_var" not in vol_var.ncattrs()

            expected_vol = float(np.sum(dv[(masks[info.name] > 0.5) & dom_mask]))
            assert float(vol_var[...]) == pytest.approx(expected_vol, rel=1e-12)


def test_user_can_write_mask_with_guards_and_strict_validation(tmp_path):
    grid_path = make_synthetic_grid(tmp_path / "guards.nc", topology="cdn")
    grid = xhermes.HypnotoadGrid(str(grid_path))
    dom_mask = grid.domain_mask
    dv = grid.cell_volumes

    # Opt-in guard cells are preserved verbatim, while volume integrates domain only
    custom = np.zeros_like(dom_mask, dtype=bool)
    custom[0:4, 0:6] = True
    assert np.any(custom & (~dom_mask))
    info = grid.set_annotation("with_guards", custom)
    assert info.cell_count > info.domain_cell_count
    assert info.volume == pytest.approx(float(np.sum(dv[custom & dom_mask])), rel=1e-12)

    grid.save()
    reloaded = xhermes.HypnotoadGrid(str(grid_path))
    npt.assert_array_equal(reloaded["region_with_guards"], custom.astype(np.float64))

    # Continuous and NaN arrays are rejected rather than silently binarised
    bad_cont = np.full(dom_mask.shape, 0.25, dtype=np.float64)
    with pytest.raises(ValueError, match="binary"):
        grid.set_annotation("bad_cont", bad_cont)

    bad_nan = np.zeros(dom_mask.shape, dtype=np.float64)
    bad_nan[3, 3] = np.nan
    with pytest.raises(ValueError, match="binary"):
        grid.set_annotation("bad_nan", bad_nan)


def test_write_safety_output_protection_compression_and_volume_fallback(tmp_path):
    grid_path = make_synthetic_grid(
        tmp_path / "safety.nc",
        topology="cdn",
        include_legacy_pump=True,
        compress=True,
        include_J=False,
    )
    grid = xhermes.HypnotoadGrid(str(grid_path))

    # Cell volume falls back to hthe / Bpxy when J is absent
    assert np.all(grid.cell_volumes > 0.0)

    mask = np.zeros_like(grid.domain_mask, dtype=bool)
    mask[9, 4:7] = True

    # Refuse overwriting protected non-annotation variable without opt-in
    with pytest.raises(ValueError, match="non-annotation"):
        grid.set_annotation("Rxy", mask, exact_name=True, overwrite=True)

    # Normal write, duplicate refusal, and overwrite
    info = grid.set_annotation("puff1", mask, description="Test puff")
    assert info.name == "region_puff1"
    assert info.cell_count == 3
    with pytest.raises(FileExistsError):
        grid.set_annotation("puff1", mask, overwrite=False)

    mask2 = np.zeros_like(grid.domain_mask, dtype=bool)
    mask2[9, 4:9] = True
    info2 = grid.set_annotation("puff1", mask2, overwrite=True)
    assert info2.cell_count == 5

    # Explicit opt-in allows migrating an existing non-annotation variable (e.g. is_pump)
    pump_info = grid.set_annotation(
        "is_pump",
        mask,
        exact_name=True,
        overwrite=True,
        overwrite_non_annotation=True,
    )
    assert pump_info.name == "is_pump"

    # Saving to an existing destination path fails without overwrite=True
    existing_out = tmp_path / "already_exists.nc"
    existing_out.write_bytes(b"placeholder")
    with pytest.raises(FileExistsError):
        grid.save(output=existing_out, overwrite=False)

    grid.save(output=existing_out, overwrite=True)

    # NetCDF4 compression filters and vlen strings survive save()
    with ncDataset(str(existing_out), "r") as ds:
        assert ds.variables["Rxy"].filters()["zlib"] is True
        assert str(ds.variables["curvature_type"][...]) == "curl(b/B)"
        assert "region_puff1" in ds.variables
        assert "region_puff1_vol" in ds.variables

    # Refuse removing non-annotation variable
    with pytest.raises(ValueError, match="non-annotation"):
        grid.remove_annotation("Rxy", exact_name=True)

    # Remove puff1 removes both mask and verified scalar volume on save
    removed = grid.remove_annotation("puff1")
    assert removed == "region_puff1"
    grid.save()
    with ncDataset(str(existing_out), "r") as ds:
        assert "region_puff1" not in ds.variables
        assert "region_puff1_vol" not in ds.variables
        assert "Rxy" in ds.variables


def test_in_memory_plot_remove_guards_and_double_null_separatrix(tmp_path):
    grid_path = make_synthetic_grid(tmp_path / "ddn.nc", topology="ddn")
    grid = xhermes.HypnotoadGrid(str(grid_path))
    grid.init_default_annotations()

    # In-memory plotting works before save and after remove_guards()
    stripped = grid.remove_guards()
    assert stripped.filepath is None
    with pytest.raises(ValueError, match="without a source filepath"):
        stripped.save()

    png_stripped = tmp_path / "stripped.png"
    fig, axes = xhermes.plot_annotations(
        stripped, names=["core", "omp_sep"], save=png_stripped, show=False
    )
    assert png_stripped.exists() and png_stripped.stat().st_size > 0
    # Logical panel uses pcolormesh (QuadMesh) with X horizontal / Y vertical
    assert any(isinstance(c, QuadMesh) for c in axes[0].collections)
    assert axes[0].get_xlabel() == "X index"
    assert axes[0].get_ylabel() == "Y index"
    # DDN poloidal separatrix splits inner/outer branches (2 for ixseps1g + 2 for ixseps2g + 1 wall = 5 lines)
    assert len(axes[1].lines) == 5
    plt.close(fig)

    # Caller-supplied axes honours save= and preserves caller's suptitle
    fig2, axes2 = plt.subplots(1, 2)
    fig2.suptitle("Caller title")
    png_custom = tmp_path / "caller_axes.png"
    xhermes.plot_annotations(
        grid, names=["core"], axes=axes2, save=png_custom, show=False
    )
    assert png_custom.exists() and png_custom.stat().st_size > 0
    assert fig2._suptitle.get_text() == "Caller title"
    plt.close(fig2)
