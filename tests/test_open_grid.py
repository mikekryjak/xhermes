#!/usr/bin/env python3

import json
import warnings
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from netCDF4 import Dataset as ncDataset

import xhermes

POLOIDAL_RCOORDS_FILE = Path(__file__).parent / "test_slice_poloidal_reference.json"
RADIAL_RCOORDS_FILE = Path(__file__).parent / "test_slice_radial_reference.json"

EXPECTED_NCORES = {
    "cdn": [6, 12],
    "cdn_noguards": [6, 12],
    "ldn": [6, 12],
    "ldn_noguards": [6, 12],
    "lsn": [4, 8],
    "lsn_noguards": [4, 8],
    "usn": [4, 8],
    "usn_noguards": [4, 8],
    "udn2": [6, 12],
    "udn2_noguards": [6, 12],
}

GRID_FILENAMES = {
    "lsn": "example_lsn.grd.nc",
    "lsn_noguards": "example_lsn_noguards.grd.nc",
    "usn": "example_usn.grd.nc",
    "usn_noguards": "example_usn_noguards.grd.nc",
    "cdn": "example_cdn.grd.nc",
    "cdn_noguards": "example_cdn_noguards.grd.nc",
    "ldn": "example_ldn.grd.nc",
    "ldn_noguards": "example_ldn_noguards.grd.nc",
    "udn2": "example_udn2.grd.nc",
    "udn2_noguards": "example_udn2_noguards.grd.nc",
}


@pytest.fixture(scope="session")
def example_grid_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hypnotoad_open_grid")
    zip_path = tmp / "Hypnotoad_examples.zip"
    url = "https://zenodo.org/records/17966926/files/Hypnotoad_examples.zip"
    urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(tmp)
    return tmp


@pytest.fixture(scope="session")
def open_grids(example_grid_dir):
    grids = {
        name: xhermes.open_grid(example_grid_dir / fname)
        for name, fname in GRID_FILENAMES.items()
    }
    grids["lsn_removeguards"] = grids["lsn"].hermes.remove_guards()
    grids["cdn_removeguards"] = grids["cdn"].hermes.remove_guards()
    return grids


def test_open_grid_dataset_and_geometry(example_grid_dir, open_grids):
    meta_keys = [
        "topology",
        "nx",
        "ny",
        "nxg",
        "nyg",
        "MXG",
        "MYG",
        "ixseps1g",
        "ixseps2g",
        "jyseps1_1g",
        "jyseps1_2g",
        "jyseps2_1g",
        "jyseps2_2g",
        "ny_innerg",
        "targets",
    ]

    for name, fname in GRID_FILENAMES.items():
        ds = open_grids[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy = xhermes.HypnotoadGrid(example_grid_dir / fname)

        assert isinstance(ds, xr.Dataset)
        assert ds.attrs["geometry"] == "toroidal"
        assert ds.sizes["x"] == ds.metadata["nxg"]
        assert ds.sizes["theta"] == ds.metadata["nyg"]
        assert "R" in ds.coords and "Z" in ds.coords and "psi_poloidal" in ds.coords
        assert "theta_idx" in ds.coords
        for var in ["dr", "hthe", "dpol", "dtor", "dv", "x_idx", "y_idx"]:
            assert var in ds

        for key in meta_keys:
            assert ds.metadata[key] == legacy.metadata[key], (
                f"Metadata mismatch for {key} on {name}"
            )

        npt.assert_array_equal(ds["R"].values, legacy["Rxy"])
        npt.assert_array_equal(ds["Z"].values, legacy["Zxy"])
        npt.assert_array_equal(ds["psi_poloidal"].values, legacy["psixy"])
        npt.assert_array_equal(ds["poloidal_angle"].values, legacy["theta"])
        npt.assert_array_equal(ds["hthe"].values, legacy["hthe"])

        # Independent physical volume and toroidal-length identities
        npt.assert_allclose(ds["dtor"].values, 2 * np.pi * ds["R"].values, rtol=1e-6)
        npt.assert_allclose(
            ds["dv"].values,
            ds["dr"].values * ds["dpol"].values * ds["dtor"].values,
            rtol=1e-6,
        )

        # Index arrays
        npt.assert_array_equal(ds["theta_idx"].values, np.arange(ds.sizes["theta"]))
        npt.assert_array_equal(ds["x_idx"].values[:, 0], np.arange(ds.sizes["x"]))
        npt.assert_array_equal(ds["y_idx"].values[0, :], np.arange(ds.sizes["theta"]))

        # Metadata & geometry attrs propagated to variables
        assert ds["Bxy"].metadata == ds.metadata
        assert ds["Bxy"].attrs["geometry"] == "toroidal"
        assert ds["psi_poloidal"].attrs["units"] == "Wb"

    # Disconnected double-null separatrix ordering
    assert (
        open_grids["ldn"].metadata["ixseps1g"] < open_grids["ldn"].metadata["ixseps2g"]
    )
    assert (
        open_grids["udn2"].metadata["ixseps2g"]
        < open_grids["udn2"].metadata["ixseps1g"]
    )


def test_open_grid_selectors_match_reference(example_grid_dir, open_grids):
    with open(POLOIDAL_RCOORDS_FILE) as f:
        poloidal_ref = json.load(f)
    with open(RADIAL_RCOORDS_FILE) as f:
        radial_ref = json.load(f)

    # Completeness checks against return_available=True
    avail_radial = xhermes.selector_radial(open_grids["lsn"], return_available=True)
    assert set(avail_radial).issubset(radial_ref.keys())
    avail_pol_sn = xhermes.selector_poloidal(open_grids["lsn"], return_available=True)
    assert set(avail_pol_sn).issubset(poloidal_ref.keys())
    avail_pol_dn = xhermes.selector_poloidal(open_grids["cdn"], return_available=True)
    assert set(avail_pol_dn).issubset(poloidal_ref.keys())

    # Radial reference checks (all 4 reference grids)
    radial_test_grids = ["lsn", "lsn_removeguards", "cdn", "cdn_removeguards"]
    for selection in avail_radial:
        for grid_name in radial_test_grids:
            ds = open_grids[grid_name]
            if "guard" in selection and ds.metadata["MXG"] == 0:
                with pytest.raises(ValueError, match="MXG is 0"):
                    xhermes.selector_radial(ds, selection)
                continue
            expected = radial_ref[selection][grid_name]
            rad_sel = xhermes.selector_radial(ds, selection)
            npt.assert_array_equal(
                ds["R"].isel(x=rad_sel).values,
                expected,
                err_msg=f"Radial mismatch for {selection} on {grid_name}",
            )

    # Also verify radial selectors on remaining topologies against HypnotoadGrid
    for grid_name in ["usn", "ldn", "udn2", "lsn_noguards", "cdn_noguards"]:
        ds = open_grids[grid_name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy = xhermes.HypnotoadGrid(example_grid_dir / GRID_FILENAMES[grid_name])
        for selection in avail_radial:
            rad_sel = xhermes.selector_radial(ds, selection)
            npt.assert_array_equal(
                ds["R"].isel(x=rad_sel).values,
                legacy["Rxy"][xhermes.selector_radial(legacy, selection), :],
            )

    # Poloidal reference checks across all SN and DN grids
    sn_grids = ["lsn", "lsn_noguards", "usn", "usn_noguards", "lsn_removeguards"]
    dn_grids = [
        "cdn",
        "cdn_noguards",
        "ldn",
        "ldn_noguards",
        "udn2",
        "udn2_noguards",
        "cdn_removeguards",
    ]
    for avail_pol, grid_names in [(avail_pol_sn, sn_grids), (avail_pol_dn, dn_grids)]:
        for selection in avail_pol:
            for grid_name in grid_names:
                ds = open_grids[grid_name]
                if "guard" in selection and ds.metadata["MYG"] == 0:
                    with pytest.raises(ValueError, match="MYG is 0"):
                        xhermes.selector_2d(ds, "domain", selection)
                    if selection == "yguards":
                        with pytest.raises(ValueError):
                            xhermes.selector_poloidal(ds, selection)
                    continue
                expected = poloidal_ref[selection][grid_name]
                pol_sel = xhermes.selector_poloidal(ds, selection)
                npt.assert_array_equal(
                    ds["R"].isel(theta=pol_sel).values,
                    expected,
                    err_msg=f"Poloidal mismatch for {selection} on {grid_name}",
                )


def test_open_grid_select_region_dataset_and_dataarray(open_grids):
    # Single-null Dataset AND DataArray (exercises selector_poloidal on DataArray!)
    for sn_name in ["lsn", "usn", "lsn_removeguards"]:
        ds = open_grids[sn_name]
        sub_ds = ds.hermes.select_region("domain", "outer_target")
        sub_da = ds["Bxy"].hermes.select_region("domain", "outer_target")
        assert isinstance(sub_ds, xr.Dataset)
        assert isinstance(sub_da, xr.DataArray)
        expected_nx = ds.metadata["nxg"] - 2 * ds.metadata["MXG"]
        assert sub_ds.sizes["x"] == expected_nx
        assert sub_da.shape == (expected_nx,)
        npt.assert_array_equal(sub_da.values, sub_ds["Bxy"].values)
        npt.assert_array_equal(sub_da["R"].values, sub_ds["R"].values)

    # Double-null Dataset AND DataArray
    for dn_name in ["cdn", "ldn", "udn2", "cdn_removeguards"]:
        ds = open_grids[dn_name]
        sub_ds = ds.hermes.select_region("sol", "outer_lower_sol")
        sub_da = ds["Bxy"].hermes.select_region("sol", "outer_lower_sol")
        assert isinstance(sub_ds, xr.Dataset)
        assert isinstance(sub_da, xr.DataArray)
        assert sub_da.ndim == 2
        npt.assert_array_equal(sub_da.values, sub_ds["Bxy"].values)

    # Custom selection
    custom = open_grids["cdn"].hermes.select_region(
        custom_selection=(slice(2, 5), slice(4, 10))
    )
    assert custom.sizes["x"] == 3 and custom.sizes["theta"] == 6


def test_clear_guards_all_states(example_grid_dir, open_grids):
    for name in ["lsn", "cdn"]:
        path = example_grid_dir / GRID_FILENAMES[name]
        cases = [
            ("both_guards", open_grids[name], True, True),
            (
                "no_x_guards",
                xhermes.open_grid(path, keep_xboundaries=False),
                False,
                True,
            ),
            (
                "no_y_guards",
                xhermes.open_grid(path, keep_yboundaries=False),
                True,
                False,
            ),
            (
                "no_guards",
                xhermes.open_grid(path, keep_xboundaries=False, keep_yboundaries=False),
                False,
                False,
            ),
        ]
        for label, ds, has_x, has_y in cases:
            orig = ds["Bxy"].copy()
            cleared = ds["Bxy"].hermes.clear_guards()
            # Original not mutated
            npt.assert_array_equal(ds["Bxy"].values, orig.values)

            xdom = xhermes.selector_radial(ds, "domain")
            pol_sol = xhermes.selector_poloidal(ds, "sol")
            # Interior stays finite and equal
            npt.assert_array_equal(
                cleared.isel(x=xdom, theta=pol_sol).values,
                orig.isel(x=xdom, theta=pol_sol).values,
                err_msg=f"Interior altered for {name}/{label}",
            )

            if has_x:
                xg = xhermes.selector_radial(ds, "xguards")
                assert np.all(np.isnan(cleared.isel(x=xg).values))
            if has_y:
                yg = xhermes.selector_poloidal(ds, "yguards")
                assert np.all(np.isnan(cleared.isel(theta=yg).values))
            if not has_x and not has_y:
                assert not np.any(np.isnan(cleared.values))

        # Integer DataArray (x_idx) safely converts to float with NaNs in guards
        x_idx_cleared = open_grids[name]["x_idx"].hermes.clear_guards()
        assert np.issubdtype(x_idx_cleared.dtype, np.floating)
        assert np.all(np.isnan(x_idx_cleared.isel(x=0).values))


def test_open_grid_remove_guards_and_single_axis(example_grid_dir, open_grids):
    for name in ["lsn", "usn", "cdn", "ldn", "udn2"]:
        path = example_grid_dir / GRID_FILENAMES[name]
        ds = open_grids[name]
        orig_meta = {
            k: (list(v) if isinstance(v, list) else v) for k, v in ds.metadata.items()
        }
        orig_shape = (ds.sizes["x"], ds.sizes["theta"])

        stripped = ds.hermes.remove_guards()

        # Original dataset, metadata, and nested lists remain untouched
        assert (ds.sizes["x"], ds.sizes["theta"]) == orig_shape
        assert ds.metadata == orig_meta
        stripped.metadata["targets"].append("mutated_test")
        assert "mutated_test" not in ds.metadata["targets"]
        stripped.metadata["targets"].pop()

        # Matches open_grid(..., keep_xboundaries=False, keep_yboundaries=False)
        direct = xhermes.open_grid(path, keep_xboundaries=False, keep_yboundaries=False)
        assert stripped.metadata == direct.metadata
        assert stripped["Bxy"].metadata == stripped.metadata
        assert ds["Bxy"].metadata == orig_meta
        npt.assert_array_equal(stripped["R"].values, direct["R"].values)
        npt.assert_array_equal(stripped["Z"].values, direct["Z"].values)
        npt.assert_array_equal(
            stripped["theta_idx"].values, np.arange(stripped.sizes["theta"])
        )
        npt.assert_array_equal(
            stripped["x_idx"].values[:, 0], np.arange(stripped.sizes["x"])
        )
        npt.assert_array_equal(
            stripped["y_idx"].values[0, :], np.arange(stripped.sizes["theta"])
        )

        # Single-axis open_grid flags match remove_guards(x=..., y=...)
        no_x_open = xhermes.open_grid(
            path, keep_xboundaries=False, keep_yboundaries=True
        )
        no_x_rm = ds.hermes.remove_guards(x=True, y=False)
        assert no_x_open.metadata == no_x_rm.metadata
        assert no_x_rm.sizes["x"] == orig_shape[0] - 4
        assert no_x_rm.sizes["theta"] == orig_shape[1]
        assert no_x_rm.metadata["MXG"] == 0 and no_x_rm.metadata["MYG"] == 2
        assert no_x_rm["Bxy"].metadata == no_x_rm.metadata
        npt.assert_array_equal(no_x_open["R"].values, no_x_rm["R"].values)

        no_y_open = xhermes.open_grid(
            path, keep_xboundaries=True, keep_yboundaries=False
        )
        no_y_rm = ds.hermes.remove_guards(x=False, y=True)
        assert no_y_open.metadata == no_y_rm.metadata
        assert no_y_rm.sizes["x"] == orig_shape[0]
        assert no_y_rm.sizes["theta"] == ds.metadata["ny"]
        assert no_y_rm.metadata["MXG"] == 2 and no_y_rm.metadata["MYG"] == 0
        assert int(no_y_rm["y_boundary_guards"].item()) == 0
        assert no_y_rm["Bxy"].metadata == no_y_rm.metadata
        npt.assert_array_equal(no_y_open["R"].values, no_y_rm["R"].values)

        # Sequential removal in either order matches combined removal
        xy_seq = no_x_rm.hermes.remove_guards(x=False, y=True)
        yx_seq = no_y_rm.hermes.remove_guards(x=True, y=False)
        assert xy_seq.metadata == stripped.metadata
        assert yx_seq.metadata == stripped.metadata
        npt.assert_array_equal(xy_seq["R"].values, stripped["R"].values)
        npt.assert_array_equal(yx_seq["R"].values, stripped["R"].values)

        # Matches legacy HypnotoadGrid.remove_guards()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy_stripped = xhermes.HypnotoadGrid(path).remove_guards()
        npt.assert_array_equal(stripped["R"].values, legacy_stripped["Rxy"])
        assert stripped.metadata["ixseps1g"] == legacy_stripped.metadata["ixseps1g"]
        if "double" in ds.metadata["topology"]:
            assert stripped.metadata["ixseps2g"] == legacy_stripped.metadata["ixseps2g"]
        else:
            # Single-null sentinel ixseps2 == nx clamps to new nxg
            assert stripped.metadata["ixseps2g"] == stripped.sizes["x"]

        # Repeat calls raise RuntimeError
        with pytest.raises(RuntimeError):
            stripped.hermes.remove_guards()
        with pytest.raises(RuntimeError):
            no_x_rm.hermes.remove_guards(x=True, y=False)
        with pytest.raises(RuntimeError):
            no_y_rm.hermes.remove_guards(x=False, y=True)

    with pytest.raises(ValueError):
        open_grids["cdn"].hermes.remove_guards(x=False, y=False)

    # Opening a noguards file with keep_yboundaries=False succeeds cleanly
    ng = xhermes.open_grid(
        example_grid_dir / GRID_FILENAMES["cdn_noguards"], keep_yboundaries=False
    )
    assert ng.metadata["MYG"] == 0 and ng.metadata["MXG"] == 2

    # Non-toroidal dataset raises ValueError, and 1D-sliced x preserves missing theta
    plain = xr.Dataset({"a": ("pos", [1.0, 2.0])})
    with pytest.raises(ValueError, match="2D toroidal"):
        plain.hermes.remove_guards()

    theta0 = open_grids["cdn"].isel(theta=0)
    theta0_nox = theta0.hermes.remove_guards(x=True, y=False)
    assert "theta" not in theta0_nox.dims
    assert theta0_nox.sizes["x"] == open_grids["cdn"].sizes["x"] - 4


def test_remove_guards_narrow_sol_single_null_and_sentinels(open_grids):
    # Regression test for stale ixseps1g when removing both X and Y guards on a
    # narrow-SOL single-null grid where old ixseps1g >= new nxg.
    lsn = open_grids["lsn"]
    # Trim outermost SOL cell so nxg=9, ixseps1g=5 -> after X removal nxg=5 == old ixseps1g!
    narrow = lsn.isel(x=slice(0, 9)).copy()
    m = dict(narrow.metadata)
    m["nx"] = 9
    m["nxg"] = 9
    m["ixseps1"] = 5
    m["ixseps1g"] = 5
    m["ixseps2"] = 9
    m["ixseps2g"] = 9
    narrow.attrs = dict(narrow.attrs, metadata=m)

    stripped = narrow.hermes.remove_guards(x=True, y=True)
    assert stripped.sizes["x"] == 5
    assert stripped.sizes["theta"] == lsn.metadata["ny"]
    assert stripped.metadata["ixseps1g"] == 3
    assert stripped.metadata["ixseps2g"] == 5  # clamped to nxg, not 7

    # Sentinel ixseps1 == 0 stays clamped at 0 (never negative)
    sol_only = narrow.copy()
    m0 = dict(m, ixseps1=0, ixseps1g=0)
    sol_only.attrs = dict(sol_only.attrs, metadata=m0)
    stripped0 = sol_only.hermes.remove_guards(x=True, y=False)
    assert stripped0.metadata["ixseps1g"] == 0


def test_remove_guards_with_time_dim_and_dask(open_grids):
    cdn = open_grids["cdn"]
    t_vals = np.array([0.0, 1.0, 2.0])
    field_3d = xr.DataArray(
        np.stack([cdn["Bxy"].values * (i + 1) for i in range(3)], axis=0),
        dims=("t", "x", "theta"),
    )
    ds_t = cdn.copy()
    ds_t = ds_t.assign_coords(t=("t", t_vals))
    ds_t["Te"] = field_3d
    ds_t["wtime"] = ("t", np.array([10.0, 20.0, 30.0]))

    eager = ds_t.hermes.remove_guards()
    assert eager.sizes["t"] == 3
    assert eager["Te"].dims == ("t", "x", "theta")
    assert eager["Te"].shape == (3, cdn.sizes["x"] - 4, cdn.metadata["ny"])
    npt.assert_array_equal(eager["wtime"].values, [10.0, 20.0, 30.0])

    # Dask-backed dataset preserves laziness and matches eager values
    ds_chunked = ds_t.chunk({"t": 1, "x": 5})
    lazy = ds_chunked.hermes.remove_guards()
    assert hasattr(lazy["Te"].data, "dask")
    npt.assert_array_equal(lazy["Te"].compute().values, eager["Te"].values)
    npt.assert_array_equal(lazy["R"].compute().values, eager["R"].values)


def test_open_grid_decomposition_comprehensive(open_grids):
    for name, expected in EXPECTED_NCORES.items():
        ds = open_grids[name]
        assert ds.hermes.num_processors(1, 12) == expected
        ok, msg = ds.hermes.check_decomposition(1, expected[0])
        assert ok is True
        assert msg == "Valid decomposition"

    # Guarded, noguards, and removeguards MUST agree even at max_procs=24
    # (verifies MYG >= 2 runtime MPI guard check still holds when MYG=0 in metadata)
    assert open_grids["cdn"].hermes.num_processors(1, 24) == [6, 12]
    assert open_grids["cdn_noguards"].hermes.num_processors(1, 24) == [6, 12]
    assert open_grids["cdn_removeguards"].hermes.num_processors(1, 24) == [6, 12]
    assert open_grids["lsn"].hermes.num_processors(1, 24) == [4, 8]
    assert open_grids["lsn_removeguards"].hermes.num_processors(1, 24) == [4, 8]

    # Explicit myg=0 override allows 1 y-cell per rank
    ok_myg0, _ = open_grids["cdn_removeguards"].hermes.check_decomposition(1, 24, myg=0)
    assert ok_myg0 is True

    # nxpe > 1 tests (exercises MX = nxg - 2*MXG and MXSUB >= MXG)
    # cdn has MX = 6: nxpe=2 (MXSUB=3>=2) and nxpe=3 (MXSUB=2>=2) valid;
    # nxpe=4 (MX%4!=0) and nxpe=6 (MXSUB=1<2) invalid.
    for ds in [open_grids["cdn"], open_grids["cdn_removeguards"]]:
        assert ds.hermes.num_processors(2, 24) == [12, 24]
        assert ds.hermes.num_processors(3, 36) == [18, 36]
        assert ds.hermes.num_processors(4, 24) == []
        ok_xsub, msg_xsub = ds.hermes.check_decomposition(6, 36)
        assert ok_xsub is False and "X cells per core" in msg_xsub

    # Failure branches
    cdn = open_grids["cdn"]
    assert cdn.hermes.check_decomposition(2, 5)[0] is False  # nprocs % nxpe != 0
    assert cdn.hermes.check_decomposition(4, 8)[0] is False  # MX % nxpe != 0
    assert cdn.hermes.check_decomposition(1, 5)[0] is False  # ny % nype != 0
    assert cdn.hermes.check_decomposition(1, 24)[0] is False  # num_local_y_points < MYG
    assert (
        cdn.hermes.check_decomposition(1, 3)[0] is False
    )  # poloidal region divisibility

    # Invalid non-positive / bool arguments raise ValueError
    for bad in [0, -1, True]:
        with pytest.raises(ValueError):
            cdn.hermes.check_decomposition(bad, 6)
        with pytest.raises(ValueError):
            cdn.hermes.check_decomposition(1, bad)
        with pytest.raises(ValueError):
            cdn.hermes.num_processors(bad, 12)

    # Single-null metadata dict without ny_inner still works
    sn_meta = {k: v for k, v in open_grids["lsn"].metadata.items() if k != "ny_inner"}
    assert xhermes.utils._check_decomposition(sn_meta, 1, 4) == (
        True,
        "Valid decomposition",
    )


def test_open_grid_mxg_and_netcdf_edge_cases(example_grid_dir, tmp_path):
    lsn_path = example_grid_dir / "example_lsn.grd.nc"

    # mxg validation
    ds_mxg0 = xhermes.open_grid(lsn_path, mxg=0)
    assert (
        ds_mxg0.metadata["MXG"] == 0 and ds_mxg0.metadata["keep_xboundaries"] is False
    )
    ds_mxg1 = xhermes.open_grid(lsn_path, mxg=1)
    assert ds_mxg1.metadata["MXG"] == 1
    for bad_mxg in [-1, True, 5, 1.5]:
        with pytest.raises(ValueError, match="mxg"):
            xhermes.open_grid(lsn_path, mxg=bad_mxg)

    # Synthetic NetCDF grid: no corners, wall dim "t", size-1 "z", missing y_boundary_guards,
    # masked float array with _FillValue, global/var attrs, and NetCDF round-trip
    dst = tmp_path / "lsn_edge.grd.nc"
    with ncDataset(lsn_path, "r") as nc_in, ncDataset(dst, "w") as nc_out:
        nc_out.setncattr("grid_note", "synthetic-test")
        for dim_name, dim in nc_in.dimensions.items():
            out_dim = "t" if dim_name == "closed_wall" else dim_name
            nc_out.createDimension(out_dim, len(dim))
        nc_out.createDimension("z", 1)
        for name, var in nc_in.variables.items():
            if "corner" in name or name == "y_boundary_guards":
                continue
            if not (
                isinstance(var.dtype, np.dtype) and np.issubdtype(var.dtype, np.number)
            ):
                continue
            dims = tuple("t" if d == "closed_wall" else d for d in var.dimensions)
            out_var = nc_out.createVariable(name, var.datatype, dims)
            out_var[:] = var[:]
        dummy = nc_out.createVariable("dummy_src", "f8", ("x", "y", "z"))
        dummy.setncattr("custom_attr", "kept")
        dummy[:] = np.ones((len(nc_in.dimensions["x"]), len(nc_in.dimensions["y"]), 1))
        masked_var = nc_out.createVariable(
            "masked_field", "f8", ("x", "y"), fill_value=-999.0
        )
        arr = np.ma.array(
            np.ones((len(nc_in.dimensions["x"]), len(nc_in.dimensions["y"]))),
            mask=False,
        )
        arr[0, 0] = np.ma.masked
        masked_var[:] = arr

    ds = xhermes.open_grid(dst)
    assert "t" not in ds.dims
    assert "z" not in ds.dims
    assert "closed_wall" in ds.dims
    assert ds["dummy_src"].dims == ("x", "theta")
    assert ds["dummy_src"].attrs["custom_attr"] == "kept"
    assert ds.attrs["grid_note"] == "synthetic-test"
    assert "Rxy_lower_left_corners" not in ds
    # MYG inferred cleanly when y_boundary_guards is absent
    assert ds.metadata["MYG"] == 2
    assert np.isnan(ds["masked_field"].values[0, 0])
    assert ds["masked_field"].values[1, 1] == 1.0
    assert "_FillValue" not in ds["masked_field"].attrs

    # Round-trip write to NetCDF works cleanly once non-NetCDF dict metadata is stripped
    roundtrip = tmp_path / "roundtrip.nc"
    ds_out = ds.drop_vars(["x_idx", "y_idx"]).copy()
    ds_out.attrs.pop("metadata", None)
    for name in list(ds_out.data_vars) + list(ds_out.coords):
        ds_out[name].attrs = {
            k: v for k, v in ds_out[name].attrs.items() if k != "metadata"
        }
    ds_out.to_netcdf(roundtrip)
    assert roundtrip.exists()

    # Mismatched y_boundary_guards raises ValueError
    bad_y = tmp_path / "lsn_bad_yguards.grd.nc"
    with ncDataset(lsn_path, "r") as nc_in, ncDataset(bad_y, "w") as nc_out:
        for dim_name, dim in nc_in.dimensions.items():
            nc_out.createDimension(dim_name, len(dim))
        for name, var in nc_in.variables.items():
            if not (
                isinstance(var.dtype, np.dtype) and np.issubdtype(var.dtype, np.number)
            ):
                continue
            out_var = nc_out.createVariable(name, var.datatype, var.dimensions)
            out_var[:] = 0 if name == "y_boundary_guards" else var[:]
    with pytest.raises(ValueError, match="does not match"):
        xhermes.open_grid(bad_y)


def test_open_grid_plotting(open_grids):
    for name in ["lsn", "cdn", "cdn_removeguards"]:
        ds = open_grids[name]
        fig = Figure()
        FigureCanvasAgg(fig)
        axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]
        xhermes.plot_selection(ds, "domain", "sol", axes=axes)
        assert axes[0].get_title() == "Logical grid"
        assert axes[1].get_title() == "Poloidal grid"
        assert len(axes[1].collections) >= 1

        fig2 = Figure()
        FigureCanvasAgg(fig2)
        ax = fig2.add_subplot(1, 1, 1)
        xhermes.plot_grid(
            ds,
            mode="poloidal",
            plot_region_boundaries=False,
            plot_regions=True,
            ax=ax,
        )
        assert len(ax.collections) >= 1


def test_hypnotoad_grid_deprecation_and_compat(example_grid_dir):
    path = example_grid_dir / "example_cdn.grd.nc"
    with pytest.warns(DeprecationWarning, match="open_grid"):
        g = xhermes.HypnotoadGrid(path)
    assert g.metadata["topology"] == "connected-double-null"

    # copy() does not emit a duplicate warning and isolates data/metadata
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g_copy = g.copy()
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    g_copy.metadata["MXG"] = 99
    assert g.metadata["MXG"] == 2

    # remove_guards, check_decomposition, and num_processors still work
    stripped = g.remove_guards()
    assert stripped.metadata["MXG"] == 0 and stripped.metadata["MYG"] == 0
    with pytest.raises(RuntimeError):
        stripped.remove_guards()
    assert g.check_decomposition(1, 6)[0] is True
    assert g.check_decomposition(1, 5)[0] is False
    assert g.num_processors(2, 24) == [12, 24]
    assert stripped.num_processors(2, 24) == [12, 24]
