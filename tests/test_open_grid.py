#!/usr/bin/env python3

import json
import warnings
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from netCDF4 import Dataset as ncDataset

import xhermes

matplotlib.use("Agg")
from matplotlib import pyplot as plt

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
        npt.assert_allclose(
            ds["dr"].values, ds["dx"].values / (ds["R"].values * ds["Bpxy"].values)
        )
        npt.assert_allclose(ds["hthe"].values, ds["J"].values * ds["Bpxy"].values)
        npt.assert_allclose(ds["dpol"].values, ds["dy"].values * ds["hthe"].values)

        assert ds["Bxy"].metadata == ds.metadata
        assert "poloidal_angle" in ds


def test_open_grid_selectors_match_reference(open_grids):
    with open(POLOIDAL_RCOORDS_FILE) as f:
        poloidal_ref = json.load(f)
    with open(RADIAL_RCOORDS_FILE) as f:
        radial_ref = json.load(f)

    radial_test_grids = ["lsn", "lsn_removeguards", "cdn", "cdn_removeguards"]
    for selection, grid_map in radial_ref.items():
        for grid_name in radial_test_grids:
            if grid_name not in grid_map:
                continue
            expected = grid_map[grid_name]
            ds = open_grids[grid_name]
            rad_sel = xhermes.selector_radial(ds, selection)
            actual = ds["R"].isel(x=rad_sel).values
            npt.assert_array_equal(
                actual,
                expected,
                err_msg=f"Radial mismatch for {selection} on {grid_name}",
            )

    for selection, grid_map in poloidal_ref.items():
        for grid_name, expected in grid_map.items():
            if grid_name not in open_grids:
                continue
            ds = open_grids[grid_name]
            pol_sel = xhermes.selector_poloidal(ds, selection)
            actual = ds["R"].isel(theta=pol_sel).values
            npt.assert_array_equal(
                actual,
                expected,
                err_msg=f"Poloidal mismatch for {selection} on {grid_name}",
            )


def test_open_grid_select_region(open_grids):
    sn_sub = open_grids["lsn"].hermes.select_region("domain", "outer_target")
    assert isinstance(sn_sub, xr.Dataset)
    assert sn_sub.sizes["x"] == open_grids["lsn"].metadata["nxg"] - 4

    dn_da = open_grids["cdn"]["Bxy"].hermes.select_region("sol", "outer_lower_sol")
    assert isinstance(dn_da, xr.DataArray)
    assert dn_da.ndim == 2


def test_open_grid_remove_guards(example_grid_dir, open_grids):
    for name in ["lsn", "cdn", "ldn", "udn2"]:
        ds = open_grids[name]
        orig_meta = dict(ds.metadata)
        orig_shape = (ds.sizes["x"], ds.sizes["theta"])

        stripped = ds.hermes.remove_guards()

        # Original dataset and metadata remain untouched
        assert (ds.sizes["x"], ds.sizes["theta"]) == orig_shape
        assert ds.metadata == orig_meta

        # Matches open_grid(..., keep_xboundaries=False, keep_yboundaries=False)
        direct = xhermes.open_grid(
            example_grid_dir / GRID_FILENAMES[name],
            keep_xboundaries=False,
            keep_yboundaries=False,
        )
        assert stripped.metadata == direct.metadata
        npt.assert_array_equal(stripped["R"].values, direct["R"].values)
        npt.assert_array_equal(stripped["Z"].values, direct["Z"].values)
        npt.assert_array_equal(
            stripped["theta_idx"].values, np.arange(stripped.sizes["theta"])
        )

        # Matches legacy HypnotoadGrid.remove_guards()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy_stripped = xhermes.HypnotoadGrid(
                example_grid_dir / GRID_FILENAMES[name]
            ).remove_guards()
        npt.assert_array_equal(stripped["R"].values, legacy_stripped["Rxy"])
        assert stripped.metadata["MXG"] == 0
        assert stripped.metadata["MYG"] == 0
        assert stripped.metadata["ixseps1g"] == legacy_stripped.metadata["ixseps1g"]
        assert stripped.metadata["ixseps2g"] == legacy_stripped.metadata["ixseps2g"]

        # Calling remove_guards again raises
        with pytest.raises(RuntimeError):
            stripped.hermes.remove_guards()

    # Selective X-only and Y-only guard removal
    cdn = open_grids["cdn"]
    no_x = cdn.hermes.remove_guards(x=True, y=False)
    assert no_x.metadata["MXG"] == 0 and no_x.metadata["MYG"] == 2
    with pytest.raises(RuntimeError):
        no_x.hermes.remove_guards(x=True, y=False)

    no_y = cdn.hermes.remove_guards(x=False, y=True)
    assert no_y.metadata["MXG"] == 2 and no_y.metadata["MYG"] == 0
    with pytest.raises(RuntimeError):
        no_y.hermes.remove_guards(x=False, y=True)

    with pytest.raises(ValueError):
        cdn.hermes.remove_guards(x=False, y=False)

    # Opening a noguards file with keep_yboundaries=False works cleanly
    ng = xhermes.open_grid(
        example_grid_dir / GRID_FILENAMES["cdn_noguards"], keep_yboundaries=False
    )
    assert ng.metadata["MYG"] == 0
    assert ng.metadata["MXG"] == 2


def test_open_grid_decomposition(open_grids):
    for name, expected in EXPECTED_NCORES.items():
        ds = open_grids[name]
        assert ds.hermes.num_processors(1, 12) == expected
        ok, msg = ds.hermes.check_decomposition(1, expected[0])
        assert ok is True
        assert msg == "Valid decomposition"

    # Still matches after guard removal
    assert open_grids["lsn_removeguards"].hermes.num_processors(1, 12) == [4, 8]
    assert open_grids["cdn_removeguards"].hermes.num_processors(1, 12) == [6, 12]


def test_open_grid_plotting(open_grids):
    fig, axes = plt.subplots(1, 2)
    try:
        xhermes.plot_selection(open_grids["cdn"], "domain", "sol", axes=axes)
    finally:
        plt.close(fig)


def test_open_grid_without_corners_and_extra_dims(example_grid_dir, tmp_path):
    src = example_grid_dir / "example_lsn.grd.nc"
    dst = tmp_path / "lsn_modified.grd.nc"
    with ncDataset(src, "r") as nc_in, ncDataset(dst, "w") as nc_out:
        for dim_name, dim in nc_in.dimensions.items():
            # Simulate older Hypnotoad wall dim named "t"
            out_dim = "t" if dim_name == "closed_wall" else dim_name
            nc_out.createDimension(out_dim, len(dim))
        nc_out.createDimension("z", 1)
        for name, var in nc_in.variables.items():
            if "corner" in name or not (
                isinstance(var.dtype, np.dtype) and np.issubdtype(var.dtype, np.number)
            ):
                continue
            dims = tuple("t" if d == "closed_wall" else d for d in var.dimensions)
            out_var = nc_out.createVariable(name, var.datatype, dims)
            out_var[:] = var[:]
        dummy = nc_out.createVariable("dummy_src", "f8", ("x", "y", "z"))
        dummy[:] = np.ones((len(nc_in.dimensions["x"]), len(nc_in.dimensions["y"]), 1))

    ds = xhermes.open_grid(dst)
    assert "t" not in ds.dims
    assert "z" not in ds.dims
    assert "closed_wall" in ds.dims
    assert ds["dummy_src"].dims == ("x", "theta")
    assert "Rxy_lower_left_corners" not in ds


def test_hypnotoad_grid_deprecation_warning(example_grid_dir):
    with pytest.warns(DeprecationWarning, match="open_grid"):
        g = xhermes.HypnotoadGrid(example_grid_dir / "example_cdn.grd.nc")
    assert g.metadata["topology"] == "connected-double-null"
