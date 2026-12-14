import copy

import numpy as np
import xarray as xr
from xarray import register_dataarray_accessor, register_dataset_accessor
from xbout import BoutDataArrayAccessor, BoutDatasetAccessor

from .selectors import _select_region, selector_poloidal, selector_radial
from .utils import _check_decomposition, _num_processors


@register_dataset_accessor("hermes")
class HermesDatasetAccessor(BoutDatasetAccessor):
    """
    Methods on Hermes-3 datasets
    """

    def __init__(self, ds):
        super().__init__(ds)

    def select_region(
        self, radial_region=None, poloidal_region=None, custom_selection=None
    ):
        """
        Select a radial/poloidal region from the dataset

        Parameters
        ----------
        poloidal_region : str
            Poloidal region name to select. See xhermes.selectors.get_poloidal_slices.
        radial_region : str
            Radial region name to select. See xhermes.selectors.slice_2d.
        custom_selection : tuple of slices, optional
            Custom selection in the form (slice(x_start, x_end), slice(theta_start, theta_end)).
            If provided, this will override the radial_region and poloidal_region parameters.

        Returns
        -------
        xarray.Dataset
            Dataset with data selected for the specified region.
        """
        return _select_region(
            self.data, radial_region, poloidal_region, custom_selection
        )

    def unnormalise(self):
        """
        In-place modify data, converting to SI units

        Normalisation values set in load.open_hermesdataset
        in attrs['conversion']
        """

        # Un-normalise data arrays
        for key, da in self.data.items():
            da.hermes.unnormalise()

        # Un-normalise coordinates
        for coord in ["dx", "dy", "dz", "t"]:
            units_type = self.data[coord].attrs.get("units_type", "unknown")
            if (units_type == "unknown") or (units_type == "SI"):
                continue
            elif units_type == "hermes":
                # Un-normalise coordinate, modifying in place
                self.data[coord] = (
                    self.data[coord] * self.data[coord].attrs["conversion"]
                )
                self.data[coord].attrs["units_type"] = "SI"
            else:
                raise ValueError("Unrecognised units_type: " + units_type)

    def extract_1d_tokamak_geometry(self, remove_outer=False):
        """
        Process the results to generate 1D relevant geometry data:
        - Reconstruct pos, the cell position in [m] from upstream from dy
        - Calculate cross-sectional area da and volume dv

        Notes
        ----------
        - dy is technically in flux space, but in 1D
          this is the same as in regular space and in units of [m]

        Returns
        ----------
        - Dataset with the new geometry
        """
        ds = self.data.squeeze()  # Get rid of 1-length dimensions
        m = ds.metadata

        if m["geometry_extracted"]:
            raise Exception(
                "extract_1d_tokamak_geometry was called twice! Note: this is now done automatically upon loading"
            )

        # Reconstruct grid position (pos, as in position) from dy
        dy = ds.coords["dy"].values
        n = len(dy)
        pos = np.zeros(n)
        pos[0] = 0.5 * dy[0]

        for i in range(1, n):
            pos[i] = pos[i - 1] + 0.5 * dy[i - 1] + 0.5 * dy[i]

        # Set 0 to be at first cell boundary in domain
        if remove_outer is True:
            pos -= (pos[2] + pos[3]) / 2
        else:
            pos -= (pos[1] + pos[2]) / 2

        ds["pos"] = (["y"], pos)

        # Make pos the main coordinate instead of y
        ds = ds.swap_dims({"y": "pos"})
        ds.coords["pos"].attrs = ds.coords["y"].attrs

        ds["pos"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "parallel position",
            "long_name": "Parallel connection length",
        })

        # Derive and append metadata for the cross-sectional area
        # and volume. The conversions are 1 because the derivation
        # is from already-normalised parameters
        ds["da"] = ds.dx * ds.dz * ds.J / np.sqrt(ds.g_22)
        ds["da"].attrs.update({
            "conversion": 1,
            "units": "m2",
            "standard_name": "cross-sectional area",
            "long_name": "Cell parallel cross-sectional area",
        })

        ds["dv"] = ds.J * ds.dx * ds.dy * ds.dz
        ds["dv"].attrs.update({
            "conversion": 1,
            "units": "m3",
            "standard_name": "cell volume",
            "long_name": "Cell Volume",
        })

        return ds

    def extract_2d_tokamak_geometry(self):
        """
        Process the results to generate 2D relevant geometry data:

        Calculates
        ----------
        - nxg and nyg, versions of ny and nx which always include guard cells
          if they exist in the dataset, and do not include them if they don't
        - jyseps1_1g, jyseps1_2g, ..., versions of jyseps which account for guards in the
          same way as nxg and nyg
        - x_idx, y_idx: arrays of radial and poloidal indices of all cells
        - dv, dr, dthe, dl: cell volume and real space cell dimensions
        - Adds target names to the metadata accounting for single or double null

        Notes
        ----------
        - Adds copies of jyseps1_1 that are shortened to j1_1 etc.
          This is potentially annoying.
        - The reason it's useful to have arrays of coordinate indices
          is because Xarray is surprisingly awkward when it comes to
          obtaining this from the coordinates.
        - This method has a hardcoded requirement for providing the grid file.

        Returns
        ----------
        - Dataset with the new geometry
        """

        ds = self.data.squeeze()
        m = ds.metadata

        if m["geometry_extracted"]:
            raise Exception(
                "extract_2d_tokamak_geometry was called twice! Note: this is now done automatically upon loading"
            )

        if "topology" not in m:
            raise Exception(
                "2D Tokamak topology missing from metadata. Please load model with the flag geometry = 'toroidal' and provide grid"
            )

        # TODO: get rid of the below once xBOUT differentiates
        # between USN and LSN
        if "single-null" in m["topology"]:
            if ds["Rxy"][0, m["jyseps1_1"]] < ds["Rxy"][0, m["jyseps2_2"]]:
                m["topology"] = "lower-single-null"

            if ds["Rxy"][0, m["jyseps1_1"]] > ds["Rxy"][0, m["jyseps2_2"]]:
                m["topology"] = "upper-single-null"

        # Add theta index to coords so that both X and theta can be accessed index-wise
        # It is surprisingly hard to extract the index of coordinates in Xarray...
        ds.coords["theta_idx"] = (["theta"], range(len(ds.coords["theta"])))

        # Extract target names. This is done here and not in load because load is not
        # tokamak specific.
        if "single-null" in m["topology"]:
            m["targets"] = ["inner_lower", "outer_lower"]
        elif "double-null" in m["topology"]:
            m["targets"] = ["inner_lower", "outer_lower", "inner_upper", "outer_upper"]

        num_targets = len(m["targets"])

        # nyg, nxg: cell counts which are always with guard cells
        # if they exist, or not if they don't
        if m["keep_xboundaries"] == 0:
            m["nxg"] = m["nx"] - m["MXG"] * 2
            m["MXG"] = 0
        else:
            m["nxg"] = m["nx"]

        if m["keep_yboundaries"] == 0:
            m["nyg"] = m["ny"]
            m["MYG"] = 0
        else:
            m["nyg"] = m["ny"] + m["MYG"] * num_targets

        # Separatrix indices which account for guard cells in the same way as nxg, nyg
        # TODO: switch these over to xBOUT once available
        m["jyseps1_1g"] = m["jyseps1_1"] + m["MYG"]
        m["jyseps1_2g"] = m["jyseps1_2"] + m["MYG"] * (num_targets - 1)
        m["jyseps2_1g"] = m["jyseps2_1"] + m["MYG"]
        m["jyseps2_2g"] = m["jyseps2_2"] + m["MYG"] * (num_targets - 1)
        m["ny_innerg"] = m["ny_inner"] + m["MYG"] * (num_targets - 1)

        # If guard cells have been removed, the separatrix index must be shifted back.
        # This assumes that there are always 2 X guards.
        if m["MXG"] == 0:
            m["ixseps1g"] = m["ixseps1"] - 2
            m["ixseps2g"] = m["ixseps2"] - 2
        else:
            m["ixseps1g"] = m["ixseps1"]
            m["ixseps2g"] = m["ixseps2"]

        # Array of radial (x) indices and of poloidal (y) indices for each cell
        # This is useful because Xarray makes it awkward to extract indices in certain cases
        ds["x_idx"] = (
            ["x", "theta"],
            np.array([np.array(range(m["nxg"]))] * int(m["nyg"])).transpose(),
        )
        ds["y_idx"] = (
            ["x", "theta"],
            np.array([np.array(range(m["nyg"]))] * int(m["nxg"])),
        )

        # Cell volume calculation
        ds["dv"] = (
            ["x", "theta"],
            ds["dx"].data * ds["dy"].data * ds["dz"].data * ds["J"].data,
        )
        ds["dv"].attrs.update({
            "conversion": 1,
            "units": "m3",
            "standard_name": "cell volume",
            "long_name": "Cell volume",
            "source": "xHermes",
        })

        # Cell areas in real space - comes from Jacobian
        # Note: can be calculated from flux space or real space coordinates:
        # dV = (hthe/Bpol) * (R*Bpol*dr) * dy*2pi = hthe * dy * dr * 2pi * R
        ds["dr"] = (["x", "theta"], ds.dx.data / (ds.R.data * ds.Bpxy.data))
        ds["dr"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "radial cell length",
            "long_name": "Length of cell in the radial direction",
            "source": "xHermes",
        })

        ds["hthe"] = (["x", "theta"], ds["J"].data * ds["Bpxy"].data)  # h_theta
        ds["hthe"].attrs.update({
            "conversion": 1,
            "units": "m/radian",
            "standard_name": "h_theta: poloidal arc cell length per radian",
            "long_name": "h_theta: poloidal arc cell length per radian",
            "source": "xHermes",
        })

        ds["dpol"] = (
            ["x", "theta"],
            ds["dy"].data * ds["hthe"].data,
        )  # Poloidal cell length
        ds["dpol"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "Poloidal cell length",
            "long_name": "Poloidal cell length",
            "source": "xHermes",
        })

        ds["dtor"] = (
            ["x", "theta"],
            ds["dz"].data * np.sqrt(ds["g_33"].data),
        )  # Toroidal cell length
        ds["dtor"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "Toroidal cell length",
            "long_name": "Toroidal cell length",
            "source": "xHermes",
        })

        return ds

    def remove_guards(self, x=True, y=True):
        """
        Return a copy of the dataset with radial and/or poloidal guard cells removed.

        Updates `metadata` (`MXG`, `MYG`, `nxg`, `nyg`, `ixseps*g`, `jyseps*g`,
        `ny_innerg`, `keep_xboundaries`, `keep_yboundaries`) and refreshes
        `theta_idx`, `x_idx`, and `y_idx` if present. Following xHermes's
        2D geometry convention, stripped guard axes set `MXG = 0` / `MYG = 0`.

        Parameters
        ----------
        x : bool, optional
            If True (default), remove radial guard cells when present.
        y : bool, optional
            If True (default), remove poloidal (target) guard cells when present.

        Returns
        -------
        xarray.Dataset
            Dataset with the requested guard cells removed.
        """
        if not x and not y:
            raise ValueError("At least one of x or y must be True")

        ds = self.data.copy()
        raw_meta = ds.attrs.get("metadata")
        required_keys = {"MXG", "MYG", "nxg", "nyg", "ixseps1g", "ixseps2g"}
        if not isinstance(raw_meta, dict) or not required_keys.issubset(raw_meta):
            raise ValueError(
                "remove_guards requires a 2D toroidal xHermes dataset with extracted geometry metadata"
            )
        if x and "x" not in ds.dims:
            raise ValueError("Cannot remove X guards: 'x' dimension not in dataset")
        if y and "theta" not in ds.dims:
            raise ValueError("Cannot remove Y guards: 'theta' dimension not in dataset")

        m = copy.deepcopy(raw_meta)

        if x and y and m["MXG"] == 0 and m["MYG"] == 0:
            raise RuntimeError("X and Y guards already removed")
        if x and not y and m["MXG"] == 0:
            raise RuntimeError("X guards already removed")
        if y and not x and m["MYG"] == 0:
            raise RuntimeError("Y guards already removed")

        if x and m["MXG"] > 0 and ds.sizes["x"] != m["nxg"]:
            raise ValueError(
                f"Cannot remove X guards: dataset x size ({ds.sizes['x']}) "
                f"does not match metadata nxg ({m['nxg']})"
            )
        if y and m["MYG"] > 0 and ds.sizes["theta"] != m["nyg"]:
            raise ValueError(
                f"Cannot remove Y guards: dataset theta size ({ds.sizes['theta']}) "
                f"does not match metadata nyg ({m['nyg']})"
            )

        # Compute both selectors against the original un-sliced dataset so
        # selector_poloidal sees consistent metadata and array shapes.
        x_domain = selector_radial(ds, "domain") if (x and m["MXG"] > 0) else None
        y_guards = selector_poloidal(ds, "yguards") if (y and m["MYG"] > 0) else None

        if x_domain is not None:
            old_mxg = m["MXG"]
            old_nxg = m["nxg"]
            ds = ds.isel(x=x_domain)
            new_nxg = ds.sizes["x"]
            m["MXG"] = 0
            m["keep_xboundaries"] = False
            m["nxg"] = new_nxg

            def _shift_ixseps(ix):
                if ix <= old_mxg:
                    return 0
                if ix >= old_nxg - old_mxg:
                    return new_nxg
                return ix - old_mxg

            m["ixseps1g"] = _shift_ixseps(m["ixseps1g"])
            m["ixseps2g"] = _shift_ixseps(m["ixseps2g"])

        if y_guards is not None:
            y_keep = np.ones(ds.sizes["theta"], dtype=bool)
            y_keep[y_guards] = False
            ds = ds.isel(theta=np.where(y_keep)[0])
            m["MYG"] = 0
            m["keep_yboundaries"] = False
            m["nyg"] = ds.sizes["theta"]
            m["jyseps1_1g"] = m["jyseps1_1"]
            m["jyseps1_2g"] = m["jyseps1_2"]
            m["jyseps2_1g"] = m["jyseps2_1"]
            m["jyseps2_2g"] = m["jyseps2_2"]
            m["ny_innerg"] = m["ny_inner"]
            if "y_boundary_guards" in ds:
                ybg_attrs = dict(ds["y_boundary_guards"].attrs)
                ds["y_boundary_guards"] = xr.DataArray(0, attrs=ybg_attrs)

        if "theta_idx" in ds.coords and "theta" in ds.dims:
            theta_idx_attrs = dict(ds["theta_idx"].attrs)
            ds = ds.assign_coords(
                theta_idx=("theta", np.arange(ds.sizes["theta"]), theta_idx_attrs)
            )
        if "x" in ds.dims and "theta" in ds.dims:
            nx_cur = ds.sizes["x"]
            ny_cur = ds.sizes["theta"]
            if "x_idx" in ds:
                x_idx_attrs = dict(ds["x_idx"].attrs)
                ds["x_idx"] = (
                    ["x", "theta"],
                    np.broadcast_to(
                        np.arange(nx_cur)[:, None], (nx_cur, ny_cur)
                    ).copy(),
                    x_idx_attrs,
                )
            if "y_idx" in ds:
                y_idx_attrs = dict(ds["y_idx"].attrs)
                ds["y_idx"] = (
                    ["x", "theta"],
                    np.broadcast_to(
                        np.arange(ny_cur)[None, :], (nx_cur, ny_cur)
                    ).copy(),
                    y_idx_attrs,
                )

        ds.attrs = dict(ds.attrs)
        ds.attrs["metadata"] = m
        for name in list(ds.data_vars) + list(ds.coords):
            ds[name].attrs = dict(ds[name].attrs)
            ds[name].attrs["metadata"] = m

        return ds

    def check_decomposition(self, nxpe, nprocs, mxg=None, myg=None):
        """
        Check whether `nxpe` X partitions and `nprocs` total processors form a
        valid BOUT++ mesh decomposition for this dataset.

        Parameters
        ----------
        nxpe : int
            Number of X partitions.
        nprocs : int
            Total number of processors.
        mxg : int, optional
            Runtime X guard width for multi-rank checks (default: stored `MXG` or 2).
        myg : int, optional
            Runtime Y guard width for multi-rank checks (default: stored `MYG` or 2).

        Returns
        -------
        (is_valid, message) : (bool, str)
            `is_valid` is True if the decomposition is valid, False otherwise.
        """
        return _check_decomposition(self.data.metadata, nxpe, nprocs, mxg=mxg, myg=myg)

    def num_processors(self, nxpe, max_procs, verbose=False, mxg=None, myg=None):
        """
        Find all valid processor counts up to `max_procs` for a given `nxpe`.

        Parameters
        ----------
        nxpe : int
            Number of X partitions.
        max_procs : int
            Maximum number of processors to check.
        verbose : bool, optional
            If True, print the check message for each processor count.
        mxg : int, optional
            Runtime X guard width for multi-rank checks (default: stored `MXG` or 2).
        myg : int, optional
            Runtime Y guard width for multi-rank checks (default: stored `MYG` or 2).

        Returns
        -------
        valid_procs : list of int
            Valid processor counts.
        """
        return _num_processors(
            self.data.metadata,
            nxpe,
            max_procs,
            verbose=verbose,
            mxg=mxg,
            myg=myg,
        )


@register_dataarray_accessor("hermes")
class HermesDataArrayAccessor(BoutDataArrayAccessor):
    """
    Methods on Hermes-3 arrays
    """

    def __init__(self, da):
        super().__init__(da)

    def clear_guards(self):
        """
        Set guard cell values to np.nan.

        Works lazily on dask-backed arrays and handles 1D/2D/3D/4D DataArrays
        as well as integer and boolean dtypes.
        """
        ds = self.data.copy()
        has_x = self.data.metadata["MXG"] > 0 and "x" in ds.dims
        has_y = self.data.metadata["MYG"] > 0 and "theta" in ds.dims

        with xr.set_options(keep_attrs=True):
            # Clear radial guards if they exist
            if has_x:
                xguards = selector_radial(self.data, "xguards")
                x_keep = xr.DataArray(
                    ~np.isin(np.arange(ds.sizes["x"]), xguards), dims=("x",)
                )
                ds = ds.where(x_keep)

            # Clear target guards if they exist
            if has_y:
                yguards = selector_poloidal(self.data, "yguards")
                y_keep = xr.DataArray(
                    ~np.isin(np.arange(ds.sizes["theta"]), yguards), dims=("theta",)
                )
                ds = ds.where(y_keep)

        return ds

    def select_region(
        self, radial_region=None, poloidal_region=None, custom_selection=None
    ):
        """
        Select a radial/poloidal region from the dataarray

        Parameters
        ----------
        poloidal_region : str
            Poloidal region name to select. See xhermes.selectors.get_poloidal_slices.
        radial_region : str
            Radial region name to select. See xhermes.selectors.slice_2d.
        custom_selection : tuple of slices, optional
            Custom selection in the form (slice(x_start, x_end), slice(theta_start, theta_end)).
            If provided, this will override the radial_region and poloidal_region parameters.

        Returns
        -------
        xarray.DataArray
            DataArray with data selected for the specified region.
        """
        return _select_region(
            self.data, radial_region, poloidal_region, custom_selection
        )

    def unnormalise(self):
        """
        In-place modify data, converting to SI units

        Normalisation values set in load.open_hermesdataset
        in attrs['conversion']
        """
        units_type = self.data.attrs.get("units_type", "unknown")

        if units_type == "SI":
            # already un-normalised
            return
        elif ("units" in self.data.attrs) and ("conversion" in self.data.attrs):
            # Normalise using values
            self.data *= self.data.attrs["conversion"]
            self.data.attrs["units_type"] = "SI"
        return self
