import os
import re
import warnings

import numpy as np
import xarray as xr
from netCDF4 import Dataset as ncDataset
from xbout import open_boutdataset
from xbout.region import _get_topology

from xhermes.selectors import selector_2d, selector_poloidal, selector_radial
from xhermes.utils import _check_decomposition, _num_processors


def open_hermesdataset(
    datapath="./BOUT.dmp.*.nc",
    inputfilepath=None,
    chunks={},
    run_name=None,
    info=False,
    unnormalise=True,
    debug_variable_names=False,
    **kwargs,
):
    """
    Load a dataset from a set of Hermes output files

    Example:
    ```
    import xhermes
    ds = xhermes.open_hermesdataset('data/BOUT.dmp.*.nc')
    ```

    Returns
    -------

    ds : xarray.Dataset
    """

    ds = open_boutdataset(
        datapath=datapath,
        inputfilepath=inputfilepath,
        chunks=chunks,
        run_name=run_name,
        info=info,
        **kwargs,
    )

    # Record if guard cells read in or not
    if "keep_xboundaries" in kwargs:
        ds.metadata["keep_xboundaries"] = kwargs["keep_xboundaries"]
    else:
        ds.metadata["keep_xboundaries"] = True  # Default

    if "keep_yboundaries" in kwargs:
        ds.metadata["keep_yboundaries"] = kwargs["keep_yboundaries"]
    else:
        ds.metadata["keep_yboundaries"] = False  # Default

    # Normalisation
    meta = ds.attrs["metadata"]
    Cs0 = meta["Cs0"]
    Omega_ci = meta["Omega_ci"]
    rho_s0 = meta["rho_s0"]
    Nnorm = meta["Nnorm"]
    Tnorm = meta["Tnorm"]
    Bnorm = meta["Bnorm"]

    # SI values
    Mp = 1.67e-27  # Proton mass
    e = 1.602e-19  # Coulombs

    re_gxx = re.compile(r"g\d\d")
    re_g_xx = re.compile(r"g_\d\d")
    re_dx = re.compile(r"d[xyz]")

    for varname in list(ds.data_vars) + list(ds.coords):
        da = ds[varname]
        if len(da.dims) == 4:  # Time-evolving field
            da.attrs["units_type"] = "hermes"

            # Check if data already has units and conversion attributes
            if ("units" in da.attrs) and ("conversion" in da.attrs):
                if debug_variable_names is True:
                    print(varname + " already annotated")
                continue  # No need to add attributes

            # Mark as Hermes-normalised data
            da.attrs["units_type"] = "hermes"

            if varname[:2] == "NV":
                # Momentum
                da.attrs.update({
                    "units": "kg m / s",
                    "conversion": Mp * Nnorm * Cs0,
                    "standard_name": "momentum",
                    "long_name": varname[2:] + " parallel momentum",
                })
            elif varname[0] == "N":
                # Density
                da.attrs.update({
                    "units": "m^-3",
                    "conversion": Nnorm,
                    "standard_name": "density",
                    "long_name": varname[1:] + " number density",
                })

            elif varname[0] == "T":
                # Temperature
                da.attrs.update({
                    "units": "eV",
                    "conversion": Tnorm,
                    "standard_name": "temperature",
                    "long_name": varname[1:] + " temperature",
                })

            elif varname[0] == "V":
                # Velocity
                da.attrs.update({
                    "units": "m / s",
                    "conversion": Cs0,
                    "standard_name": "velocity",
                    "long_name": varname[1:] + " parallel velocity",
                })

            elif varname[0] == "P":
                # Pressure
                da.attrs.update({
                    "units": "Pa",
                    "conversion": e * Tnorm * Nnorm,
                    "standard_name": "pressure",
                    "long_name": varname[1:] + " pressure",
                })
            elif varname == "phi":
                # Potential
                da.attrs.update({
                    "units": "V",
                    "conversion": Tnorm,
                    "standard_name": "potential",
                    "long_name": "Plasma potential",
                })
            else:
                # Don't know what this is
                da.attrs["units_type"] = "unknown"

        if ds.geometry == "fci":
            if re_gxx.match(varname):
                da.attrs.update({
                    "units_type": "SI",
                    "units": "1/m²",
                    "conversion": rho_s0**-2,
                    "standard_name": varname,
                    "long_name": f"{varname} term in the metric tensor",
                })
            elif re_g_xx.matches(varname):
                da.attrs.update({
                    "units_type": "SI",
                    "units": "m²",
                    "conversion": rho_s0**2,
                    "standard_name": varname,
                    "long_name": f"{varname} term in the metric tensor",
                })
            elif re_dx.matches(varname):
                da.attrs.update({
                    "units_type": "SI",
                    "units": "1",
                    "conversion": 1,
                    "standard_name": varname,
                    "long_name": f"{varname} metric coefficient",
                })
            elif varname == "J":
                da.attrs.update({
                    "units_type": "SI",
                    "units": "m³",
                    "conversion": rho_s0**3,
                    "standard_name": "Jacobian",
                    "long_name": "Jacobian to translate from flux to cylindrical coordinates in real space",
                })
        else:
            # Coordinates
            if varname == "dy":
                # Poloidal cell angular width
                da.attrs.update({
                    "units": "radian",
                    "conversion": 1,
                    "standard_name": "poloidal cell angular width",
                    "long_name": "Poloidal cell angular width",
                })
            elif varname == "dx":
                # Radial cell width
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "Wb",
                    "conversion": rho_s0**2 * Bnorm,
                    "standard_name": "radial cell width",
                    "long_name": "Radial cell width in flux space",
                })
            elif varname == "dz":
                # Radial cell width
                da.attrs.update({
                    "units_type": "SI",
                    "units": "radian",
                    "conversion": 1,
                    "standard_name": "toroidal cell angular width",
                    "long_name": "Poloidal cell angular width",
                })
            elif varname == "J":
                # Jacobian
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m/radian T",
                    "conversion": rho_s0 / Bnorm,
                    "standard_name": "Jacobian",
                    "long_name": "Jacobian to translate from flux to cylindrical coordinates in real space",
                })
            elif varname == "g11":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "T2 m2",
                    "conversion": (Bnorm * rho_s0) ** 2,
                    "standard_name": "g11",
                    "long_name": "g11 term in the metric tensor",
                })
            elif varname == "g22":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m-2",
                    "conversion": 1 / (rho_s0) ** 2,
                    "standard_name": "g22",
                    "long_name": "g22 term in the metric tensor",
                })
            elif varname == "g33":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m-2",
                    "conversion": 1 / (rho_s0) ** 2,
                    "standard_name": "g33",
                    "long_name": "g33 term in the metric tensor",
                })
            elif varname == "g12":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "T",
                    "conversion": Bnorm,
                    "standard_name": "g12",
                    "long_name": "g12 term in the metric tensor",
                })
            elif varname == "g13":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "T",
                    "conversion": Bnorm,
                    "standard_name": "g13",
                    "long_name": "g13 term in the metric tensor",
                })
            elif varname == "g23":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m-2",
                    "conversion": 1 / (rho_s0) ** 2,
                    "standard_name": "g23",
                    "long_name": "g23 term in the metric tensor",
                })
            elif varname == "g_11":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "T-2m-2",
                    "conversion": 1 / (Bnorm * rho_s0) ** 2,
                    "standard_name": "g_11",
                    "long_name": "g_11 term in the metric tensor",
                })
            elif varname == "g_22":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m2",
                    "conversion": (rho_s0) ** 2,
                    "standard_name": "g_22",
                    "long_name": "g_22 term in the metric tensor",
                })
            elif varname == "g_33":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m2",
                    "conversion": (rho_s0) ** 2,
                    "standard_name": "g_33",
                    "long_name": "g_33 term in the metric tensor",
                })
            elif varname == "g_12":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "T-1",
                    "conversion": 1 / Bnorm,
                    "standard_name": "g_12",
                    "long_name": "g_12 term in the metric tensor",
                })
            elif varname == "g_13":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "T-1",
                    "conversion": 1 / Bnorm,
                    "standard_name": "g_13",
                    "long_name": "g_13 term in the metric tensor",
                })
            elif varname == "g_23":
                # Metric tensor term
                da.attrs.update({
                    "units_type": "hermes",
                    "units": "m2",
                    "conversion": (rho_s0) ** 2,
                    "standard_name": "g_23",
                    "long_name": "g_23 term in the metric tensor",
                })
        if varname == "t" or varname == "t_array":
            # Time
            da.attrs.update({
                "units_type": "hermes",
                "units": "s",
                "conversion": 1 / Omega_ci,
                "standard_name": "time",
                "long_name": "Time",
            })

    if unnormalise:
        ds.hermes.unnormalise()

    # Identify species before processing components that depend on ion_species.
    meta["species"] = [
        x.split("P")[1] for x in ds.data_vars if x.startswith("P") and len(x) < 4
    ]
    meta["charged_species"] = [x for x in meta["species"] if "e" in x or "+" in x]
    meta["ion_species"] = [x for x in meta["species"] if "+" in x]
    meta["neutral_species"] = list(
        set(meta["species"]).difference(set(meta["charged_species"]))
    )

    if ds.attrs["options"] is not None:
        # Process options
        options = ds.attrs["options"]

        # List of components
        component_list = [
            c.strip() for c in options["hermes"]["components"].strip(" ()\t").split(",")
        ]

        # Turn into a dictionary
        components = {}
        for component in component_list:
            if component in options:
                c_opts = options[component]
                if "type" in c_opts:
                    c_type = c_opts["type"]
                else:
                    c_type = component  # Type is the name of the component
            else:
                c_opts = None
                c_type = component
            components[component] = {"type": c_type, "options": c_opts}
        ds.attrs["components"] = components

        # Prepare dictionary mapping recycling species pairs
        if "recycling" in ds.attrs["components"]:
            meta["recycling_pairs"] = dict()
            for ion in meta["ion_species"]:
                if "recycle_as" in ds.options[ion].keys():
                    meta["recycling_pairs"][ion] = ds.options[ion]["recycle_as"]
                else:
                    print(f"No recycling partner found for {ion}")

    # Identify dimensions
    dims = list(ds.squeeze().dims)
    if "t" in dims:
        dims.remove("t")
    num_dims = len(dims)
    meta["dimensions"] = num_dims

    # Add geometry related metadata
    meta["geometry_extracted"] = False
    if num_dims == 1:
        ds = ds.hermes.extract_1d_tokamak_geometry()
        meta["geometry_extracted"] = True
    elif ds.attrs.get("geometry") == "toroidal":
        # Right now everything in the 2D function applies to 3D as well
        ds = ds.hermes.extract_2d_tokamak_geometry()
        meta["geometry_extracted"] = True

    # Put back into dataset
    ds.attrs["metadata"] = meta

    return ds


def open(
    path,
    **kwargs,
):
    """
    Open a data directory containing Hermes output files.

    Example:
    ```
    import xhermes
    ds = xhermes.open('data')
    ```
    where 'data' is a directory.

    Can also load a grid file containing geometry information:

    Example:
    ```
    bd = xhermes.open(".", geometry="toroidal", gridfilepath="../tokamak.nc")
    ```

    Parameters
    ----------

    path : string
        A directory containing BOUT.dmp.* files and a BOUT.settings file

    All other parameters are passed through to `open_hermesdataset`

    Returns
    -------

    ds : xarray.Dataset
    """
    return open_hermesdataset(
        datapath=os.path.join(path, "BOUT.dmp.*.nc"),
        inputfilepath=os.path.join(path, "BOUT.settings"),
        **kwargs,
    )


def open_grid(
    gridfilepath,
    keep_xboundaries=True,
    keep_yboundaries=True,
    mxg=2,
):
    """
    Open a Hypnotoad grid file as an xarray Dataset with xHermes 2D tokamak
    geometry and metadata.

    The returned Dataset uses the same dimension names (`x`, `theta`),
    coordinates (`R`, `Z`, `psi_poloidal`, `theta_idx`), derived geometry
    variables (`dr`, `dpol`, `hthe`, `dtor`, `dv`), and `.hermes` accessor
    as datasets returned by `open_hermesdataset(..., geometry="toroidal")`.
    Following xHermes's 2D geometry convention, stripping guard cells sets
    `MXG = 0` / `MYG = 0` in `metadata`.

    Parameters
    ----------
    gridfilepath : str or path-like
        Path to the Hypnotoad grid NetCDF file.
    keep_xboundaries : bool, optional
        If True (default), keep radial guard cells. If False, drop them.
    keep_yboundaries : bool, optional
        If True (default), keep poloidal (target) guard cells when present in
        the grid file. If False, drop them.
    mxg : int, optional
        Number of radial guard cells stored in the grid file (default 2).

    Returns
    -------
    ds : xarray.Dataset
        Grid dataset with xHermes geometry metadata and `.hermes` accessor.
    """
    if isinstance(mxg, bool) or not isinstance(mxg, (int, np.integer)) or mxg < 0:
        raise ValueError(f"mxg must be a non-negative integer, got {mxg!r}")
    mxg = int(mxg)

    # CF encoding attrs handled by netCDF4 on read; keeping them in attrs breaks to_netcdf()
    cf_encoding_attrs = {"_FillValue", "scale_factor", "add_offset", "missing_value"}

    with ncDataset(gridfilepath, "r") as nc:
        data_vars = {}
        for name, var in nc.variables.items():
            val = var[:]
            if isinstance(val, np.ma.MaskedArray):
                if np.issubdtype(val.dtype, np.floating):
                    val = np.ma.filled(val, np.nan)
                else:
                    val = np.asarray(val)
            var_attrs = {
                k: var.getncattr(k) for k in var.ncattrs() if k not in cf_encoding_attrs
            }
            data_vars[name] = (var.dimensions, val, var_attrs)
        global_attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
    ds = xr.Dataset(data_vars, attrs=global_attrs)

    # Squeeze trivial toroidal dimension if present (e.g. grid source arrays)
    if "z" in ds.dims and ds.sizes["z"] == 1:
        ds = ds.squeeze("z", drop=True)

    # Older Hypnotoad grids store closed_wall_R/Z along a dimension named "t"
    if "t" in ds.dims:
        wall_dim = "closed_wall" if "closed_wall" not in ds.dims else "wall_points"
        ds = ds.rename_dims({"t": wall_dim})

    # Avoid collision between a 2D poloidal angle variable "theta" and the "theta" dim
    if "theta" in ds.variables and ds["theta"].dims != ("theta",):
        angle_name = (
            "poloidal_angle" if "poloidal_angle" not in ds.variables else "theta_2d"
        )
        ds = ds.rename_vars({"theta": angle_name})

    if "y" in ds.dims:
        ds = ds.rename_dims({"y": "theta"})

    # Align coordinate names with xBOUT / open_hermesdataset toroidal geometry.
    # Rename colliding 1D equilibrium dimensions ("R", "Z") before rename_vars.
    dim_rename = {}
    if "Rxy" in ds and "R" in ds.dims:
        dim_rename["R"] = "R_orig"
    if "Zxy" in ds and "Z" in ds.dims:
        dim_rename["Z"] = "Z_orig"
    if dim_rename:
        ds = ds.rename_dims(dim_rename)

    rename_map = {}
    if "Rxy" in ds:
        if "R" in ds and ds["R"].dims != ("x", "theta"):
            rename_map["R"] = "R_orig"
        if "R" not in ds or "R" in rename_map:
            rename_map["Rxy"] = "R"
    if "Zxy" in ds:
        if "Z" in ds and ds["Z"].dims != ("x", "theta"):
            rename_map["Z"] = "Z_orig"
        if "Z" not in ds or "Z" in rename_map:
            rename_map["Zxy"] = "Z"
    if "psixy" in ds and "psi_poloidal" not in ds:
        rename_map["psixy"] = "psi_poloidal"
    if "Rxy_corners" in ds and "Rxy_lower_left_corners" not in ds:
        rename_map["Rxy_corners"] = "Rxy_lower_left_corners"
    if "Zxy_corners" in ds and "Zxy_lower_left_corners" not in ds:
        rename_map["Zxy_corners"] = "Zxy_lower_left_corners"
    if rename_map:
        ds = ds.rename_vars(rename_map)

    coord_candidates = [
        "R",
        "Z",
        "psi_poloidal",
        "Rxy_lower_left_corners",
        "Rxy_lower_right_corners",
        "Rxy_upper_left_corners",
        "Rxy_upper_right_corners",
        "Zxy_lower_left_corners",
        "Zxy_lower_right_corners",
        "Zxy_upper_left_corners",
        "Zxy_upper_right_corners",
    ]
    coords_to_set = [name for name in coord_candidates if name in ds]
    if coords_to_set:
        ds = ds.set_coords(coords_to_set)
    if "psi_poloidal" in ds:
        ds["psi_poloidal"].attrs.setdefault("units", "Wb")

    if 2 * mxg >= ds.sizes["x"]:
        raise ValueError(f"mxg={mxg} is too large for grid with x size {ds.sizes['x']}")

    # Build metadata matching open_hermesdataset / extract_2d_tokamak_geometry
    m = {}
    for param in [
        "ixseps1",
        "ixseps2",
        "jyseps1_1",
        "jyseps2_1",
        "jyseps1_2",
        "jyseps2_2",
        "nx",
        "ny",
        "ny_inner",
    ]:
        m[param] = int(ds[param].item())

    m["MXG"] = mxg
    m["nxg"] = ds.sizes["x"]
    m["nyg"] = ds.sizes["theta"]

    ds.attrs["metadata"] = m
    m["topology"] = _get_topology(ds)

    if "single-null" in m["topology"]:
        m["targets"] = ["inner_lower", "outer_lower"]
    elif "double-null" in m["topology"]:
        m["targets"] = ["inner_lower", "outer_lower", "inner_upper", "outer_upper"]
    else:
        raise ValueError(f"Currently unsupported topology: {m['topology']}")

    num_targets = len(m["targets"])
    if "y_boundary_guards" in ds:
        m["MYG"] = int(ds["y_boundary_guards"].item())
    else:
        extra_y = m["nyg"] - m["ny"]
        if extra_y >= 0 and extra_y % num_targets == 0:
            m["MYG"] = extra_y // num_targets
        else:
            raise ValueError(
                f"Cannot infer MYG from nyg={m['nyg']}, ny={m['ny']}, num_targets={num_targets}"
            )

    expected_nyg = m["ny"] + m["MYG"] * num_targets
    if m["nyg"] != expected_nyg:
        raise ValueError(
            f"Grid theta size ({m['nyg']}) does not match ny + MYG * num_targets "
            f"({m['ny']} + {m['MYG']} * {num_targets} = {expected_nyg})"
        )

    if "single-null" in m["topology"]:
        r_j1 = float(ds["R"].isel(x=0, theta=m["jyseps1_1"] + m["MYG"]))
        r_j2 = float(ds["R"].isel(x=0, theta=m["jyseps2_2"] + m["MYG"]))
        if r_j1 < r_j2:
            m["topology"] = "lower-single-null"
        elif r_j1 > r_j2:
            m["topology"] = "upper-single-null"
        else:
            raise ValueError("Could not distinguish lower- vs upper-single-null grid")

    m["keep_xboundaries"] = m["MXG"] > 0
    m["keep_yboundaries"] = m["MYG"] > 0

    m["jyseps1_1g"] = m["jyseps1_1"] + m["MYG"]
    m["jyseps1_2g"] = m["jyseps1_2"] + m["MYG"] * (num_targets - 1)
    m["jyseps2_1g"] = m["jyseps2_1"] + m["MYG"]
    m["jyseps2_2g"] = m["jyseps2_2"] + m["MYG"] * (num_targets - 1)
    m["ny_innerg"] = m["ny_inner"] + m["MYG"] * (num_targets - 1)

    m["ixseps1g"] = m["ixseps1"]
    m["ixseps2g"] = m["ixseps2"]

    m["bout_xdim"] = "x"
    m["bout_ydim"] = "theta"
    m["dimensions"] = 2
    m["geometry_extracted"] = True

    # Index coordinates and arrays matching extract_2d_tokamak_geometry
    ds = ds.assign_coords(theta_idx=("theta", np.arange(m["nyg"])))
    ds["x_idx"] = (
        ["x", "theta"],
        np.broadcast_to(np.arange(m["nxg"])[:, None], (m["nxg"], m["nyg"])).copy(),
    )
    ds["y_idx"] = (
        ["x", "theta"],
        np.broadcast_to(np.arange(m["nyg"])[None, :], (m["nxg"], m["nyg"])).copy(),
    )

    # Derived 2D geometry fields using xarray arithmetic (matching extract_2d_tokamak_geometry)
    dz = ds["dz"] if "dz" in ds else 2 * np.pi
    if "dx" in ds and "R" in ds and "Bpxy" in ds:
        ds["dr"] = ds["dx"] / (ds["R"] * ds["Bpxy"])
        ds["dr"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "radial cell length",
            "long_name": "Length of cell in the radial direction",
            "source": "xHermes",
        })

    if "hthe" not in ds and "J" in ds and "Bpxy" in ds:
        ds["hthe"] = ds["J"] * ds["Bpxy"]
    if "hthe" in ds:
        ds["hthe"].attrs.setdefault("conversion", 1)
        ds["hthe"].attrs.setdefault("units", "m/radian")
        ds["hthe"].attrs.setdefault(
            "standard_name", "h_theta: poloidal arc cell length per radian"
        )
        ds["hthe"].attrs.setdefault(
            "long_name", "h_theta: poloidal arc cell length per radian"
        )
        ds["hthe"].attrs.setdefault("source", "xHermes")

    if "dy" in ds and "hthe" in ds:
        ds["dpol"] = ds["dy"] * ds["hthe"]
        ds["dpol"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "Poloidal cell length",
            "long_name": "Poloidal cell length",
            "source": "xHermes",
        })

    if "g_33" in ds:
        ds["dtor"] = dz * np.sqrt(ds["g_33"])
        ds["dtor"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "Toroidal cell length",
            "long_name": "Toroidal cell length",
            "source": "xHermes",
        })

    if "dv" not in ds and "dx" in ds and "dy" in ds and "J" in ds:
        ds["dv"] = ds["dx"] * ds["dy"] * dz * ds["J"]
        ds["dv"].attrs.update({
            "conversion": 1,
            "units": "m3",
            "standard_name": "cell volume",
            "long_name": "Cell volume",
            "source": "xHermes",
        })

    # Propagate metadata and geometry attrs onto the Dataset and all variables
    ds.attrs["metadata"] = m
    ds.attrs["geometry"] = "toroidal"
    for name in list(ds.data_vars) + list(ds.coords):
        ds[name].attrs["metadata"] = m
        ds[name].attrs["geometry"] = "toroidal"

    remove_x = (not keep_xboundaries) and m["MXG"] > 0
    remove_y = (not keep_yboundaries) and m["MYG"] > 0
    if remove_x or remove_y:
        ds = ds.hermes.remove_guards(x=remove_x, y=remove_y)

    return ds


class HypnotoadGrid:
    def __init__(self, gridfilepath):
        """
        Load a Hypnotoad grid file.

        .. deprecated::
            Use :func:`xhermes.open_grid` instead, which returns an xarray Dataset.

        Parameters
        ----------
        gridfilepath : str
            Path to the Hypnotoad grid file (netCDF)
        """
        warnings.warn(
            "HypnotoadGrid is deprecated and will be removed in a future release. "
            "Use xhermes.open_grid() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        self._data = dict()
        with ncDataset(gridfilepath, "r") as ds:
            for name, var in ds.variables.items():
                self._data[name] = var[:]

        # Reproduce xBOUT variable name changes
        if "Rxy_corners" in self._data:
            self._data["Rxy_lower_left_corners"] = self._data.pop("Rxy_corners")
            self._data["Zxy_lower_left_corners"] = self._data.pop("Zxy_corners")

        # Add metadata for compatibility with Hermes-3 result dataset tools
        self._add_metadata()

    def keys(self):
        return self._data.keys()

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __getattr__(self, key):
        # Only allow attribute-style access for real variables
        if key in self._data:
            return self._data[key]
        raise AttributeError(f"'HypnotoadGrid' has no attribute '{key}'")

    def __repr__(self):
        return f"HypnotoadGrid({list(self._data.keys())})"

    def copy(self):
        new = object.__new__(HypnotoadGrid)  # Bypass __init__
        new._data = {}

        for key, item in self._data.items():
            # No need to copy strings, ints, floats
            if isinstance(item, (str, int, float)):
                new._data[key] = item

            # Dicts, arrays, etc need copying
            else:
                new._data[key] = item.copy()

        new.metadata = self.metadata.copy()

        return new

    def _add_metadata(self):
        """
        Adds key topology metadata to itself in order to add compatibility
        to several tools meant for Hermes-3 result datasets which have
        the ds.metadata attribute.
        """

        m = {}
        for param in [
            "ixseps1",
            "ixseps2",
            "jyseps1_1",
            "jyseps2_1",
            "jyseps1_2",
            "jyseps2_2",
            "nx",
            "ny",
            "ny_inner",
        ]:
            m[param] = int(self[param].data)

        m["MYG"] = int(self.y_boundary_guards)
        m["MXG"] = 2  # Hypnotoad grids always have X guards (?)

        # Put m back into the object temporarily to use xBOUT's topology detection
        self.metadata = m

        m["topology"] = _get_topology(self)

        # TODO: get rid of the below once xBOUT differentiates
        # between USN and LSN
        if "single-null" in m["topology"]:
            if self["Rxy"][0, m["jyseps1_1"]] < self["Rxy"][0, m["jyseps2_2"]]:
                m["topology"] = "lower-single-null"

            if self["Rxy"][0, m["jyseps1_1"]] > self["Rxy"][0, m["jyseps2_2"]]:
                m["topology"] = "upper-single-null"

        # Continue adding metadata to "m" which will be put back in later
        if "single-null" in m["topology"]:
            m["targets"] = ["inner_lower", "outer_lower"]
        elif "double-null" in m["topology"]:
            m["targets"] = ["inner_lower", "outer_lower", "inner_upper", "outer_upper"]
        else:
            raise ValueError("Currently unsupported topology")

        num_targets = len(m["targets"])

        # Now calculate versions of nx, ny which BOTH always include guard
        # cells if they are present, or don't if they do not
        m["nxg"] = m["nx"]

        if ["MYG"] == 0:
            m["nyg"] = m["ny"]  # Already doesn't include guard cells
        else:
            m["nyg"] = m["ny"] + m["MYG"] * num_targets  # ny taking guards into account

        # Calculate versions of region boundaries which always refer to the same
        # locations in the grid, regardless of whether guard cells are present
        # TODO: switch these over to xBOUT once available
        m["jyseps1_1g"] = m["jyseps1_1"] + m["MYG"]
        m["jyseps1_2g"] = m["jyseps1_2"] + m["MYG"] * (num_targets - 1)
        m["jyseps2_1g"] = m["jyseps2_1"] + m["MYG"]
        m["jyseps2_2g"] = m["jyseps2_2"] + m["MYG"] * (num_targets - 1)
        m["ny_innerg"] = m["ny_inner"] + m["MYG"] * (num_targets - 1)

        # X guards are always present in a Hypnotoad grid.
        # They can be removed only with HypnotoadGrid.remove_guards(),
        # where ixseps1g and ixseps2g are recalculated.
        m["ixseps1g"] = m["ixseps1"]
        m["ixseps2g"] = m["ixseps2"]

        # Put metadata into the object once again with the extra entries
        self.metadata = m

    def _select_region(
        self, radial_region=None, poloidal_region=None, custom_selection=None
    ):
        """
        Select a radial/poloidal region from the a Dataset or DataArray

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
        xarray.Dataset or xarray.DataArray
            Dataset with data selected for the specified region.
        """
        if custom_selection is not None:
            selection = custom_selection
        else:
            selection = selector_2d(self.data, radial_region, poloidal_region)

        return self.data.isel(x=selection[0], theta=selection[1])

    def remove_guards(self):
        """
        Removes radial and poloidal guard cells from Hypnotoad grid.
        Also sets MXG, MYG and y_boundary_guards metadata to zero.
        Will raise exception if MXG or MYG are already zero.

        Returns
        -------
        new : HypnotoadGrid
            New HypnotoadGrid object with guard cells removed
        """
        new = self.copy()
        m = self.metadata

        if m["MXG"] == 0 and m["MYG"] == 0:
            raise RuntimeError("X and Y guards already removed")

        selector_xdomain = selector_radial(self, "domain")

        for key in new.keys():
            item = new[key]

            if isinstance(item, np.ma.core.MaskedArray):
                if item.shape != ():
                    # If 2D array, remove radial and poloidal guards
                    if len(item.shape) == 2:
                        if m["MXG"] != 0:
                            item = item[selector_xdomain, :]

                        if m["MYG"] != 0:
                            selector_yguards = selector_poloidal(self, "yguards")
                            item = np.delete(item, selector_yguards, axis=1)

                    # If 1D array matching radial size, remove radial guards
                    if m["MXG"] != 0:
                        if len(item.shape) == 1 and item.shape[0] == new["nx"]:
                            item = item[slice(2, -2)]

                    # If 1D array matching poloidal size, remove poloidal guards
                    if m["MYG"] != 0:
                        selector_yguards = selector_poloidal(self, "yguards")
                        if len(item.shape) == 1 and item.shape[0] == new["ny"]:
                            item = np.delete(item, selector_yguards, axis=0)

                    new[key] = item

        new.metadata["y_boundary_guards"] = 0
        new["y_boundary_guards"] = 0

        # Recalculate metadata now that guard cells are removed
        new._add_metadata()

        # _add_metadata has to assume MXG=2 as Hypnotoad doesn't allow no guard cells.
        # We have to override it back to 0.
        new.metadata["MXG"] = 0
        new.metadata["MYG"] = 0
        new.metadata["ixseps1g"] = new.metadata["ixseps1"] - 2
        new.metadata["ixseps2g"] = new.metadata["ixseps2"] - 2
        new.metadata["nxg"] = new.metadata["nx"] - 4

        return new

    def num_processors(self, nxpe, max_procs, verbose=False, mxg=None, myg=None):
        """
        Finds all valid processor counts for a given number of X partitions (nxpe)
        up to a maximum number of processors (max_procs) using the function
        HypnotoadGrid.check_decomposition.

        Parameters
        ----------
        nxpe : int
            Number of X partitions
        max_procs : int
            Maximum number of processors to check
        verbose : bool
            If True, prints out valid processor counts found
        mxg : int, optional
            Runtime X guard width for multi-rank checks (default: stored `MXG` or 2)
        myg : int, optional
            Runtime Y guard width for multi-rank checks (default: stored `MYG` or 2)

        Returns
        -------
        valid_procs : list of int
            List of valid processor counts
        """
        return _num_processors(
            self.metadata, nxpe, max_procs, verbose=verbose, mxg=mxg, myg=myg
        )

    def check_decomposition(self, nxpe, nprocs, mxg=None, myg=None):
        """
        Checks if a given number of processors will work with the grid given
        a number of X partitions (nxpe).

        Parameters
        ----------
        nxpe : int
            Number of X partitions
        nprocs : int
            Total number of processors
        mxg : int, optional
            Runtime X guard width for multi-rank checks (default: stored `MXG` or 2)
        myg : int, optional
            Runtime Y guard width for multi-rank checks (default: stored `MYG` or 2)

        Returns
        -------
        (is_valid, message) : (bool, str)
            is_valid : bool
                True if the decomposition is valid, False otherwise
            message : str
                Reason why the decomposition is invalid, or "Valid decomposition"

        Adapted from https://github.com/boutproject/ips-bout/blob/main/ipsbout/bout_worker.py#L89
        """
        return _check_decomposition(self.metadata, nxpe, nprocs, mxg=mxg, myg=myg)
