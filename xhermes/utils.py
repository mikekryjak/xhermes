import xarray


def guard_replace_1d(da):
    """
    Replace the inner guard cells with the values of their respective
    cell edges, i.e. the values at the model inlet and at the target.
    This is done by interpolating the value between the two neighbouring
    cell centres. Checks for presence of guard cells if passed a DataArray.

    Cell order at target:
    ... | last | guard | second guard (unused)
                ^target
        |  -3  |  -2   |      -1

    Parameters
    ----------
    - da: Numpy array or Xarray DataArray with guard cells

    Returns
    ----------
    - Numpy array with guard replacement

    """

    da = da.copy()

    if isinstance(da, xarray.core.dataarray.DataArray):
        if da.metadata["keep_yboundaries"] is False:
            raise ValueError("Cannot guard replace if y-boundaries are not kept")

        if da.name in da.coords:
            raise ValueError(
                "Cannot guard replace DataArray if it is a coordinate, try passing da.values() instead"
            )

        da[{"pos": -2}] = (da[{"pos": -2}] + da[{"pos": -3}]) / 2
        da[{"pos": 1}] = (da[{"pos": 1}] + da[{"pos": 2}]) / 2

        da = da.isel(pos=slice(1, -1))

    else:
        da[-2] = (da[-2] + da[-3]) / 2
        da[1] = (da[1] + da[2]) / 2
        da = da[1:-1]

    return da


def _check_decomposition(metadata, nxpe, nprocs):
    """
    Check if a given processor count and X partition count form a valid
    BOUT++ mesh decomposition for the grid described by `metadata`.

    Parameters
    ----------
    metadata : dict
        Dataset or grid metadata containing `nx`, `ny`, `MXG`, `MYG`,
        `jyseps*`, and `ny_inner`.
    nxpe : int
        Number of X partitions.
    nprocs : int
        Total number of processors.

    Returns
    -------
    (is_valid, message) : (bool, str)
        `is_valid` is True if the decomposition is valid, False otherwise.

    Adapted from https://github.com/boutproject/ips-bout/blob/main/ipsbout/bout_worker.py#L89
    """
    m = metadata
    nx = m["nx"]
    ny = m["ny"]
    MXG = m["MXG"]
    MYG = m["MYG"]
    jyseps1_1 = m["jyseps1_1"]
    jyseps2_1 = m["jyseps2_1"]
    jyseps1_2 = m["jyseps1_2"]
    jyseps2_2 = m["jyseps2_2"]
    ny_inner = m["ny_inner"]

    # Use nxg when present so this still works after guard removal (MXG == 0).
    nxg = m.get("nxg", nx)
    MX = nxg - 2 * MXG  # Number of domain points in X

    # Check inputs.
    # This follows BOUT++ BoutMesh
    # https://github.com/boutproject/BOUT-dev/blob/master/src/mesh/impls/bout/boutmesh.cxx#L115
    if jyseps1_1 < -1:
        jyseps1_1 = -1
    if jyseps2_1 < jyseps1_1:
        jyseps2_1 = jyseps1_1 + 1
    if jyseps1_2 < jyseps2_1:
        jyseps1_2 = jyseps2_1
    if jyseps2_2 >= ny:
        jyseps2_2 = ny - 1
    if jyseps2_2 < jyseps1_2:
        jyseps2_2 = jyseps1_2

    if nprocs % nxpe != 0:
        return (
            False,
            f"X partition count (NXPE={nxpe}) must be a factor of number of cores (nprocs={nprocs})",
        )
    if MX % nxpe != 0:
        return (
            False,
            f"X domain cell count (nx - 2*MXG={MX}) must divide equally among number of X partitions (NXPE={nxpe})",
        )
    nype = nprocs // nxpe
    if ny % nype != 0:
        return (
            False,
            f"Y domain cell count (ny={ny}) must divide equally among Y partitions (NYPE={nype})",
        )  # Y mesh must divide equally among NYPE processors
    num_local_y_points = ny // nype  # Number of points in Y on each processor

    # These checks are from
    # https://github.com/boutproject/BOUT-dev/blob/master/src/mesh/impls/bout/boutmesh.cxx#L165
    if num_local_y_points < MYG and nype != 1:
        return (
            False,
            f"Y cells per core ({num_local_y_points}) must be at least the number of Y guards (MYG={MYG}) when more than one Y partition used (NYPE={nype})> 1",
        )
    if (jyseps1_1 + 1) % num_local_y_points != 0:
        return (
            False,
            f"Inner or inner lower target region poloidal cell count ({jyseps1_1 + 1}) must fit an integer number of cells on each processor ({num_local_y_points})",
        )
    if jyseps2_1 != jyseps1_2:
        # Double null
        if (jyseps2_1 - jyseps1_1) % num_local_y_points != 0:
            return (
                False,
                f"Inner SOL region poloidal cell count ({jyseps2_1 - jyseps1_1}) must fit an integer number of cells on each processor ({num_local_y_points})",
            )
        if (jyseps2_2 - jyseps1_2) % num_local_y_points != 0:
            return (
                False,
                f"Outer SOL region poloidal cell count ({jyseps2_2 - jyseps1_2}) must fit an integer number of cells on each processor ({num_local_y_points})",
            )
        if (ny_inner - jyseps2_1 - 1) % num_local_y_points != 0:
            return (
                False,
                f"Inner upper target region poloidal cell count ({ny_inner - jyseps2_1 - 1}) must fit an integer number of cells on each processor ({num_local_y_points})",
            )
        if (jyseps1_2 - ny_inner + 1) % num_local_y_points != 0:
            return (
                False,
                f"Outer upper target region poloidal cell count ({jyseps1_2 - ny_inner + 1}) must fit an integer number of cells on each processor ({num_local_y_points})",
            )
    else:
        # Single null
        if (jyseps2_2 - jyseps1_1) % num_local_y_points != 0:
            return (
                False,
                f"SOL region poloidal cell count ({jyseps2_2 - jyseps1_1}) must fit an integer number of cells on each processor ({num_local_y_points})",
            )
    if (ny - jyseps2_2 - 1) % num_local_y_points != 0:
        return (
            False,
            f"Outer or outer lower divertor region poloidal cell count ({ny - jyseps2_2 - 1}) must fit an integer number of cells on each processor ({num_local_y_points})",
        )
    return (True, "Valid decomposition")


def _num_processors(metadata, nxpe, max_procs, verbose=False):
    """
    Find all valid processor counts up to `max_procs` for a given `nxpe`.
    """
    valid_procs = []
    for i in range(1, max_procs + 1):
        result = _check_decomposition(metadata, nxpe, i)
        if verbose:
            print(f"Checking {i} cores:   {result[1]}")
        if result[0]:
            valid_procs.append(i)
    return valid_procs
