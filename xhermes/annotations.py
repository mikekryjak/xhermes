from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any

from netCDF4 import Dataset as ncDataset
import numpy as np

from .selectors import selector_mask, selector_poloidal, selector_radial

if TYPE_CHECKING:
    from .load import HypnotoadGrid

DEFAULT_PREFIX = "region_"
ANNOTATION_ATTR = "grid_annotation"
ANNOTATION_VOL_ATTR = "grid_annotation_vol"

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_COMMON_PRESET_HEAD = (
    ("core", "core", "core", "Core bulk region"),
    ("sol", "sol", "sol", "SOL bulk region"),
    ("pfr", "pfr", "pfr", "PFR bulk region"),
    ("core_boundary", "boundary_xlow", "core", "Innermost core domain cells"),
    ("sol_boundary", "boundary_xup", "sol", "Outermost SOL domain cells"),
    ("pfr_boundary", "boundary_xlow", "pfr", "Innermost PFR domain cells"),
    ("targets", "domain", "targets", "All divertor target domain cells"),
)

_COMMON_PRESET_TAIL = (
    ("omp", "domain", "outer_midplane", "Outer midplane straddling pair across radial domain"),
    ("imp", "domain", "inner_midplane", "Inner midplane straddling pair across radial domain"),
    ("omp_sep", "separatrix", "outer_midplane", "Outer midplane separatrix straddling 2x2 cells"),
)

_SN_TARGETS = ("inner_target", "outer_target")
_DN_TARGETS = (
    "inner_lower_target",
    "inner_upper_target",
    "outer_upper_target",
    "outer_lower_target",
)


@dataclass(frozen=True)
class AnnotationInfo:
    """Summary metadata for a single grid annotation mask."""

    name: str
    cell_count: int
    domain_cell_count: int
    volume: float
    description: str = ""


def resolve_annotation_name(
    name: str,
    *,
    exact_name: bool = False,
    prefix: str = DEFAULT_PREFIX,
) -> str:
    """Validate and resolve an annotation variable name."""
    cleaned = name.strip()
    if not cleaned or not _NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid annotation name '{name}'. Use letters, digits, and underscores only."
        )
    if exact_name or cleaned.startswith(prefix):
        return cleaned
    return f"{prefix}{cleaned}"


def volume_var_name(var_name: str) -> str:
    """Return the companion scalar volume variable name for an annotation mask."""
    return f"{var_name}_vol"


def is_annotation_attrs(attrs: dict[str, Any]) -> bool:
    """Return True if variable attributes mark an xHermes annotation mask."""
    return ANNOTATION_ATTR in attrs and int(attrs[ANNOTATION_ATTR]) == 1


def is_annotation_vol_attrs(attrs: dict[str, Any]) -> bool:
    """Return True if variable attributes mark an xHermes annotation volume."""
    return ANNOTATION_VOL_ATTR in attrs and int(attrs[ANNOTATION_VOL_ATTR]) == 1


def compute_cell_volumes(grid: HypnotoadGrid) -> np.ndarray:
    """Compute 2D axisymmetric cell volumes ``dv = dx * dy * 2*pi * J`` in m^3."""
    dx = np.asarray(grid["dx"], dtype=np.float64)
    dy = np.asarray(grid["dy"], dtype=np.float64)
    if "J" in grid.keys():
        J = np.asarray(grid["J"], dtype=np.float64)
    elif "hthe" in grid.keys() and "Bpxy" in grid.keys():
        J = np.asarray(grid["hthe"], dtype=np.float64) / np.asarray(
            grid["Bpxy"], dtype=np.float64
        )
    else:
        raise KeyError("Grid requires 'J' (or 'hthe' and 'Bpxy') to compute cell volumes.")
    return dx * dy * (2.0 * np.pi) * J


def domain_cell_mask(grid: HypnotoadGrid) -> np.ndarray:
    """Return a boolean mask that is True on interior domain cells and False on guards."""
    m = grid.metadata
    nx, ny = int(m["nxg"]), int(m["nyg"])
    mask = np.zeros((nx, ny), dtype=bool)
    mask[selector_radial(grid, "domain"), :] = True
    if int(m["MYG"]) > 0:
        mask[:, selector_poloidal(grid, "yguards")] = False
    return mask


def compute_mask_volume(grid: HypnotoadGrid, mask: np.ndarray) -> float:
    """Sum cell volumes over active domain cells in a mask (excluding guard cells)."""
    active_domain = (np.asarray(mask, dtype=np.float64) > 0.5) & domain_cell_mask(grid)
    return float(np.sum(compute_cell_volumes(grid)[active_domain]))


def default_preset_entries(grid: HypnotoadGrid) -> list[tuple[str, str, str, str]]:
    """Return ``(name, radial, poloidal, description)`` tuples for the standard preset."""
    topology = grid.metadata["topology"]
    if "single-null" in topology:
        target_names = _SN_TARGETS
    elif "double-null" in topology:
        target_names = _DN_TARGETS
    else:
        raise ValueError(f"Unsupported topology for default preset: {topology}")

    targets = tuple(
        (t, "domain", t, f"{t.replace('_', ' ').capitalize()} domain cells")
        for t in target_names
    )
    return list(_COMMON_PRESET_HEAD + targets + _COMMON_PRESET_TAIL)


def _validate_binary_mask(
    mask: np.ndarray,
    expected_shape: tuple[int, int],
    var_name: str,
) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Mask '{var_name}' has shape {arr.shape}, expected {expected_shape}."
        )
    if arr.dtype == bool:
        return arr.astype(np.float64)
    arr_f = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)) or not np.all((arr_f == 0.0) | (arr_f == 1.0)):
        raise ValueError(
            f"Mask '{var_name}' must contain only binary 0/1 or boolean values."
        )
    return arr_f.copy()


def check_write_safety(
    grid: HypnotoadGrid,
    var_name: str,
    *,
    overwrite: bool = False,
    overwrite_non_annotation: bool = False,
) -> None:
    """Validate that writing ``var_name`` will not silently overwrite existing data."""
    if var_name in grid.keys():
        is_ann = is_annotation_attrs(grid._attrs.get(var_name, {}))
        if not is_ann and not overwrite_non_annotation:
            raise ValueError(
                f"Refusing to overwrite non-annotation grid variable '{var_name}'. "
                "Pass overwrite_non_annotation=True to replace it."
            )
        if not overwrite:
            raise FileExistsError(
                f"Annotation '{var_name}' already exists on this grid. "
                "Pass overwrite=True to replace it."
            )

    vol_name = volume_var_name(var_name)
    if vol_name in grid.keys():
        if not is_annotation_vol_attrs(grid._attrs.get(vol_name, {})):
            raise ValueError(
                f"Refusing to overwrite non-annotation grid variable '{vol_name}'."
            )


def _info_for_var(
    grid: HypnotoadGrid,
    var_name: str,
    dom_mask: np.ndarray,
    dv: np.ndarray,
) -> AnnotationInfo:
    arr = np.asarray(grid[var_name], dtype=np.float64)
    active = arr > 0.5
    attrs = grid._attrs.get(var_name, {})
    vol_name = volume_var_name(var_name)
    if vol_name in grid.keys() and is_annotation_vol_attrs(grid._attrs.get(vol_name, {})):
        volume = float(np.asarray(grid[vol_name]))
    else:
        volume = float(np.sum(dv[active & dom_mask]))
    return AnnotationInfo(
        name=var_name,
        cell_count=int(np.count_nonzero(active)),
        domain_cell_count=int(np.count_nonzero(active & dom_mask)),
        volume=volume,
        description=str(attrs.get("description", "")),
    )


def list_annotations(grid: HypnotoadGrid) -> list[AnnotationInfo]:
    """List annotations present on an in-memory ``HypnotoadGrid``."""
    dom_mask = domain_cell_mask(grid)
    dv = compute_cell_volumes(grid)
    return [
        _info_for_var(grid, name, dom_mask, dv)
        for name in grid.keys()
        if is_annotation_attrs(grid._attrs.get(name, {}))
    ]


def annotation_masks(grid: HypnotoadGrid) -> dict[str, np.ndarray]:
    """Return ``{name: float64 mask}`` for all annotations on a ``HypnotoadGrid``."""
    return {
        name: np.asarray(grid[name], dtype=np.float64).copy()
        for name in grid.keys()
        if is_annotation_attrs(grid._attrs.get(name, {}))
    }


def set_annotation(
    grid: HypnotoadGrid,
    name: str,
    mask: np.ndarray,
    *,
    exact_name: bool = False,
    overwrite: bool = False,
    overwrite_non_annotation: bool = False,
    description: str = "",
) -> AnnotationInfo:
    """Set an annotation mask and its companion scalar volume on ``grid`` in memory."""
    var_name = resolve_annotation_name(name, exact_name=exact_name)
    check_write_safety(
        grid,
        var_name,
        overwrite=overwrite,
        overwrite_non_annotation=overwrite_non_annotation,
    )

    m = grid.metadata
    expected_shape = (int(m["nxg"]), int(m["nyg"]))
    arr = _validate_binary_mask(mask, expected_shape, var_name)
    dom_mask = domain_cell_mask(grid)
    dv = compute_cell_volumes(grid)
    vol = float(np.sum(dv[(arr > 0.5) & dom_mask]))

    mask_attrs: dict[str, Any] = {
        "bout_type": "Field2D",
        ANNOTATION_ATTR: 1,
    }
    if description:
        mask_attrs["description"] = str(description)

    vol_name = volume_var_name(var_name)
    vol_attrs: dict[str, Any] = {
        "units": "m^3",
        ANNOTATION_VOL_ATTR: 1,
    }

    grid._data[var_name] = arr
    grid._attrs[var_name] = mask_attrs
    grid._data[vol_name] = np.float64(vol)
    grid._attrs[vol_name] = vol_attrs
    grid._annotation_writes.add(var_name)
    grid._annotation_removals.discard(var_name)
    grid._annotation_removals.discard(vol_name)

    return _info_for_var(grid, var_name, dom_mask, dv)


def remove_annotation(
    grid: HypnotoadGrid,
    name: str,
    *,
    exact_name: bool = False,
) -> str:
    """Remove an annotation mask and its verified companion volume from ``grid``."""
    if name in grid.keys() and is_annotation_attrs(grid._attrs.get(name, {})):
        var_name = name
    else:
        candidate = resolve_annotation_name(name, exact_name=exact_name)
        if candidate not in grid.keys():
            raise KeyError(f"Annotation '{name}' not found on grid.")
        if not is_annotation_attrs(grid._attrs.get(candidate, {})):
            raise ValueError(
                f"Refusing to remove non-annotation grid variable '{candidate}'."
            )
        var_name = candidate

    grid._data.pop(var_name, None)
    grid._attrs.pop(var_name, None)
    grid._annotation_writes.discard(var_name)
    grid._annotation_removals.add(var_name)

    vol_name = volume_var_name(var_name)
    if vol_name in grid.keys() and is_annotation_vol_attrs(grid._attrs.get(vol_name, {})):
        grid._data.pop(vol_name, None)
        grid._attrs.pop(vol_name, None)
        grid._annotation_removals.add(vol_name)

    return var_name


def init_default_annotations(
    grid: HypnotoadGrid,
    *,
    overwrite: bool = False,
) -> list[AnnotationInfo]:
    """Populate the compact domain-only standard region preset on ``grid`` in memory."""
    written: list[AnnotationInfo] = []
    for name, radial, poloidal, description in default_preset_entries(grid):
        mask = selector_mask(grid, radial, poloidal, include_guards=False)
        written.append(
            set_annotation(
                grid,
                name,
                mask,
                exact_name=False,
                overwrite=overwrite,
                description=description,
            )
        )
    return written


def _copy_var(src_var, dst_ds: ncDataset, name: str) -> None:
    src_var.set_auto_maskandscale(False)
    ncattrs = src_var.ncattrs()
    fill_value = src_var.getncattr("_FillValue") if "_FillValue" in ncattrs else None

    create_kwargs: dict[str, Any] = {"fill_value": fill_value}
    if dst_ds.data_model.startswith("NETCDF4"):
        filters = src_var.filters()
        if filters:
            for key in ("zlib", "complevel", "shuffle", "fletcher32"):
                if key in filters and filters[key] is not None:
                    create_kwargs[key] = filters[key]
        chunking = src_var.chunking()
        if isinstance(chunking, (list, tuple)):
            create_kwargs["chunksizes"] = tuple(chunking)

    dst_var = dst_ds.createVariable(
        name,
        src_var.datatype,
        src_var.dimensions,
        **create_kwargs,
    )
    dst_var.set_auto_maskandscale(False)
    for attr in ncattrs:
        if attr == "_FillValue":
            continue
        dst_var.setncattr(attr, src_var.getncattr(attr))
    dst_var[...] = src_var[...]


def _copy_group(src_grp, dst_grp, skip_vars: set[str]) -> None:
    for attr in src_grp.ncattrs():
        dst_grp.setncattr(attr, src_grp.getncattr(attr))
    for dim_name, dim in src_grp.dimensions.items():
        dst_grp.createDimension(dim_name, None if dim.isunlimited() else len(dim))
    for name, var in src_grp.variables.items():
        if name in skip_vars:
            continue
        _copy_var(var, dst_grp, name)
    for grp_name, sub_src in src_grp.groups.items():
        sub_dst = dst_grp.createGroup(grp_name)
        _copy_group(sub_src, sub_dst, set())


def save_grid_annotations(
    grid: HypnotoadGrid,
    output: str | Path | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write ``grid``'s annotations to ``output`` (or in place)."""
    if not getattr(grid, "filepath", None):
        raise ValueError(
            "Cannot save a HypnotoadGrid without a source filepath (for example after remove_guards())."
        )
    src_path = Path(grid.filepath)
    dst_path = Path(output) if output is not None else src_path

    if dst_path.resolve() != src_path.resolve() and dst_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file '{dst_path}' already exists. Pass overwrite=True to replace it."
        )

    expected_shape = (int(grid.metadata["nxg"]), int(grid.metadata["nyg"]))
    writes: dict[str, tuple[np.ndarray, dict[str, Any], float, dict[str, Any]]] = {}
    for name in grid.keys():
        attrs = grid._attrs.get(name, {})
        if not is_annotation_attrs(attrs):
            continue
        if name not in grid._annotation_writes:
            continue
        vol_name = volume_var_name(name)
        vol_val = float(np.asarray(grid[vol_name])) if vol_name in grid.keys() else compute_mask_volume(grid, grid[name])
        vol_attrs = dict(grid._attrs.get(vol_name, {"units": "m^3", ANNOTATION_VOL_ATTR: 1}))
        writes[name] = (
            np.asarray(grid[name], dtype=np.float64),
            dict(attrs),
            vol_val,
            vol_attrs,
        )

    removals = set(grid._annotation_removals)
    skip_vars = set(removals)
    for vname in writes:
        skip_vars.add(vname)
        skip_vars.add(volume_var_name(vname))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(dst_path.parent),
        prefix=f".{dst_path.name}.",
        suffix=".tmp",
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        with ncDataset(str(src_path), "r") as src:
            src.set_auto_maskandscale(False)
            rz_ref = "Rxy" if "Rxy" in src.variables else "R"
            xy_dims = src.variables[rz_ref].dimensions
            if src.variables[rz_ref].shape != expected_shape:
                raise ValueError(
                    f"Grid shape {expected_shape} does not match source NetCDF shape {src.variables[rz_ref].shape}."
                )

            with ncDataset(str(tmp_path), "w", format=src.data_model) as dst:
                dst.set_auto_maskandscale(False)
                _copy_group(src, dst, skip_vars)

                for vname, (mask_arr, mask_attrs, vol_val, vol_attrs) in writes.items():
                    mask_var = dst.createVariable(vname, "f8", xy_dims)
                    mask_var.set_auto_maskandscale(False)
                    mask_var[...] = mask_arr
                    for attr_k, attr_v in mask_attrs.items():
                        mask_var.setncattr(attr_k, attr_v)

                    vvol = volume_var_name(vname)
                    vol_var = dst.createVariable(vvol, "f8", ())
                    vol_var.set_auto_maskandscale(False)
                    vol_var[...] = vol_val
                    for attr_k, attr_v in vol_attrs.items():
                        vol_var.setncattr(attr_k, attr_v)

        os.replace(str(tmp_path), str(dst_path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    grid.filepath = str(dst_path)
    grid._annotation_writes.clear()
    grid._annotation_removals.clear()
    return dst_path
