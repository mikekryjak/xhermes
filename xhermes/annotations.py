from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

from netCDF4 import Dataset as ncDataset
import numpy as np

from .load import HypnotoadGrid
from .selectors import selector_2d, selector_poloidal, selector_radial

DEFAULT_PREFIX = "region_"
ANNOTATION_ATTR = "grid_annotation"
ANNOTATION_VOL_ATTR = "grid_annotation_vol"
ANNOTATION_SOURCE = "xhermes"
SPEC_SCHEMA_VERSION = 1

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class AnnotationInfo:
    """Summary metadata for a single grid annotation mask."""

    name: str
    cell_count: int
    domain_cell_count: int
    volume: float
    guards: bool
    source: str
    description: str
    volume_var: str | None
    recipe: dict[str, Any] | None
    is_legacy: bool = False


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


def compute_cell_volumes(grid: HypnotoadGrid) -> np.ndarray:
    """Compute 2D axisymmetric cell volumes dv = dx * dy * 2*pi * J in m^3."""
    dx = np.asarray(grid["dx"], dtype=np.float64)
    dy = np.asarray(grid["dy"], dtype=np.float64)
    J = np.asarray(grid["J"], dtype=np.float64)
    return dx * dy * (2.0 * np.pi) * J


def domain_cell_mask(grid: HypnotoadGrid) -> np.ndarray:
    """Return a boolean mask that is True on interior domain cells and False on guards."""
    m = grid.metadata
    nx, ny = int(m["nxg"]), int(m["nyg"])
    mask = np.zeros((nx, ny), dtype=bool)
    x_dom = selector_radial(grid, "domain")
    mask[x_dom, :] = True
    if int(m["MYG"]) > 0:
        y_guards = selector_poloidal(grid, "yguards")
        mask[:, y_guards] = False
    return mask


def compute_mask_volume(grid: HypnotoadGrid, mask: np.ndarray) -> float:
    """Sum cell volumes over active domain cells in a mask (excluding guard cells)."""
    mask_bool = np.asarray(mask, dtype=np.float64) > 0.5
    active_domain = mask_bool & domain_cell_mask(grid)
    dv = compute_cell_volumes(grid)
    return float(np.sum(dv[active_domain]))


def _selection_to_1d_bool(selection: Any, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=bool)
    out[selection] = True
    return out


def build_mask_from_selector(
    grid: HypnotoadGrid,
    radial_region: str,
    poloidal_region: str,
    *,
    include_guards: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """Build a 0/1 float64 mask from an xhermes (radial, poloidal) selector pair."""
    m = grid.metadata
    nx, ny = int(m["nxg"]), int(m["nyg"])

    # Validate region compatibility with selector_2d when it can express the pair directly
    try:
        rad_sel, pol_sel = selector_2d(grid, radial_region, poloidal_region)
    except ValueError as exc:
        if "non-contiguous index arrays" not in str(exc):
            raise
        rad_sel = selector_radial(grid, radial_region)
        pol_sel = selector_poloidal(grid, poloidal_region)

    x_bool = _selection_to_1d_bool(rad_sel, nx)
    y_bool = _selection_to_1d_bool(pol_sel, ny)
    mask_bool = np.outer(x_bool, y_bool)

    if include_guards is None:
        guards_flag = ("guard" in radial_region) or ("guard" in poloidal_region)
    else:
        guards_flag = bool(include_guards)

    if not guards_flag:
        mask_bool &= domain_cell_mask(grid)

    return mask_bool.astype(np.float64), guards_flag


def parse_index_spec(spec: str, length: int, axis_name: str = "index") -> list[int]:
    """Parse an index list like '36', '10:15', or '1,3,10:14' into sorted indices."""
    text = spec.strip()
    if not text:
        raise ValueError(f"Empty {axis_name} specification.")
    if text == ":":
        return list(range(length))

    indices: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if ":" in token:
            pieces = token.split(":")
            if len(pieces) not in (2, 3):
                raise ValueError(f"Invalid slice '{token}' for {axis_name}.")
            start = int(pieces[0]) if pieces[0] else None
            stop = int(pieces[1]) if pieces[1] else None
            step = int(pieces[2]) if len(pieces) == 3 and pieces[2] else None
            rng = range(*slice(start, stop, step).indices(length))
            indices.update(rng)
        else:
            idx = int(token)
            if idx < 0:
                idx += length
            if idx < 0 or idx >= length:
                raise ValueError(
                    f"{axis_name} {token} out of bounds for length {length}."
                )
            indices.add(idx)

    if not indices:
        raise ValueError(f"{axis_name} specification '{spec}' selected no cells.")
    return sorted(indices)


def build_mask_from_indices(
    grid: HypnotoadGrid,
    x_spec: str,
    y_spec: str,
    *,
    include_guards: bool = False,
) -> np.ndarray:
    """Build a 0/1 float64 mask from radial and poloidal index specifications."""
    m = grid.metadata
    nx, ny = int(m["nxg"]), int(m["nyg"])
    xs = parse_index_spec(x_spec, nx, axis_name="x")
    ys = parse_index_spec(y_spec, ny, axis_name="y")
    mask_bool = np.zeros((nx, ny), dtype=bool)
    mask_bool[np.ix_(xs, ys)] = True
    if not include_guards:
        mask_bool &= domain_cell_mask(grid)
    return mask_bool.astype(np.float64)


def build_mask_from_cells(
    grid: HypnotoadGrid,
    cells: Iterable[tuple[int, int] | list[int]],
    *,
    include_guards: bool = False,
) -> np.ndarray:
    """Build a 0/1 float64 mask from explicit (x, y) cell index pairs."""
    m = grid.metadata
    nx, ny = int(m["nxg"]), int(m["nyg"])
    mask_bool = np.zeros((nx, ny), dtype=bool)
    for pair in cells:
        if len(pair) != 2:
            raise ValueError(f"Expected (x, y) cell pair, got {pair!r}.")
        ix, iy = int(pair[0]), int(pair[1])
        if not (0 <= ix < nx and 0 <= iy < ny):
            raise ValueError(
                f"Cell ({ix}, {iy}) is out of bounds for grid shape ({nx}, {ny})."
            )
        mask_bool[ix, iy] = True
    if not include_guards:
        mask_bool &= domain_cell_mask(grid)
    return mask_bool.astype(np.float64)


def mask_to_cells(mask: np.ndarray) -> list[list[int]]:
    """Return sorted [[x, y], ...] coordinates of active cells in a mask."""
    xs, ys = np.nonzero(np.asarray(mask, dtype=np.float64) > 0.5)
    return [[int(x), int(y)] for x, y in zip(xs, ys)]


def evaluate_mask_expression(
    expression: str,
    available_masks: dict[str, np.ndarray],
    grid: HypnotoadGrid,
    *,
    include_guards: bool = False,
    prefix: str = DEFAULT_PREFIX,
) -> np.ndarray:
    """Evaluate a safe boolean mask expression using ``&``, ``|``, ``^``, ``-``, ``~``, and parentheses."""
    tree = ast.parse(expression, mode="eval")
    domain_mask = domain_cell_mask(grid)

    def _lookup(ident: str) -> np.ndarray:
        if ident in available_masks:
            return np.asarray(available_masks[ident], dtype=np.float64) > 0.5
        prefixed = f"{prefix}{ident}"
        if prefixed in available_masks:
            return np.asarray(available_masks[prefixed], dtype=np.float64) > 0.5
        raise KeyError(
            f"Unknown annotation '{ident}' in expression '{expression}'. "
            f"Available: {sorted(available_masks.keys())}"
        )

    def _eval(node: ast.AST) -> np.ndarray:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Name):
            return _lookup(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return ~_eval(node.operand)
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.BitAnd):
                return left & right
            if isinstance(node.op, ast.BitOr):
                return left | right
            if isinstance(node.op, ast.BitXor):
                return left ^ right
            if isinstance(node.op, ast.Sub):
                return left & (~right)
        raise ValueError(
            f"Unsupported syntax in mask expression '{expression}'. "
            "Use annotation names with &, |, ^, -, ~, and parentheses."
        )

    result = _eval(tree)
    if not include_guards:
        result = result & domain_mask
    return result.astype(np.float64)


def default_preset_entries(grid: HypnotoadGrid) -> list[dict[str, Any]]:
    """Return the compact standard region preset entries for a grid's topology."""
    m = grid.metadata
    topology = m["topology"]
    has_xguards = int(m["MXG"]) > 0
    has_yguards = int(m["MYG"]) > 0

    core_r = "core_guards" if has_xguards else "core"
    sol_r = "sol_guards" if has_xguards else "sol"
    pfr_r = "pfr_guards" if has_xguards else "pfr"
    sol_p = "sol_guards" if has_yguards else "sol"
    pfr_p = "pfr_guards" if has_yguards else "pfr"

    entries: list[dict[str, Any]] = [
        {
            "name": "core",
            "radial": core_r,
            "poloidal": "core",
            "guards": has_xguards,
            "description": "Core bulk region (fills inner X guards for flat diffusivity)",
        },
        {
            "name": "sol",
            "radial": sol_r,
            "poloidal": sol_p,
            "guards": has_xguards or has_yguards,
            "description": "SOL bulk region (fills adjacent guards for flat diffusivity)",
        },
        {
            "name": "pfr",
            "radial": pfr_r,
            "poloidal": pfr_p,
            "guards": has_xguards or has_yguards,
            "description": "PFR bulk region (fills adjacent guards for flat diffusivity)",
        },
        {
            "name": "core_boundary",
            "radial": "boundary_xlow",
            "poloidal": "core",
            "guards": False,
            "description": "Innermost core domain cells",
        },
        {
            "name": "sol_boundary",
            "radial": "boundary_xup",
            "poloidal": "sol",
            "guards": False,
            "description": "Outermost SOL domain cells",
        },
        {
            "name": "pfr_boundary",
            "radial": "boundary_xlow",
            "poloidal": "pfr",
            "guards": False,
            "description": "Innermost PFR domain cells",
        },
        {
            "name": "targets",
            "radial": "domain",
            "poloidal": "targets",
            "guards": False,
            "description": "All divertor target domain cells",
        },
    ]

    if "single-null" in topology:
        target_names = ["inner_target", "outer_target"]
    elif "double-null" in topology:
        target_names = [
            "inner_lower_target",
            "inner_upper_target",
            "outer_upper_target",
            "outer_lower_target",
        ]
    else:
        raise ValueError(f"Unsupported topology for default preset: {topology}")

    for tname in target_names:
        entries.append(
            {
                "name": tname,
                "radial": "domain",
                "poloidal": tname,
                "guards": False,
                "description": f"{tname.replace('_', ' ').capitalize()} domain cells",
            }
        )

    entries.extend(
        [
            {
                "name": "omp",
                "radial": "domain",
                "poloidal": "outer_midplane",
                "guards": False,
                "description": "Outer midplane straddling pair across radial domain",
            },
            {
                "name": "imp",
                "radial": "domain",
                "poloidal": "inner_midplane",
                "guards": False,
                "description": "Inner midplane straddling pair across radial domain",
            },
            {
                "name": "omp_sep",
                "radial": "separatrix",
                "poloidal": "outer_midplane",
                "guards": False,
                "description": "Outer midplane separatrix straddling 2x2 cells",
            },
        ]
    )
    return entries


def _is_annotation_var(var) -> bool:
    return (
        ANNOTATION_ATTR in var.ncattrs()
        and int(var.getncattr(ANNOTATION_ATTR)) == 1
    )


def list_annotations(
    gridfilepath: str | Path,
    *,
    include_legacy: bool = False,
) -> list[AnnotationInfo]:
    """List annotations stored in a NetCDF grid file."""
    grid = HypnotoadGrid(str(gridfilepath))
    dom_mask = domain_cell_mask(grid)
    results: list[AnnotationInfo] = []

    with ncDataset(str(gridfilepath), "r") as ds:
        for name, var in ds.variables.items():
            is_ann = _is_annotation_var(var)
            is_legacy = False
            if not is_ann:
                if not include_legacy:
                    continue
                if name != "is_pump" and not name.endswith("_src"):
                    continue
                if len(var.shape) != 2:
                    continue
                is_legacy = True

            arr = np.asarray(var[:], dtype=np.float64)
            active = arr > 0.5
            cell_count = int(np.count_nonzero(active))
            dom_count = int(np.count_nonzero(active & dom_mask))

            vol_var = (
                str(var.getncattr("volume_var"))
                if "volume_var" in var.ncattrs()
                else None
            )
            if vol_var and vol_var in ds.variables:
                volume = float(ds.variables[vol_var][...])
            else:
                volume = compute_mask_volume(grid, arr)

            guards = (
                bool(int(var.getncattr("guards")))
                if "guards" in var.ncattrs()
                else bool(cell_count > dom_count)
            )
            source = (
                str(var.getncattr("source"))
                if "source" in var.ncattrs()
                else ("legacy" if is_legacy else "")
            )
            description = (
                str(var.getncattr("description"))
                if "description" in var.ncattrs()
                else ""
            )
            recipe = None
            if "recipe_json" in var.ncattrs():
                try:
                    recipe = json.loads(str(var.getncattr("recipe_json")))
                except json.JSONDecodeError:
                    recipe = None

            results.append(
                AnnotationInfo(
                    name=name,
                    cell_count=cell_count,
                    domain_cell_count=dom_count,
                    volume=volume,
                    guards=guards,
                    source=source,
                    description=description,
                    volume_var=vol_var,
                    recipe=recipe,
                    is_legacy=is_legacy,
                )
            )

    return results


def load_annotation_masks(
    gridfilepath: str | Path,
    *,
    include_legacy: bool = False,
) -> dict[str, np.ndarray]:
    """Load all annotation masks from a grid file into a {name: float64 array} dict."""
    infos = list_annotations(gridfilepath, include_legacy=include_legacy)
    masks: dict[str, np.ndarray] = {}
    with ncDataset(str(gridfilepath), "r") as ds:
        for info in infos:
            masks[info.name] = np.asarray(ds.variables[info.name][:], dtype=np.float64)
    return masks


def _copy_var(src_var, dst_ds: ncDataset, name: str) -> None:
    fill_value = (
        src_var.getncattr("_FillValue")
        if "_FillValue" in src_var.ncattrs()
        else None
    )
    dst_var = dst_ds.createVariable(
        name,
        src_var.datatype,
        src_var.dimensions,
        fill_value=fill_value,
    )
    for attr in src_var.ncattrs():
        if attr == "_FillValue":
            continue
        dst_var.setncattr(attr, src_var.getncattr(attr))
    dst_var[...] = src_var[...]


def _atomic_rewrite_grid(
    src_path: Path,
    dst_path: Path,
    *,
    writes: dict[str, tuple[np.ndarray, float, dict[str, Any]]] | None = None,
    removals: set[str] | None = None,
) -> None:
    """Atomically write updated/removed annotation variables to a NetCDF grid."""
    writes = writes or {}
    removals = set(removals or ())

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
            xy_dims = src.variables["Rxy"].dimensions
            data_model = src.data_model

            skip_vars = set(removals)
            for vname in writes:
                skip_vars.add(vname)
                skip_vars.add(volume_var_name(vname))

            with ncDataset(str(tmp_path), "w", format=data_model) as dst:
                for attr in src.ncattrs():
                    dst.setncattr(attr, src.getncattr(attr))

                for dim_name, dim in src.dimensions.items():
                    dst.createDimension(
                        dim_name, None if dim.isunlimited() else len(dim)
                    )

                for name, var in src.variables.items():
                    if name in skip_vars:
                        continue
                    _copy_var(var, dst, name)

                for vname, (mask_arr, vol_val, attrs) in writes.items():
                    mask_var = dst.createVariable(vname, "f8", xy_dims)
                    mask_var[...] = np.asarray(mask_arr, dtype=np.float64)
                    for attr_k, attr_v in attrs.items():
                        mask_var.setncattr(attr_k, attr_v)

                    vvol = volume_var_name(vname)
                    vol_var = dst.createVariable(vvol, "f8", ())
                    vol_var[...] = float(vol_val)
                    vol_var.setncattr("units", "m^3")
                    vol_var.setncattr(ANNOTATION_VOL_ATTR, 1)
                    vol_var.setncattr("mask_var", vname)
                    vol_var.setncattr("source", ANNOTATION_SOURCE)

        os.replace(str(tmp_path), str(dst_path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _check_write_safety(
    src_path: Path,
    var_name: str,
    *,
    overwrite: bool,
    exact_name: bool,
) -> None:
    """Block geometry overwrites and require overwrite=True for existing annotations."""
    vol_name = volume_var_name(var_name)
    with ncDataset(str(src_path), "r") as ds:
        if var_name in ds.variables:
            existing = ds.variables[var_name]
            is_ann = _is_annotation_var(existing)
            is_legacy_pump = exact_name and var_name == "is_pump"
            if not is_ann and not is_legacy_pump:
                raise ValueError(
                    f"Refusing to overwrite non-annotation grid variable '{var_name}'."
                )
            if not overwrite:
                raise FileExistsError(
                    f"Annotation '{var_name}' already exists in '{src_path}'. "
                    "Pass overwrite=True (or --overwrite) to replace it."
                )
        if vol_name in ds.variables:
            existing_vol = ds.variables[vol_name]
            is_ann_vol = (
                ANNOTATION_VOL_ATTR in existing_vol.ncattrs()
                and int(existing_vol.getncattr(ANNOTATION_VOL_ATTR)) == 1
            )
            if not is_ann_vol:
                raise ValueError(
                    f"Refusing to overwrite non-annotation grid variable '{vol_name}'."
                )


def write_annotations(
    gridfilepath: str | Path,
    entries: list[dict[str, Any]],
    *,
    output: str | Path | None = None,
    overwrite: bool = False,
) -> list[AnnotationInfo]:
    """Write one or more annotation masks and companion scalar volumes atomically."""
    src_path = Path(gridfilepath)
    dst_path = Path(output) if output is not None else src_path
    grid = HypnotoadGrid(str(src_path))
    expected_shape = (int(grid.metadata["nxg"]), int(grid.metadata["nyg"]))

    writes: dict[str, tuple[np.ndarray, float, dict[str, Any]]] = {}
    for entry in entries:
        exact_name = bool(entry.get("exact_name", False))
        var_name = resolve_annotation_name(entry["name"], exact_name=exact_name)
        _check_write_safety(
            src_path, var_name, overwrite=overwrite, exact_name=exact_name
        )

        mask = np.asarray(entry["mask"], dtype=np.float64)
        if mask.shape != expected_shape:
            raise ValueError(
                f"Mask '{var_name}' has shape {mask.shape}, expected {expected_shape}."
            )
        # Strictly binarise to 0.0 / 1.0
        mask = np.where(mask > 0.5, 1.0, 0.0).astype(np.float64)

        guards = bool(entry.get("guards", False))
        if not guards:
            mask = np.where(domain_cell_mask(grid), mask, 0.0)

        vol = compute_mask_volume(grid, mask)
        attrs: dict[str, Any] = {
            "bout_type": "Field2D",
            ANNOTATION_ATTR: 1,
            "source": str(entry.get("source", ANNOTATION_SOURCE)),
            "guards": 1 if guards else 0,
            "volume_var": volume_var_name(var_name),
            "description": str(entry.get("description", "")),
        }
        if entry.get("recipe") is not None:
            attrs["recipe_json"] = json.dumps(entry["recipe"], sort_keys=True)

        writes[var_name] = (mask, vol, attrs)

    _atomic_rewrite_grid(src_path, dst_path, writes=writes)
    written_names = set(writes.keys())
    return [info for info in list_annotations(dst_path) if info.name in written_names]


def set_annotation(
    gridfilepath: str | Path,
    name: str,
    mask: np.ndarray,
    *,
    output: str | Path | None = None,
    overwrite: bool = False,
    exact_name: bool = False,
    guards: bool = False,
    description: str = "",
    recipe: dict[str, Any] | None = None,
) -> AnnotationInfo:
    """Write a single annotation mask and its scalar volume to a grid file."""
    written = write_annotations(
        gridfilepath,
        [
            {
                "name": name,
                "mask": mask,
                "exact_name": exact_name,
                "guards": guards,
                "description": description,
                "recipe": recipe,
            }
        ],
        output=output,
        overwrite=overwrite,
    )
    return written[0]


def init_default_annotations(
    gridfilepath: str | Path,
    *,
    output: str | Path | None = None,
    overwrite: bool = False,
) -> list[AnnotationInfo]:
    """Write the compact standard region preset to a grid file."""
    grid = HypnotoadGrid(str(gridfilepath))
    entries = []
    for preset in default_preset_entries(grid):
        mask, guards = build_mask_from_selector(
            grid,
            preset["radial"],
            preset["poloidal"],
            include_guards=preset["guards"],
        )
        entries.append(
            {
                "name": preset["name"],
                "mask": mask,
                "exact_name": False,
                "guards": guards,
                "description": preset["description"],
                "recipe": {
                    "type": "selector",
                    "radial": preset["radial"],
                    "poloidal": preset["poloidal"],
                },
            }
        )
    return write_annotations(
        gridfilepath, entries, output=output, overwrite=overwrite
    )


def remove_annotation(
    gridfilepath: str | Path,
    name: str,
    *,
    output: str | Path | None = None,
    exact_name: bool = False,
) -> str:
    """Remove an annotation mask and its companion scalar volume atomically."""
    src_path = Path(gridfilepath)
    dst_path = Path(output) if output is not None else src_path

    with ncDataset(str(src_path), "r") as ds:
        if name in ds.variables and _is_annotation_var(ds.variables[name]):
            var_name = name
        else:
            candidate = resolve_annotation_name(name, exact_name=exact_name)
            if candidate not in ds.variables:
                raise KeyError(f"Annotation '{name}' not found in '{src_path}'.")
            if not _is_annotation_var(ds.variables[candidate]):
                raise ValueError(
                    f"Refusing to remove non-annotation grid variable '{candidate}'."
                )
            var_name = candidate

        var = ds.variables[var_name]
        removals = {var_name}
        if "volume_var" in var.ncattrs():
            vvol = str(var.getncattr("volume_var"))
            if vvol in ds.variables:
                removals.add(vvol)
        else:
            vvol = volume_var_name(var_name)
            if (
                vvol in ds.variables
                and ANNOTATION_VOL_ATTR in ds.variables[vvol].ncattrs()
            ):
                removals.add(vvol)

    _atomic_rewrite_grid(src_path, dst_path, removals=removals)
    return var_name


def export_annotations_spec(
    gridfilepath: str | Path,
    spec_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export all grid annotations to a portable JSON specification dictionary."""
    grid_path = Path(gridfilepath)
    grid = HypnotoadGrid(str(grid_path))
    infos = list_annotations(grid_path)
    masks = load_annotation_masks(grid_path)

    ann_specs: list[dict[str, Any]] = []
    for info in infos:
        if info.recipe is not None and info.recipe.get("type") in (
            "selector",
            "indices",
            "expression",
        ):
            spec_body = dict(info.recipe)
        else:
            spec_body = {
                "type": "cells",
                "cells": mask_to_cells(masks[info.name]),
            }

        ann_specs.append(
            {
                "name": info.name,
                "exact_name": True,
                "guards": info.guards,
                "description": info.description,
                "spec": spec_body,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": SPEC_SCHEMA_VERSION,
        "source_grid": grid_path.name,
        "topology": grid.metadata["topology"],
        "grid_shape": [int(grid.metadata["nxg"]), int(grid.metadata["nyg"])],
        "annotations": ann_specs,
    }

    if spec_path is not None:
        out_path = Path(spec_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def apply_annotations_spec(
    gridfilepath: str | Path,
    spec_or_path: str | Path | dict[str, Any],
    *,
    output: str | Path | None = None,
    overwrite: bool = False,
) -> list[AnnotationInfo]:
    """Apply a JSON annotation specification onto a target grid file."""
    if isinstance(spec_or_path, dict):
        payload = spec_or_path
    else:
        payload = json.loads(Path(spec_or_path).read_text(encoding="utf-8"))

    version = int(payload.get("schema_version", 1))
    if version != SPEC_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported annotation spec schema_version={version}; expected {SPEC_SCHEMA_VERSION}."
        )

    src_path = Path(gridfilepath)
    grid = HypnotoadGrid(str(src_path))
    available = load_annotation_masks(src_path)
    entries: list[dict[str, Any]] = []

    if payload.get("preset") == "default":
        for preset in default_preset_entries(grid):
            mask, guards = build_mask_from_selector(
                grid,
                preset["radial"],
                preset["poloidal"],
                include_guards=preset["guards"],
            )
            full_name = resolve_annotation_name(preset["name"], exact_name=False)
            available[full_name] = mask
            entries.append(
                {
                    "name": preset["name"],
                    "mask": mask,
                    "exact_name": False,
                    "guards": guards,
                    "description": preset["description"],
                    "recipe": {
                        "type": "selector",
                        "radial": preset["radial"],
                        "poloidal": preset["poloidal"],
                    },
                }
            )

    for item in payload.get("annotations", []):
        exact_name = bool(item.get("exact_name", False))
        full_name = resolve_annotation_name(item["name"], exact_name=exact_name)
        guards = bool(item.get("guards", False))
        desc = str(item.get("description", ""))
        spec = item["spec"]
        spec_type = spec["type"]

        if spec_type == "selector":
            mask, guards = build_mask_from_selector(
                grid,
                spec["radial"],
                spec["poloidal"],
                include_guards=guards,
            )
        elif spec_type == "cells":
            mask = build_mask_from_cells(
                grid, spec["cells"], include_guards=guards
            )
        elif spec_type == "indices":
            mask = build_mask_from_indices(
                grid, spec["x"], spec["y"], include_guards=guards
            )
        elif spec_type == "expression":
            mask = evaluate_mask_expression(
                spec["expression"],
                available,
                grid,
                include_guards=guards,
            )
        else:
            raise ValueError(f"Unsupported spec type '{spec_type}' for '{full_name}'.")

        available[full_name] = mask
        entries.append(
            {
                "name": full_name,
                "mask": mask,
                "exact_name": True,
                "guards": guards,
                "description": desc,
                "recipe": spec,
            }
        )

    return write_annotations(
        src_path, entries, output=output, overwrite=overwrite
    )
