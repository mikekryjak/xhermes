from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Sequence

from .annotations import (
    apply_annotations_spec,
    build_mask_from_indices,
    build_mask_from_selector,
    evaluate_mask_expression,
    export_annotations_spec,
    init_default_annotations,
    list_annotations,
    load_annotation_masks,
    remove_annotation,
    set_annotation,
)
from .load import HypnotoadGrid
from .picker import pick_annotation
from .plotting import plot_annotations


def _format_table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    sep = "  "
    lines = [
        sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        sep.join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append(sep.join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _cmd_list(args: argparse.Namespace) -> int:
    grid = HypnotoadGrid(args.grid)
    m = grid.metadata
    infos = list_annotations(args.grid, include_legacy=args.all)

    if args.json:
        payload = {
            "grid": args.grid,
            "topology": m["topology"],
            "shape": [int(m["nxg"]), int(m["nyg"])],
            "MXG": int(m["MXG"]),
            "MYG": int(m["MYG"]),
            "annotations": [asdict(info) for info in infos],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Grid: {args.grid} | topology={m['topology']} | "
        f"shape=({m['nxg']}, {m['nyg']}) | MXG={m['MXG']} MYG={m['MYG']}"
    )
    if not infos:
        print("No annotations found.")
        return 0

    rows = [
        [
            info.name,
            str(info.cell_count),
            str(info.domain_cell_count),
            f"{info.volume:.4g}",
            info.source or "-",
            info.description,
        ]
        for info in infos
    ]
    print(
        _format_table(
            rows,
            ["Name", "Cells", "Domain", "Volume [m^3]", "Source", "Description"],
        )
    )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    names = args.names if args.names else None
    plot_annotations(
        args.grid,
        names=names,
        show_wall=not args.no_wall,
        show_separatrix=not args.no_separatrix,
        include_legacy=args.all,
        save=args.save,
        show=not args.no_show,
        dpi=args.dpi,
        title=args.title,
    )
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    written = init_default_annotations(
        args.grid,
        output=args.output,
        overwrite=args.overwrite,
    )
    dest = args.output or args.grid
    print(f"Wrote {len(written)} standard region annotations to {dest}:")
    for info in written:
        print(f"  {info.name} ({info.cell_count} cells, vol={info.volume:.4g} m^3)")
    return 0


def _cmd_set(args: argparse.Namespace) -> int:
    grid = HypnotoadGrid(args.grid)
    has_sel = args.radial is not None or args.poloidal is not None
    has_idx = args.x is not None or args.y is not None
    has_expr = args.expr is not None

    modes_used = sum([has_sel, has_idx, has_expr])
    if modes_used != 1:
        raise ValueError(
            "Specify exactly one source: (--radial and --poloidal), (--x and --y), or --expr."
        )

    if has_sel:
        if args.radial is None or args.poloidal is None:
            raise ValueError("--radial and --poloidal must be provided together.")
        mask = build_mask_from_selector(
            grid,
            args.radial,
            args.poloidal,
            include_guards=args.guards,
        )
        recipe: dict[str, object] = {
            "type": "selector",
            "radial": args.radial,
            "poloidal": args.poloidal,
        }
        if args.guards is not None:
            recipe["include_guards"] = bool(args.guards)
    elif has_idx:
        if args.x is None or args.y is None:
            raise ValueError("--x and --y must be provided together.")
        include_guards = bool(args.guards) if args.guards is not None else False
        mask = build_mask_from_indices(
            grid, args.x, args.y, include_guards=include_guards
        )
        recipe = {"type": "indices", "x": args.x, "y": args.y}
        if include_guards:
            recipe["include_guards"] = True
    else:
        include_guards = bool(args.guards) if args.guards is not None else False
        available = load_annotation_masks(args.grid, include_legacy=True)
        mask = evaluate_mask_expression(
            args.expr,
            available,
            grid,
            include_guards=include_guards,
        )
        recipe = {"type": "expression", "expression": args.expr}
        if include_guards:
            recipe["include_guards"] = True

    info = set_annotation(
        args.grid,
        args.name,
        mask,
        output=args.output,
        overwrite=args.overwrite,
        exact_name=args.exact_name,
        description=args.description,
        recipe=recipe,
    )
    dest = args.output or args.grid
    print(
        f"Saved {info.name} to {dest} "
        f"({info.cell_count} cells, vol={info.volume:.4g} m^3)"
    )
    return 0


def _cmd_pick(args: argparse.Namespace) -> int:
    pick_annotation(
        args.grid,
        args.name,
        output=args.output,
        exact_name=args.exact_name,
        allow_guards=args.guards,
        description=args.description,
        show=True,
    )
    return 0


def _cmd_remove(args: argparse.Namespace) -> int:
    removed = remove_annotation(
        args.grid,
        args.name,
        output=args.output,
        exact_name=args.exact_name,
    )
    dest = args.output or args.grid
    print(f"Removed {removed} from {dest}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    payload = export_annotations_spec(args.grid, spec_path=args.output)
    if args.output:
        print(f"Exported {len(payload['annotations'])} annotations to {args.output}")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    written = apply_annotations_spec(
        args.grid,
        args.spec,
        output=args.output,
        overwrite=args.overwrite,
    )
    dest = args.output or args.grid
    print(f"Applied {len(written)} annotations from {args.spec} to {dest}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xhermes-grid",
        description="Inspect, create, plot, and interactively pick 2D Hermes-3 grid annotations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List annotations stored in a grid file.")
    p_list.add_argument("grid", help="Path to NetCDF grid file.")
    p_list.add_argument(
        "--all",
        action="store_true",
        help="Include legacy unannotated fields (is_pump, *_src).",
    )
    p_list.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_list.set_defaults(func=_cmd_list)

    # plot
    p_plot = sub.add_parser("plot", help="Plot annotations on logical and poloidal views.")
    p_plot.add_argument("grid", help="Path to NetCDF grid file.")
    p_plot.add_argument(
        "names", nargs="*", help="Annotation names to plot (default: all)."
    )
    p_plot.add_argument(
        "--all", action="store_true", help="Include legacy fields (is_pump, *_src)."
    )
    p_plot.add_argument("--save", default=None, help="Save figure to image path.")
    p_plot.add_argument(
        "--no-show", action="store_true", help="Do not open an interactive window."
    )
    p_plot.add_argument("--no-wall", action="store_true", help="Hide closed wall outline.")
    p_plot.add_argument(
        "--no-separatrix", action="store_true", help="Hide separatrix line."
    )
    p_plot.add_argument("--dpi", type=int, default=150, help="Figure DPI.")
    p_plot.add_argument("--title", default=None, help="Custom figure title.")
    p_plot.set_defaults(func=_cmd_plot)

    # init
    p_init = sub.add_parser(
        "init", help="Write the compact standard region preset to a grid file."
    )
    p_init.add_argument("grid", help="Path to NetCDF grid file.")
    p_init.add_argument(
        "-o", "--output", default=None, help="Write to a new grid file instead of in place."
    )
    p_init.add_argument(
        "--overwrite", action="store_true", help="Replace existing annotations."
    )
    p_init.set_defaults(func=_cmd_init)

    # set
    p_set = sub.add_parser(
        "set", help="Set a named annotation from selectors, indices, or a mask expression."
    )
    p_set.add_argument("grid", help="Path to NetCDF grid file.")
    p_set.add_argument("name", help="Annotation name (prefixed with region_ unless --exact-name).")
    p_set.add_argument("--radial", default=None, help="xhermes radial selector name.")
    p_set.add_argument("--poloidal", default=None, help="xhermes poloidal selector name.")
    p_set.add_argument("--x", default=None, help="Radial index spec (e.g. '37' or '2:10').")
    p_set.add_argument("--y", default=None, help="Poloidal index spec (e.g. '100:106').")
    p_set.add_argument(
        "--expr",
        default=None,
        help="Boolean expression over existing masks using &, |, ^, -, ~.",
    )
    guard_group = p_set.add_mutually_exclusive_group()
    guard_group.add_argument(
        "--guards", dest="guards", action="store_true", default=None, help="Allow guard cells."
    )
    guard_group.add_argument(
        "--no-guards", dest="guards", action="store_false", help="Zero guard cells."
    )
    p_set.add_argument(
        "--exact-name",
        action="store_true",
        help="Write exact variable name without adding 'region_' prefix (e.g. is_pump).",
    )
    p_set.add_argument("--description", default="", help="Optional text description.")
    p_set.add_argument(
        "-o", "--output", default=None, help="Write to a new grid file instead of in place."
    )
    p_set.add_argument(
        "--overwrite", action="store_true", help="Replace an existing annotation."
    )
    p_set.set_defaults(func=_cmd_set)

    # pick
    p_pick = sub.add_parser(
        "pick", help="Open the interactive Matplotlib poloidal and logical picker."
    )
    p_pick.add_argument("grid", help="Path to NetCDF grid file.")
    p_pick.add_argument("name", help="Annotation name to create or edit.")
    p_pick.add_argument(
        "--exact-name",
        action="store_true",
        help="Use exact variable name without 'region_' prefix (e.g. is_pump).",
    )
    p_pick.add_argument(
        "--guards", action="store_true", help="Unlock guard cells for interactive editing."
    )
    p_pick.add_argument("--description", default="", help="Optional text description.")
    p_pick.add_argument(
        "-o", "--output", default=None, help="Save to a new grid file instead of in place."
    )
    p_pick.set_defaults(func=_cmd_pick)

    # remove
    p_rm = sub.add_parser("remove", help="Remove an annotation and its scalar volume.")
    p_rm.add_argument("grid", help="Path to NetCDF grid file.")
    p_rm.add_argument("name", help="Annotation name to remove.")
    p_rm.add_argument(
        "--exact-name", action="store_true", help="Match exact variable name."
    )
    p_rm.add_argument(
        "-o", "--output", default=None, help="Write to a new grid file instead of in place."
    )
    p_rm.set_defaults(func=_cmd_remove)

    # export
    p_exp = sub.add_parser(
        "export", help="Export all grid annotations to a JSON specification."
    )
    p_exp.add_argument("grid", help="Path to NetCDF grid file.")
    p_exp.add_argument(
        "-o", "--output", default=None, help="JSON output path (default: stdout)."
    )
    p_exp.set_defaults(func=_cmd_export)

    # apply
    p_app = sub.add_parser(
        "apply", help="Apply a JSON annotation specification onto a grid file."
    )
    p_app.add_argument("grid", help="Path to NetCDF grid file.")
    p_app.add_argument("spec", help="Path to JSON annotation specification.")
    p_app.add_argument(
        "-o", "--output", default=None, help="Write to a new grid file instead of in place."
    )
    p_app.add_argument(
        "--overwrite", action="store_true", help="Replace existing annotations."
    )
    p_app.set_defaults(func=_cmd_apply)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
