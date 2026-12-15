import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .selectors import selector_2d, selector_poloidal


def _resolve_rz_names(ds):
    if "Rxy" in ds.keys():
        return "Rxy", "Zxy"
    if "R" in ds.keys():
        return "R", "Z"
    raise KeyError("RZ coordinates not found in dataset")


def build_poloidal_vertices(ds):
    """Build a vectorised (Nx, Ny, 4, 2) array of cell corner polygons in (R, Z)."""
    if "Rxy_lower_right_corners" not in ds.keys():
        raise ValueError("Cell corners not present in mesh, cannot do polygon plot")

    r_corners = np.stack(
        [
            np.asarray(ds["Rxy_lower_left_corners"], dtype=np.float64),
            np.asarray(ds["Rxy_lower_right_corners"], dtype=np.float64),
            np.asarray(ds["Rxy_upper_right_corners"], dtype=np.float64),
            np.asarray(ds["Rxy_upper_left_corners"], dtype=np.float64),
        ],
        axis=-1,
    )
    z_corners = np.stack(
        [
            np.asarray(ds["Zxy_lower_left_corners"], dtype=np.float64),
            np.asarray(ds["Zxy_lower_right_corners"], dtype=np.float64),
            np.asarray(ds["Zxy_upper_right_corners"], dtype=np.float64),
            np.asarray(ds["Zxy_upper_left_corners"], dtype=np.float64),
        ],
        axis=-1,
    )
    return np.stack([r_corners, z_corners], axis=-1)


def _draw_logical_mesh(
    ax,
    ds,
    rgba,
    *,
    linecolor="black",
    linewidth=0.2,
):
    """Draw an ``(nxg, nyg, 4)`` RGBA grid with cell edges (X horizontal, Y vertical)."""
    nx, ny = rgba.shape[:2]
    x_edges = np.arange(nx + 1, dtype=np.float64) - 0.5
    y_edges = np.arange(ny + 1, dtype=np.float64) - 0.5
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        np.transpose(rgba, (1, 0, 2)),
        edgecolors=linecolor,
        linewidths=linewidth,
        antialiased=True,
    )
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xlabel("X index")
    ax.set_ylabel("Y index")
    ax.set_title("Logical grid")
    ax.grid(False)
    return mesh


def _draw_poloidal_mesh(
    ax,
    ds,
    rgba,
    *,
    linecolor=(0.2, 0.2, 0.2, 0.35),
    linewidth=0.15,
    scatter_size=8,
):
    """Draw an ``(nxg, nyg, 4)`` RGBA grid in poloidal ``(R, Z)`` space."""
    Rname, Zname = _resolve_rz_names(ds)
    R = np.asarray(ds[Rname], dtype=np.float64)
    Z = np.asarray(ds[Zname], dtype=np.float64)
    if "Rxy_lower_right_corners" in ds.keys():
        verts = build_poloidal_vertices(ds)
        polys = mpl.collections.PolyCollection(
            verts.reshape(-1, 4, 2),
            facecolors=rgba.reshape(-1, 4),
            edgecolors=linecolor,
            linewidths=linewidth,
            antialiaseds=True,
        )
        ax.add_collection(polys)
        ax.set_xlim(verts[..., 0].min(), verts[..., 0].max())
        ax.set_ylim(verts[..., 1].min(), verts[..., 1].max())
        scatter = None
    else:
        verts = None
        polys = None
        scatter = ax.scatter(
            R.ravel(), Z.ravel(), c=rgba.reshape(-1, 4), s=scatter_size
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title("Poloidal grid")
    ax.grid(False)
    return polys, scatter, verts


def _draw_separatrix(ax, ds, mode):
    """Overlay primary (and secondary for double-null) separatrix lines without branch jumps."""
    m = ds.metadata
    is_dn = "single-null" not in m["topology"]
    has_sep2 = is_dn and m["ixseps2g"] != m["ixseps1g"]

    if mode == "logical":
        ax.axvline(m["ixseps1g"] - 0.5, color="black", lw=1.0, ls="--")
        if has_sep2:
            ax.axvline(m["ixseps2g"] - 0.5, color="black", lw=0.8, ls=":")
        return

    Rname, Zname = _resolve_rz_names(ds)
    R = np.asarray(ds[Rname], dtype=np.float64)
    Z = np.asarray(ds[Zname], dtype=np.float64)
    if is_dn:
        branches = [
            selector_poloidal(ds, "inner_sol"),
            selector_poloidal(ds, "outer_sol"),
        ]
    else:
        branches = [selector_poloidal(ds, "sol")]

    for br in branches:
        ax.plot(
            R[m["ixseps1g"], br],
            Z[m["ixseps1g"], br],
            color="black",
            lw=0.9,
            ls="--",
            alpha=0.75,
        )
        if has_sep2:
            ax.plot(
                R[m["ixseps2g"], br],
                Z[m["ixseps2g"], br],
                color="black",
                lw=0.8,
                ls=":",
                alpha=0.75,
            )


def _draw_wall(ax, ds):
    """Overlay the closed wall contour in poloidal space when present."""
    if "closed_wall_R" in ds.keys() and "closed_wall_Z" in ds.keys():
        ax.plot(
            np.asarray(ds["closed_wall_R"], dtype=np.float64),
            np.asarray(ds["closed_wall_Z"], dtype=np.float64),
            color="black",
            lw=1.2,
            label="Wall",
        )


def plot_selection(
    ds,
    radial_region=None,
    poloidal_region=None,
    custom_selection=None,
    dpi=150,
    title="",
    axes=None,
):
    """
    Visualises selected grid region over a logical and poloidal grid plot.
    Takes the name of the poloidal and radial regions and passes them to slice_2d.
    Alternatively, can use a custom selection tuple compatible with NumPy 2D indexing.

    Parameters
    ds : dict-like
        Either a Hermes-3 results dataset or a HypnotoadGrid object. Needs to have
        metadata with region boundaries, and Rxy, Zxy and their corner coordinates
        as keys.
    poloidal_region : str, optional
        Name of the poloidal region to select (see xhermes.selectors.get_poloidal_slices for options).
        If None, please pass a custom_selection, which should be a tuple of (radial_sel, poloidal_sel)
        compatible with NumPy 2D indexing.
    radial_region : str, optional
        Name of the radial region to select (e.g., "domain", "domain_guards", "inner_boundary",
        "inner_guard", "outer_boundary", "outer_guard").
        If None, please pass a custom_selection, which should be a tuple of (radial_sel, poloidal_sel)
        compatible with NumPy 2D indexing.
    custom_selection : tuple of (radial_sel, poloidal_sel), optional
        If poloidal_region or radial_region are None, you can pass a custom selection tuple compatible
        with NumPy 2D indexing.
    dpi : int, optional
        Dots per inch for the figure. Higher values give better quality but larger file size.
    title : str, optional
        Title for the figure. Default is an empty string.
    """

    if custom_selection is None:
        if poloidal_region is None and radial_region is None:
            raise ValueError(
                "Must provide both poloidal_region and radial_region, or pass custom_selection."
            )
        if poloidal_region is None or radial_region is None:
            raise ValueError(
                "poloidal_region and radial_region must be provided together."
            )
    else:
        if poloidal_region is not None or radial_region is not None:
            raise ValueError(
                "Pass either poloidal_region/radial_region or custom_selection, not both."
            )
        if (
            not isinstance(custom_selection, (tuple, list))
            or len(custom_selection) != 2
        ):
            raise ValueError(
                "custom_selection must be a 2-item tuple/list of (radial_sel, poloidal_sel)."
            )

    if custom_selection is not None:
        selection = custom_selection
    else:
        selection = selector_2d(ds, radial_region, poloidal_region)

    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(6, 4), dpi=dpi)
        own_fig = True
    else:
        if len(axes) != 2 or any(not hasattr(axis, "get_figure") for axis in axes):
            raise ValueError("axes must contain exactly two matplotlib Axes objects.")
        fig = axes[0].get_figure()
        own_fig = False

    plot_grid(ds, mode="logical", selection=selection, ax=axes[0])
    plot_grid(ds, mode="poloidal", selection=selection, ax=axes[1], legend=False)
    axes[0].set_title("Logical grid")
    axes[1].set_title("Poloidal grid")
    if own_fig:
        fig.tight_layout()
        fig.suptitle(title, y=1.03)
        plt.show()


def plot_grid(
    ds,
    selection=None,
    mode="logical",
    ax=None,
    xlim=(None, None),
    ylim=(None, None),
    plot_region_boundaries=True,
    plot_regions=False,
    legend=True,
    title="",
    linecolor="black",
    linewidth=0.05,
):
    """
    Create a 2D polygon plot of a Hermes-3 grid

    Parameters
    ----------
    ds : dict-like
        Either a Hermes-3 results dataset or a HypnotoadGrid object. Needs to have
        metadata with region boundaries, and Rxy, Zxy and their corner coordinates
        as keys.
    selection : (radial_sel, poloidal_sel)
        Two-element tuple of int or slice specifying the row and column
        selectors, compatible with NumPy 2D indexing.
    mode : "logical" shows grid in index space. "poloidal" shows R,Z space.
    ax : matplotlib.axes.Axes, optional
        The axes on which to plot. If None, a new figure and axes will be created
    xlim : tuple, optional
        Limits for the x-axis (R). Default is (None, None) which means automatic
    ylim : tuple, optional
        Limits for the y-axis (Z). Default is (None, None) which means automatic
    linecolor : str, optional
        Color of the grid lines. Default is 'k' (black).
    linewidth : float, optional
        Width of the grid lines. Default is 0.3.
    """

    # If reading a results dataset with time, select last time slice
    if hasattr(ds, "coords"):
        if "t" in ds.sizes:
            ds = ds.isel(t=-1)

    m = ds.metadata

    if ax is None:
        fig, ax = plt.subplots()

    # Marker size for selection plot
    ms_selection = 3

    ax.set_title(title)

    cmap = mpl.colors.ListedColormap([
        "white",
        "coral",
        "limegreen",
        "skyblue",
        "violet",
        "navy",
        "grey",
        "darkslategrey",
        "deeppink",
    ])
    norm = mpl.colors.BoundaryNorm(np.arange(-0.5, cmap.N + 0.5, 1), cmap.N)

    if plot_regions and plot_region_boundaries:
        raise ValueError(
            "Cannot plot both regions and region boundaries at the same time, please choose one or the other."
        )

    def apply_color(color_idx):
        if "single" in ds.metadata["topology"]:
            color_idx[selector_2d(ds, "sol", "sol")] = 1
            color_idx[selector_2d(ds, "sol", "inner_divertor")] = 2
            color_idx[selector_2d(ds, "sol", "outer_divertor")] = 3
            color_idx[selector_2d(ds, "core", "pfr")] = 4
            color_idx[selector_2d(ds, "core", "core")] = 5

        elif "double" in ds.metadata["topology"]:
            color_idx[selector_2d(ds, "sol", "sol")] = 1
            color_idx[selector_2d(ds, "sol", "inner_lower_divertor")] = 2
            color_idx[selector_2d(ds, "sol", "inner_upper_divertor")] = 3
            color_idx[selector_2d(ds, "sol", "outer_upper_divertor")] = 4
            color_idx[selector_2d(ds, "sol", "outer_lower_divertor")] = 5
            color_idx[selector_2d(ds, "core", "pfr")] = 6
            color_idx[selector_2d(ds, "core", "core")] = 7

        else:
            raise ValueError(f"Unknown topology: {ds.metadata['topology']}")

        return color_idx

    # Handle different naming conventions in grid and xBOUT dataset
    Rname, Zname = _resolve_rz_names(ds)

    if mode == "poloidal":
        verts = build_poloidal_vertices(ds)
        Nx, Ny = verts.shape[:2]
        cell_r = verts[..., 0]
        cell_z = verts[..., 1]

        color_idx = np.zeros((Nx, Ny), dtype=int)

        if plot_regions:
            color_idx = apply_color(color_idx)

        if plot_region_boundaries:
            color_idx[:, m["jyseps1_1g"]] = 1
            color_idx[:, m["jyseps1_2g"]] = 2
            color_idx[:, m["jyseps2_1g"]] = 3
            color_idx[:, m["jyseps2_2g"]] = 4
            color_idx[:, m["ny_innerg"]] = 5
            color_idx[m["ixseps1g"], :] = 6
            if "single-null" not in m["topology"]:
                color_idx[m["ixseps2g"], :] = 7

            # Plot selection: color patches deeppink in RZ mode
            if selection is not None:
                color_idx[selection] = 8
                ax.plot(
                    ds[Rname][selection],
                    ds[Zname][selection],
                    label="selection",
                    lw=0,
                    alpha=1,
                    ms=ms_selection / 5,
                    marker="o",
                    c=cmap(8),
                    markeredgecolor="yellow",
                    zorder=100,
                )

            # Plot separatrix
            ax.plot(
                ds[Rname][m["ixseps1g"], :],
                ds[Zname][m["ixseps1g"], :],
                label="ixseps1g",
                lw=0,
                alpha=1,
                ms=2,
                marker=None,
                c=cmap(5),
            )

            if "single-null" not in m["topology"]:
                ax.plot(
                    ds[Rname][m["ixseps2g"], :],
                    ds[Zname][m["ixseps2g"], :],
                    label="ixseps2g",
                    lw=0,
                    alpha=1,
                    ms=2,
                    marker=None,
                    c=cmap(6),
                )

        colors_flat = color_idx.flatten()

        polys = mpl.collections.PolyCollection(
            verts.reshape(-1, 4, 2),
            alpha=1,
            norm=norm,
            cmap=cmap,
            antialiaseds=True,
            edgecolors=linecolor,
            linewidths=linewidth,
            joinstyle="bevel",
        )

        polys.set_array(colors_flat)
        ax.add_collection(polys)
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylim(cell_z.min(), cell_z.max())
        ax.set_xlim(cell_r.min(), cell_r.max())
        ax.set_xlabel("R [m]")
        ax.set_ylabel("Z [m]")

    elif mode == "logical":
        x = np.array(range(m["nxg"]))
        y = range(m["nyg"])

        X, Y = np.meshgrid(y, x)
        color = np.zeros_like(X)

        if plot_regions:
            color_idx = apply_color(color)

        if plot_region_boundaries:
            color[:, m["jyseps1_1g"]] = 1
            color[:, m["jyseps1_2g"]] = 2
            color[:, m["jyseps2_1g"]] = 3
            color[:, m["jyseps2_2g"]] = 4
            color[:, m["ny_innerg"]] = 5
            color[m["ixseps1g"], :] = 6
            if "single-null" not in m["topology"]:
                color[m["ixseps2g"], :] = 7

        if selection is not None:
            ax.plot(
                Y[selection],
                X[selection],
                label="selection",
                lw=0,
                alpha=1,
                ms=ms_selection,
                marker="o",
                c=cmap(8),
                markeredgecolor="yellow",
                zorder=100,
            )

        ax.pcolormesh(
            Y,
            X,
            color,
            cmap=cmap,
            norm=norm,
            linewidth=linewidth,
            antialiased=True,
            color="k",
        )

        ax.set_xlabel("X index")
        ax.set_ylabel("Y index")

    if plot_region_boundaries:
        legend_handles = [
            mpl.lines.Line2D([0], [0], label="jyseps1_1g", color=cmap(1)),
            mpl.lines.Line2D([0], [0], label="jyseps1_2g", color=cmap(2)),
            mpl.lines.Line2D([0], [0], label="jyseps2_1g", color=cmap(3)),
            mpl.lines.Line2D([0], [0], label="jyseps2_2g", color=cmap(4)),
            mpl.lines.Line2D([0], [0], label="ny_innerg", color=cmap(5)),
            mpl.lines.Line2D([0], [0], label="ixseps1g", color=cmap(6)),
            mpl.lines.Line2D([0], [0], label="ixseps2g", color=cmap(7)),
            mpl.lines.Line2D(
                [0],
                [0],
                label="Selection",
                color=cmap(8),
                marker="o",
                markeredgecolor="yellow",
            ),
        ]

    else:
        if "single" in ds.metadata["topology"]:
            legend_handles = [
                mpl.lines.Line2D([0], [0], label="SOL", color=cmap(1)),
                mpl.lines.Line2D([0], [0], label="Inner divertor", color=cmap(2)),
                mpl.lines.Line2D([0], [0], label="Outer divertor", color=cmap(3)),
                mpl.lines.Line2D([0], [0], label="PFR", color=cmap(4)),
                mpl.lines.Line2D([0], [0], label="Core", color=cmap(5)),
                # mpl.lines.Line2D([0], [0], label="ixseps1g", color=cmap(6)),
                # mpl.lines.Line2D([0], [0], label="ixseps2g", color=cmap(7)),
                mpl.lines.Line2D(
                    [0],
                    [0],
                    label="Selection",
                    color=cmap(8),
                    marker="o",
                    markeredgecolor="yellow",
                ),
            ]

        elif "double" in ds.metadata["topology"]:
            legend_handles = [
                mpl.lines.Line2D([0], [0], label="SOL", color=cmap(1)),
                mpl.lines.Line2D([0], [0], label="Inner divertor", color=cmap(2)),
                mpl.lines.Line2D([0], [0], label="Outer divertor", color=cmap(3)),
                mpl.lines.Line2D([0], [0], label="PFR", color=cmap(4)),
                mpl.lines.Line2D([0], [0], label="Core", color=cmap(5)),
                # mpl.lines.Line2D([0], [0], label="ixseps1g", color=cmap(6)),
                # mpl.lines.Line2D([0], [0], label="ixseps2g", color=cmap(7)),
                mpl.lines.Line2D(
                    [0],
                    [0],
                    label="Selection",
                    color=cmap(8),
                    marker="o",
                    markeredgecolor="yellow",
                ),
            ]

    if legend:
        ax.legend(handles=legend_handles, loc="best", ncols=2, fontsize="xx-small")

    ax.set_axisbelow(True)
    ax.grid(False)

    if xlim != (None, None):
        ax.set_xlim(xlim)
    if ylim != (None, None):
        ax.set_ylim(ylim)

    return ax


def plot_annotations(
    grid_or_path,
    names=None,
    *,
    show_wall=True,
    show_separatrix=True,
    linecolor="black",
    linewidth=0.2,
    save=None,
    show=True,
    dpi=150,
    title=None,
    axes=None,
):
    """Plot one or more grid annotations on side-by-side logical and poloidal views."""
    from .annotations import resolve_annotation_name
    from .load import HypnotoadGrid

    if isinstance(grid_or_path, HypnotoadGrid):
        grid = grid_or_path
    else:
        grid = HypnotoadGrid(str(grid_or_path))

    infos = grid.list_annotations()
    masks = grid.annotation_masks()

    if names is not None:
        if isinstance(names, str):
            names = [names]
        by_name = {info.name: info for info in infos}
        selected = []
        for raw in names:
            if raw in by_name:
                selected.append(by_name[raw])
            else:
                prefixed = resolve_annotation_name(raw, exact_name=False)
                if prefixed in by_name:
                    selected.append(by_name[prefixed])
                else:
                    raise KeyError(
                        f"Annotation '{raw}' not found. Available: {list(by_name.keys())}"
                    )
        infos = selected

    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), dpi=dpi)
        own_fig = True
    else:
        if len(axes) != 2:
            raise ValueError("axes must contain exactly two matplotlib Axes objects.")
        fig = axes[0].get_figure()
        own_fig = False

    ax_log, ax_pol = axes
    m = grid.metadata
    nx, ny = int(m["nxg"]), int(m["nyg"])
    dom_mask = grid.domain_mask

    # Base RGBA grid: white domain cells, light grey guard cells
    rgba = np.ones((nx, ny, 4), dtype=np.float64)
    rgba[~dom_mask] = [0.88, 0.88, 0.88, 1.0]

    palette = plt.get_cmap("tab20")
    legend_handles = []
    if not np.all(dom_mask):
        legend_handles.append(
            mpl.patches.Patch(
                facecolor=(0.88, 0.88, 0.88, 1.0), edgecolor="grey", label="Guard cells"
            )
        )
    for idx, info in enumerate(infos):
        col = np.array(palette(idx % 20))
        active = masks[info.name] > 0.5
        rgba[active] = col
        legend_handles.append(
            mpl.patches.Patch(
                facecolor=col,
                edgecolor="black",
                linewidth=0.4,
                label=f"{info.name} ({info.cell_count} cells, {info.volume:.3g} m^3)",
            )
        )

    _draw_logical_mesh(
        ax_log, grid, rgba, linecolor=linecolor, linewidth=linewidth
    )
    _draw_poloidal_mesh(ax_pol, grid, rgba)

    if show_separatrix:
        _draw_separatrix(ax_log, grid, mode="logical")
        _draw_separatrix(ax_pol, grid, mode="poloidal")
    if show_wall:
        _draw_wall(ax_pol, grid)

    if legend_handles:
        ax_pol.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize="x-small",
            frameon=True,
        )

    if own_fig:
        fig.suptitle(f"Annotations ({len(infos)} shown)" if title is None else title)
        fig.tight_layout()
    elif title is not None:
        fig.suptitle(title)

    if save is not None:
        fig.savefig(str(save), dpi=dpi, bbox_inches="tight")
    if own_fig and show:
        plt.show()

    return fig, axes
