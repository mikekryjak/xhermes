from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, LassoSelector, RadioButtons, RectangleSelector
import numpy as np

from .annotations import (
    compute_cell_volumes,
    domain_cell_mask,
    load_annotation_masks,
    mask_to_cells,
    resolve_annotation_name,
    set_annotation,
)
from .load import HypnotoadGrid
from .plotting import build_poloidal_vertices

_COLOR_DOMAIN = np.array([1.0, 1.0, 1.0, 1.0])
_COLOR_GUARD = np.array([0.86, 0.86, 0.86, 1.0])
_COLOR_REF = np.array([0.85, 0.93, 1.0, 1.0])
_COLOR_SELECTED = np.array([0.92, 0.16, 0.45, 1.0])


class GridAnnotationPicker:
    """Interactive dual-view Matplotlib picker for editing a 2D grid annotation mask."""

    MODES = ("Click", "Box +", "Box -", "Lasso +", "Lasso -")

    def __init__(
        self,
        gridfilepath: str | Path,
        name: str,
        *,
        output: str | Path | None = None,
        exact_name: bool = False,
        allow_guards: bool = False,
        description: str = "",
        show_wall: bool = True,
        show_separatrix: bool = True,
        show_reference: bool = True,
        figsize: tuple[float, float] = (12.0, 6.5),
    ) -> None:
        self.gridfilepath = Path(gridfilepath)
        self.output = Path(output) if output is not None else self.gridfilepath
        self.exact_name = bool(exact_name)
        self.var_name = resolve_annotation_name(name, exact_name=self.exact_name)
        self.allow_guards = bool(allow_guards)
        self.description = description
        self.show_wall = show_wall
        self.show_separatrix = show_separatrix
        self.show_reference = show_reference

        self.grid = HypnotoadGrid(str(self.gridfilepath))
        m = self.grid.metadata
        self.nx = int(m["nxg"])
        self.ny = int(m["nyg"])
        self.dom_mask = domain_cell_mask(self.grid)
        self.dv = compute_cell_volumes(self.grid)
        self.R = np.asarray(self.grid["Rxy"], dtype=np.float64)
        self.Z = np.asarray(self.grid["Zxy"], dtype=np.float64)

        existing = load_annotation_masks(self.gridfilepath)
        if self.var_name in existing:
            self.mask = existing[self.var_name] > 0.5
        else:
            self.mask = np.zeros((self.nx, self.ny), dtype=bool)
        if not self.allow_guards:
            self.mask &= self.dom_mask

        self.ref_mask = np.zeros((self.nx, self.ny), dtype=bool)
        if self.show_reference:
            for other_name, other_arr in existing.items():
                if other_name != self.var_name:
                    self.ref_mask |= other_arr > 0.5

        self._history: list[np.ndarray] = []
        self.mode: str = "Click"
        self.saved: bool = False
        self._hover_text: str = ""

        self._has_corners = "Rxy_lower_right_corners" in self.grid.keys()
        if self._has_corners:
            self._verts = build_poloidal_vertices(self.grid)
            self._rmin = self._verts[..., 0].min(axis=2)
            self._rmax = self._verts[..., 0].max(axis=2)
            self._zmin = self._verts[..., 1].min(axis=2)
            self._zmax = self._verts[..., 1].max(axis=2)
        else:
            self._verts = None

        self._build_figure(figsize)

    def _build_figure(self, figsize: tuple[float, float]) -> None:
        self.fig = plt.figure(figsize=figsize)
        gs = self.fig.add_gridspec(
            2,
            2,
            height_ratios=[1.0, 0.14],
            width_ratios=[1.15, 1.0],
            hspace=0.22,
            wspace=0.18,
            left=0.06,
            right=0.97,
            top=0.89,
            bottom=0.04,
        )
        self.ax_log = self.fig.add_subplot(gs[0, 0])
        self.ax_pol = self.fig.add_subplot(gs[0, 1])

        rgba = self._compute_rgba()

        # Logical panel (Y horizontal, X vertical)
        self._img_log = self.ax_log.imshow(
            rgba, origin="lower", aspect="auto", interpolation="nearest"
        )
        m = self.grid.metadata
        if self.show_separatrix:
            self.ax_log.axhline(m["ixseps1g"] - 0.5, color="black", lw=1.0, ls="--")
            if "single-null" not in m["topology"] and m["ixseps2g"] != m["ixseps1g"]:
                self.ax_log.axhline(m["ixseps2g"] - 0.5, color="black", lw=0.8, ls=":")
        self.ax_log.set_xlabel("Y index (poloidal)")
        self.ax_log.set_ylabel("X index (radial)")
        self.ax_log.set_title("Logical grid")

        # Poloidal panel
        if self._has_corners:
            self._polys_pol = mpl.collections.PolyCollection(
                self._verts.reshape(-1, 4, 2),
                facecolors=rgba.reshape(-1, 4),
                edgecolors=(0.2, 0.2, 0.2, 0.35),
                linewidths=0.15,
                antialiaseds=True,
            )
            self.ax_pol.add_collection(self._polys_pol)
            self.ax_pol.set_xlim(self._verts[..., 0].min(), self._verts[..., 0].max())
            self.ax_pol.set_ylim(self._verts[..., 1].min(), self._verts[..., 1].max())
            self._scatter_pol = None
        else:
            self._polys_pol = None
            self._scatter_pol = self.ax_pol.scatter(
                self.R.ravel(), self.Z.ravel(), c=rgba.reshape(-1, 4), s=10
            )

        if self.show_separatrix:
            self.ax_pol.plot(
                self.R[m["ixseps1g"], :],
                self.Z[m["ixseps1g"], :],
                color="black",
                lw=0.8,
                ls="--",
                alpha=0.7,
            )
        if (
            self.show_wall
            and "closed_wall_R" in self.grid.keys()
            and "closed_wall_Z" in self.grid.keys()
        ):
            self.ax_pol.plot(
                np.asarray(self.grid["closed_wall_R"], dtype=np.float64),
                np.asarray(self.grid["closed_wall_Z"], dtype=np.float64),
                color="black",
                lw=1.2,
            )
        self.ax_pol.set_aspect("equal", adjustable="box")
        self.ax_pol.set_xlabel("R [m]")
        self.ax_pol.set_ylabel("Z [m]")
        self.ax_pol.set_title("Poloidal grid")

        # Control bar
        ctrl_gs = gs[1, :].subgridspec(1, 4, width_ratios=[2.2, 0.7, 0.7, 0.9], wspace=0.18)
        self._ax_mode = self.fig.add_subplot(ctrl_gs[0, 0])
        self._ax_undo = self.fig.add_subplot(ctrl_gs[0, 1])
        self._ax_clear = self.fig.add_subplot(ctrl_gs[0, 2])
        self._ax_save = self.fig.add_subplot(ctrl_gs[0, 3])

        self._radio_mode = RadioButtons(self._ax_mode, self.MODES, active=0)
        self._radio_mode.on_clicked(self.set_mode)
        self._btn_undo = Button(self._ax_undo, "Undo")
        self._btn_undo.on_clicked(lambda _evt: self.undo())
        self._btn_clear = Button(self._ax_clear, "Clear")
        self._btn_clear.on_clicked(lambda _evt: self.clear())
        self._btn_save = Button(self._ax_save, "Save")
        self._btn_save.on_clicked(lambda _evt: self.save())

        # Box and lasso selectors on both panels (disabled until selected)
        self._rect_log = RectangleSelector(
            self.ax_log,
            lambda e1, e2: self._on_rect("logical", e1, e2),
            useblit=False,
            interactive=False,
        )
        self._rect_pol = RectangleSelector(
            self.ax_pol,
            lambda e1, e2: self._on_rect("poloidal", e1, e2),
            useblit=False,
            interactive=False,
        )
        self._lasso_log = LassoSelector(
            self.ax_log,
            lambda verts: self._on_lasso("logical", verts),
            useblit=False,
        )
        self._lasso_pol = LassoSelector(
            self.ax_pol,
            lambda verts: self._on_lasso("poloidal", verts),
            useblit=False,
        )
        self._sync_selector_widgets()

        self._cid_click = self.fig.canvas.mpl_connect(
            "button_press_event", self._on_click
        )
        self._cid_move = self.fig.canvas.mpl_connect(
            "motion_notify_event", self._on_hover
        )

        self._status = self.fig.suptitle("", fontsize=10)
        self._update_status()

    def _compute_rgba(self) -> np.ndarray:
        rgba = np.empty((self.nx, self.ny, 4), dtype=np.float64)
        rgba[:] = _COLOR_DOMAIN
        rgba[~self.dom_mask] = _COLOR_GUARD
        if self.show_reference:
            rgba[self.ref_mask & self.dom_mask] = _COLOR_REF
        rgba[self.mask] = _COLOR_SELECTED
        return rgba

    def _redraw(self) -> None:
        rgba = self._compute_rgba()
        self._img_log.set_data(rgba)
        if self._polys_pol is not None:
            self._polys_pol.set_facecolor(rgba.reshape(-1, 4))
        elif self._scatter_pol is not None:
            self._scatter_pol.set_facecolors(rgba.reshape(-1, 4))
        self._update_status()
        self.fig.canvas.draw_idle()

    def _update_status(self) -> None:
        n_cells = int(np.count_nonzero(self.mask))
        vol = float(np.sum(self.dv[self.mask & self.dom_mask]))
        guard_txt = "guards=on" if self.allow_guards else "guards=locked"
        save_txt = " [SAVED]" if self.saved else ""
        hover = f" | {self._hover_text}" if self._hover_text else ""
        self._status.set_text(
            f"{self.var_name} | {n_cells} cells | vol={vol:.4g} m^3 | "
            f"mode={self.mode} | {guard_txt}{save_txt}{hover}"
        )

    def _toolbar_active(self) -> bool:
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        return bool(toolbar is not None and getattr(toolbar, "mode", ""))

    def _sync_selector_widgets(self) -> None:
        is_box = self.mode in ("Box +", "Box -")
        is_lasso = self.mode in ("Lasso +", "Lasso -")
        self._rect_log.set_active(is_box)
        self._rect_pol.set_active(is_box)
        self._lasso_log.set_active(is_lasso)
        self._lasso_pol.set_active(is_lasso)

    def _push_history(self) -> None:
        self._history.append(self.mask.copy())
        self.saved = False

    def set_mode(self, mode: str) -> None:
        """Switch editing tool mode."""
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {self.MODES}.")
        self.mode = mode
        self._sync_selector_widgets()
        self._update_status()
        self.fig.canvas.draw_idle()

    def find_poloidal_cell(self, r: float, z: float) -> tuple[int, int] | None:
        """Return (ix, iy) for the poloidal cell containing (r, z), or None."""
        if self._has_corners:
            hits = np.argwhere(
                (r >= self._rmin)
                & (r <= self._rmax)
                & (z >= self._zmin)
                & (z <= self._zmax)
            )
            containing: list[tuple[int, int]] = []
            for ix, iy in hits:
                poly = MplPath(self._verts[ix, iy])
                if poly.contains_point((r, z), radius=1e-12):
                    containing.append((int(ix), int(iy)))
            candidates = containing if containing else [(int(ix), int(iy)) for ix, iy in hits]
            if not candidates:
                return None
            if not self.allow_guards:
                dom_candidates = [c for c in candidates if self.dom_mask[c]]
                if dom_candidates:
                    candidates = dom_candidates
            best = min(
                candidates,
                key=lambda c: (self.R[c] - r) ** 2 + (self.Z[c] - z) ** 2,
            )
            return best

        dists = (self.R - r) ** 2 + (self.Z - z) ** 2
        idx = np.unravel_index(int(np.argmin(dists)), dists.shape)
        return int(idx[0]), int(idx[1])

    def find_logical_cell(self, xdata: float, ydata: float) -> tuple[int, int] | None:
        """Return (ix, iy) for a click on the logical panel, or None if out of bounds."""
        iy = int(round(xdata))
        ix = int(round(ydata))
        if 0 <= ix < self.nx and 0 <= iy < self.ny:
            return ix, iy
        return None

    def toggle_cell(self, ix: int, iy: int) -> bool:
        """Toggle a single cell if editable; return True if mask changed."""
        if not (0 <= ix < self.nx and 0 <= iy < self.ny):
            return False
        if not self.allow_guards and not self.dom_mask[ix, iy]:
            return False
        self._push_history()
        self.mask[ix, iy] = not self.mask[ix, iy]
        self._redraw()
        return True

    def apply_box(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        *,
        panel: str,
        add: bool = True,
    ) -> int:
        """Add or erase all editable cells inside a box on 'logical' or 'poloidal'."""
        xmin, xmax = min(x0, x1), max(x0, x1)
        ymin, ymax = min(y0, y1), max(y0, y1)

        if panel == "logical":
            yy, xx = np.meshgrid(np.arange(self.ny), np.arange(self.nx))
            selected = (yy >= xmin) & (yy <= xmax) & (xx >= ymin) & (xx <= ymax)
        elif panel == "poloidal":
            selected = (
                (self.R >= xmin)
                & (self.R <= xmax)
                & (self.Z >= ymin)
                & (self.Z <= ymax)
            )
        else:
            raise ValueError(f"Unknown panel '{panel}'.")

        if not self.allow_guards:
            selected &= self.dom_mask

        count = int(np.count_nonzero(selected))
        if count == 0:
            return 0
        self._push_history()
        self.mask[selected] = bool(add)
        self._redraw()
        return count

    def apply_lasso(
        self,
        verts: list[tuple[float, float]] | np.ndarray,
        *,
        panel: str,
        add: bool = True,
    ) -> int:
        """Add or erase all editable cells inside a lasso polygon."""
        if len(verts) < 3:
            return 0
        path = MplPath(verts)

        if panel == "logical":
            yy, xx = np.meshgrid(np.arange(self.ny), np.arange(self.nx))
            pts = np.column_stack([yy.ravel(), xx.ravel()])
        elif panel == "poloidal":
            pts = np.column_stack([self.R.ravel(), self.Z.ravel()])
        else:
            raise ValueError(f"Unknown panel '{panel}'.")

        selected = path.contains_points(pts).reshape(self.nx, self.ny)
        if not self.allow_guards:
            selected &= self.dom_mask

        count = int(np.count_nonzero(selected))
        if count == 0:
            return 0
        self._push_history()
        self.mask[selected] = bool(add)
        self._redraw()
        return count

    def undo(self) -> bool:
        """Undo the most recent edit."""
        if not self._history:
            return False
        self.mask = self._history.pop()
        self.saved = False
        self._redraw()
        return True

    def clear(self) -> None:
        """Clear all selected cells."""
        if not np.any(self.mask):
            return
        self._push_history()
        self.mask[:] = False
        self._redraw()

    def get_mask(self) -> np.ndarray:
        """Return a copy of the current 0/1 float64 mask."""
        return self.mask.astype(np.float64)

    def save(self):
        """Write the current mask atomically to disk and return its AnnotationInfo."""
        recipe = {"type": "cells", "cells": mask_to_cells(self.mask)}
        info = set_annotation(
            self.gridfilepath,
            self.var_name,
            self.get_mask(),
            output=self.output,
            overwrite=True,
            exact_name=True,
            guards=self.allow_guards,
            description=self.description,
            recipe=recipe,
        )
        # Keep subsequent saves pointing at the written output file
        self.gridfilepath = self.output
        self.saved = True
        self._update_status()
        self.fig.canvas.draw_idle()
        return info

    def _on_click(self, event) -> None:
        if self.mode != "Click" or event.button != 1:
            return
        if self._toolbar_active():
            return
        if event.xdata is None or event.ydata is None:
            return
        if event.inaxes is self.ax_log:
            cell = self.find_logical_cell(event.xdata, event.ydata)
        elif event.inaxes is self.ax_pol:
            cell = self.find_poloidal_cell(event.xdata, event.ydata)
        else:
            return
        if cell is not None:
            self.toggle_cell(*cell)

    def _on_rect(self, panel: str, eclick, erelease) -> None:
        if self._toolbar_active():
            return
        if None in (eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata):
            return
        add = self.mode == "Box +"
        self.apply_box(
            eclick.xdata,
            erelease.xdata,
            eclick.ydata,
            erelease.ydata,
            panel=panel,
            add=add,
        )

    def _on_lasso(self, panel: str, verts) -> None:
        if self._toolbar_active():
            return
        add = self.mode == "Lasso +"
        self.apply_lasso(verts, panel=panel, add=add)

    def _on_hover(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        if event.inaxes is self.ax_log:
            cell = self.find_logical_cell(event.xdata, event.ydata)
        elif event.inaxes is self.ax_pol:
            cell = self.find_poloidal_cell(event.xdata, event.ydata)
        else:
            return
        if cell is None:
            return
        ix, iy = cell
        self._hover_text = (
            f"x={ix}, y={iy}, R={self.R[ix, iy]:.3f} m, Z={self.Z[ix, iy]:.3f} m"
        )
        self._update_status()
        self.fig.canvas.draw_idle()

    def show(self) -> None:
        """Display the interactive picker window."""
        plt.show()


def pick_annotation(
    gridfilepath: str | Path,
    name: str,
    *,
    output: str | Path | None = None,
    exact_name: bool = False,
    allow_guards: bool = False,
    description: str = "",
    show: bool = True,
) -> GridAnnotationPicker:
    """Launch the interactive Matplotlib dual-view picker for a grid annotation."""
    picker = GridAnnotationPicker(
        gridfilepath,
        name,
        output=output,
        exact_name=exact_name,
        allow_guards=allow_guards,
        description=description,
    )
    if show:
        picker.show()
    return picker
