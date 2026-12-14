from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

from xhermes.cli import main

from test_annotations import make_synthetic_grid


def test_cli_full_workflow(tmp_path, capsys):
    grid = make_synthetic_grid(tmp_path / "cli_grid.nc", topology="cdn")

    # init
    assert main(["init", str(grid)]) == 0
    out = capsys.readouterr().out
    assert "region_core" in out
    assert "region_omp_sep" in out

    # list table and JSON
    assert main(["list", str(grid)]) == 0
    out = capsys.readouterr().out
    assert "connected-double-null" in out
    assert "region_sol_boundary" in out

    assert main(["list", str(grid), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["topology"] == "connected-double-null"
    assert any(a["name"] == "region_core" for a in payload["annotations"])

    # set via indices, selector, expression, and exact-name
    assert (
        main(
            [
                "set",
                str(grid),
                "puff1",
                "--x",
                "9",
                "--y",
                "4:7",
                "--description",
                "Outer puff",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "set",
                str(grid),
                "is_pump",
                "--exact-name",
                "--radial",
                "boundary_xup",
                "--poloidal",
                "outer_lower_divertor",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "set",
                str(grid),
                "wall_no_pump",
                "--expr",
                "sol_boundary - is_pump",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Overwrite without --overwrite fails cleanly with exit code 1
    assert main(["set", str(grid), "puff1", "--x", "9", "--y", "4:8"]) == 1
    err = capsys.readouterr().err
    assert "already exists" in err

    # Geometry overwrite fails cleanly with exit code 1
    assert (
        main(
            [
                "set",
                str(grid),
                "Rxy",
                "--exact-name",
                "--overwrite",
                "--x",
                "5",
                "--y",
                "5",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "non-annotation" in err

    # plot headless to PNG
    png_path = tmp_path / "annotations.png"
    assert (
        main(
            [
                "plot",
                str(grid),
                "region_puff1",
                "is_pump",
                "--no-show",
                "--save",
                str(png_path),
            ]
        )
        == 0
    )
    assert png_path.exists() and png_path.stat().st_size > 0

    # export and apply onto a fresh grid copy
    spec_path = tmp_path / "exported.json"
    assert main(["export", str(grid), "-o", str(spec_path)]) == 0
    assert spec_path.exists()

    fresh = make_synthetic_grid(tmp_path / "fresh.nc", topology="cdn")
    assert main(["apply", str(fresh), str(spec_path)]) == 0
    capsys.readouterr()

    assert main(["list", str(fresh), "--json"]) == 0
    fresh_payload = json.loads(capsys.readouterr().out)
    fresh_names = {a["name"] for a in fresh_payload["annotations"]}
    assert {"region_core", "region_puff1", "is_pump", "region_wall_no_pump"}.issubset(
        fresh_names
    )

    # remove
    assert main(["remove", str(fresh), "puff1"]) == 0
    capsys.readouterr()
    assert main(["list", str(fresh), "--json"]) == 0
    after_rm = json.loads(capsys.readouterr().out)
    assert all(a["name"] != "region_puff1" for a in after_rm["annotations"])
