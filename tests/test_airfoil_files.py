"""Reading airfoil coordinate files."""

import math

import numpy as np
import pytest

from flowforge.core import (
    AirfoilFileError,
    E,
    analytic_bodies,
    body_geometry,
    lift_curves,
    naca_alpha0,
    naca_unit,
    outline_alpha0,
    parse_airfoil_dat,
)
from flowforge.core.airfoil_files import _sharpest_corner


def selig(points, name="test airfoil"):
    return name + "\n" + "\n".join(f"{x:.6f}  {y:.6f}" for x, y in points) + "\n"


def lednicer(points, name="test airfoil", counts=True):
    i = int(np.argmin(points[:, 0]))
    upper, lower = points[: i + 1][::-1], np.vstack([points[i:], points[:1]])
    f = lambda p: "\n".join(f"{x:.6f} {y:.6f}" for x, y in p)  # noqa: E731
    head = f" {len(upper):.0f}. {len(lower):.0f}.\n\n" if counts else ""
    return f"{name}\n{head}{f(upper)}\n\n{f(lower)}\n"


def deviation(points, reference):
    d = np.hypot(points[:, None, 0] - reference[None, :, 0], points[:, None, 1] - reference[None, :, 1])
    return d.min(axis=1).max()


@pytest.fixture(scope="module")
def naca4412():
    return naca_unit("4412", 120)


def test_selig_round_trip(naca4412):
    r = parse_airfoil_dat(selig(naca4412, "NACA 4412 test (Selig)"))
    assert r["fmt"] == "Selig" and r["name"] == "NACA 4412 test"
    assert deviation(r["pts"], naca4412 - [0.5, 0]) < 1e-3
    assert r["tc"] == pytest.approx(0.12, abs=2e-3) and r["camber"] == pytest.approx(0.04, abs=3e-3)
    assert not any("rotated" in n for n in r["notes"]), "a chord-aligned file must not be rotated"


@pytest.mark.parametrize("counts", [True, False])
def test_lednicer_with_and_without_the_counts_line(counts):
    u = naca_unit("23012", 120)
    r = parse_airfoil_dat(lednicer(u, counts=counts))
    assert r["fmt"] == "Lednicer"
    assert deviation(r["pts"], u - [0.5, 0]) < 1e-3


def test_rotated_scaled_shifted_and_reversed_file_is_normalised(naca4412):
    z = (naca4412[:, 0] + 1j * naca4412[:, 1]) * 100.0 * np.exp(1j * math.radians(23)) + (250 - 40j)
    r = parse_airfoil_dat(selig(np.column_stack([z.real, z.imag])[::-1], "mm, rotated, clockwise"))
    assert r["chord"] == pytest.approx(100, abs=0.1)
    assert deviation(r["pts"], naca4412 - [0.5, 0]) < 6e-3
    assert any("rotated" in n for n in r["notes"])


def test_open_trailing_edge_is_closed_by_extending_the_surfaces():
    th = np.linspace(0, math.pi, 81)
    x = 0.5 * (1 - np.cos(th))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)  # classic open TE
    pts = np.vstack([np.column_stack([x, yt])[::-1], np.column_stack([x, -yt])[1:]])
    r = parse_airfoil_dat(selig(pts))
    assert any("extending both surfaces" in n for n in r["notes"])
    _, angle = _sharpest_corner(r["pts"])
    assert angle < 40, "the closed trailing edge must be a sharp corner or the Kutta condition cannot be applied"


def test_wide_blunt_trailing_edge_is_reported_and_left_alone():
    th = np.linspace(0, math.pi, 81)
    x = 0.5 * (1 - np.cos(th))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4) + 0.05 * x
    pts = np.vstack([np.column_stack([x, yt])[::-1], np.column_stack([x, -yt])[1:]])
    r = parse_airfoil_dat(selig(pts))
    assert any("blunt" in n for n in r["notes"]) and r["gap"] > 0.05


def test_large_files_are_thinned_but_keep_both_ends():
    th = np.linspace(0, math.pi, 1500)
    x = 0.5 * (1 - np.cos(th))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    pts = np.vstack([np.column_stack([x, yt])[::-1], np.column_stack([x, -yt])[1:]])
    r = parse_airfoil_dat(selig(pts))
    assert r["n"] <= 402 and any("thinned" in n for n in r["notes"])
    assert r["pts"][:, 0].min() == pytest.approx(-0.5, abs=1e-3)


def test_headerless_comma_separated_three_column_file(naca4412):
    r = parse_airfoil_dat("\n".join(f"{x:.5f}, {y:.5f}, 0.0" for x, y in naca4412))
    assert r["fmt"] == "Selig" and r["name"] == ""


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello\nthis is not\nan airfoil\nat all\nreally\nnot\n",
        "x\n1 0\n0.5 0.1\n0 0\n0.5 -0.1\n",
        "t\n" + "\n".join(["nan nan"] * 20),
    ],
    ids=["empty", "prose", "too-short", "nan"],
)
def test_garbage_is_rejected(text):
    with pytest.raises(AirfoilFileError):
        parse_airfoil_dat(text)


def test_outline_that_revisits_a_point_is_rejected(naca4412):
    """The mistake that produced silently wrong lift: closing the outline with the leading-edge point."""
    bad = np.vstack([naca4412, naca4412[np.argmin(naca4412[:, 0])][None, :]])
    with pytest.raises(AirfoilFileError, match="same point twice"):
        parse_airfoil_dat(selig(bad))


def test_outline_that_crosses_itself_is_rejected(naca4412):
    swapped = naca4412.copy()
    swapped[[20, 90]] = swapped[[90, 20]]
    with pytest.raises(AirfoilFileError, match="crosses itself"):
        parse_airfoil_dat(selig(swapped))


@pytest.mark.parametrize("name, code", [("naca4412_selig.dat", "4412"), ("naca23012_lednicer.dat", "23012")])
def test_example_files_give_the_same_lift_as_the_built_in_airfoil(examples_dir, name, code):
    r = parse_airfoil_dat((examples_dir / name).read_text())
    imported = E("panel", 2.0, 0, 0, -6, shape="polygon", pts=tuple(r["pts"].ravel()), npan=160)
    builtin = E("panel", 2.0, 0, 0, -6, shape=f"naca:{code}", npan=160)
    gi = analytic_bodies([E("uniform", 1.0), imported])[0]
    gb = analytic_bodies([E("uniform", 1.0), builtin])[0]
    assert gi["gamma"] / gb["gamma"] == pytest.approx(1.0, abs=5e-3)
    assert gi["alpha"] == pytest.approx(6.0, abs=1e-9), "imported outlines use the body x axis as the chord"
    assert gi["kutta"] and body_geometry(imported)["te"] is not None
    assert math.degrees(outline_alpha0(r["pts"])) == pytest.approx(math.degrees(naca_alpha0(code)), abs=0.1)


def test_imported_airfoil_gets_a_thin_airfoil_curve(examples_dir):
    r = parse_airfoil_dat((examples_dir / "naca4412_selig.dat").read_text())
    el = E("panel", 2.0, 0, 0, -6, shape="polygon", pts=tuple(r["pts"].ravel()), npan=100)
    res = lift_curves([E("uniform", 1.0), el], 1, np.arange(-6, 10.5, 2.0))
    assert any(k.startswith("Thin") for k in res["curves"])


def test_open_trailing_edge_example_lifts_like_the_closed_airfoil(examples_dir):
    r = parse_airfoil_dat((examples_dir / "naca0012_open_te_selig.dat").read_text())
    pts = tuple(r["pts"].ravel())
    lift = lambda a: analytic_bodies(  # noqa: E731
        [E("uniform", 1.0), E("panel", 1.0, 0, 0, -a, shape="polygon", pts=pts, npan=160)]
    )[0]["cl_kj"]
    closed = analytic_bodies([E("uniform", 1.0), E("panel", 1.0, 0, 0, -5, shape="naca:0012", npan=160)])[0]["cl_kj"]
    assert abs(lift(0)) < 1e-3
    assert lift(5) / closed == pytest.approx(1.0, abs=0.03)
