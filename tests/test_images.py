"""Method of images: solid walls and corners."""

import math

import numpy as np
import pytest

from flowforge.core import (
    E,
    corner_matches_wall,
    evaluate,
    image_elements,
    make_scalar_velocity,
    scene_warnings,
    wall_count,
    wall_of,
    wall_side,
)


def normal_velocity_on_ray(scene, apex, angle, r_max=6.0, n=80):
    """Largest |V.n| along the ray from the apex at the given angle (radians)."""
    r = np.linspace(0.05, r_max, n)
    x, y = apex[0] + r * math.cos(angle), apex[1] + r * math.sin(angle)
    _, _, u, v = evaluate(scene, x, y)
    return float(np.abs(-u * math.sin(angle) + v * math.cos(angle)).max())


def vortex_w(gamma, z0, z):
    """Conjugate velocity u - iv of a point vortex."""
    return -1j * gamma / (2 * math.pi * (z - z0))


# ---------------------------------------------------------------- a single wall
@pytest.mark.parametrize("angle", [0.0, 30.0, -75.0, 180.0])
def test_nothing_flows_through_a_wall(angle):
    a = math.radians(angle)
    nx, ny = -math.sin(a), math.cos(a)  # towards the fluid
    ux, uy = math.cos(a), math.sin(a)  # along the wall
    base = (0.3, -0.2)
    at = lambda s, t: (base[0] + s * nx + t * ux, base[1] + s * ny + t * uy)  # noqa: E731
    scene = [
        E("wall", 1, *base, angle),
        E("uniform", 1.0, angle=angle),
        E("source", 3, *at(1.5, 0.7)),
        E("vortex", 2, *at(1.0, -0.9)),
        E("sink", 1.5, *at(2.0, 0.0)),
        E("doublet", 1.2, *at(1.7, 2.0), angle + 40.0),
    ]
    assert normal_velocity_on_ray(scene, base, a) < 1e-12
    assert normal_velocity_on_ray(scene, base, a + math.pi) < 1e-12
    vel = make_scalar_velocity(scene)  # the scalar code path agrees with the vectorised one
    p = at(0.4, 0.2)
    _, _, u, v = evaluate(scene, np.array([p[0]]), np.array([p[1]]))
    assert vel(*p) == pytest.approx((u[0], v[0]), abs=1e-12)


def test_source_and_its_image_closed_form():
    scene = [E("wall", 1, 0, 0, 0), E("source", 5, 0, 1.5)]
    x, y = np.array([1.0, -2.0]), np.array([0.7, 3.0])
    _, _, u, v = evaluate(scene, x, y)
    ue = 5 / (2 * math.pi) * (x / (x**2 + (y - 1.5) ** 2) + x / (x**2 + (y + 1.5) ** 2))
    ve = 5 / (2 * math.pi) * ((y - 1.5) / (x**2 + (y - 1.5) ** 2) + (y + 1.5) / (x**2 + (y + 1.5) ** 2))
    assert np.allclose(u, ue) and np.allclose(v, ve)


def test_vortex_near_a_wall_drifts_at_gamma_over_4_pi_h():
    gamma, h, eps = 5.0, 1.2, 1e-3
    scene = [E("wall", 1, 0, 0, 0), E("vortex", gamma, 0, h)]
    _, _, u, _ = evaluate(scene, np.array([eps]), np.array([h]))
    own = -gamma / (2 * math.pi) * 0.0 / (eps**2)  # the vortex's own u at (eps, h) is 0 (purely vertical)
    assert u[0] - own == pytest.approx(gamma / (4 * math.pi * h), rel=1e-3)


def test_vortex_images_flip_sign_and_doublet_axes_reflect():
    scene = [E("wall", 1, 0, 0, 0), E("vortex", 2.0, 1.0, 1.0), E("doublet", 1.0, 2.0, 1.0, 30.0)]
    vortex_image, doublet_image = image_elements(scene)
    assert (vortex_image.x, vortex_image.y, vortex_image.strength) == pytest.approx((1.0, -1.0, -2.0))
    assert (doublet_image.x, doublet_image.y, doublet_image.angle) == pytest.approx((2.0, -1.0, -30.0))


# ---------------------------------------------------------------- corners
def test_right_angle_corner_vortex_equals_the_four_vortex_formula():
    g, a, b = 5.0, 1.3, 0.8
    scene = [E("wall", 2, 0, 0, 0), E("vortex", g, a, b)]
    assert len(image_elements(scene)) == 3
    pts = np.array([0.5 + 0.9j, 2.0 + 0.3j, 0.2 + 2.0j, 3 + 3j])
    exact = sum(
        vortex_w(s, z0, pts) for s, z0 in ((g, a + 1j * b), (-g, a - 1j * b), (-g, -a + 1j * b), (g, -a - 1j * b))
    )
    _, _, u, v = evaluate(scene, pts.real, pts.imag)
    assert np.allclose(u - 1j * v, exact, atol=1e-12)


@pytest.mark.parametrize("n_wedge", range(1, 9))
@pytest.mark.parametrize("angle", [0.0, 33.0, -140.0])
def test_nothing_flows_through_either_wall_of_a_wedge(n_wedge, angle):
    rng = np.random.default_rng([n_wedge, int(angle) + 200])
    apex, a, width = (0.5, -0.4), math.radians(angle), math.pi / n_wedge
    scene = [E("wall", n_wedge, *apex, angle)]
    for kind, s in (("source", 3.0), ("sink", 1.2), ("vortex", 2.5), ("vortex", -1.5), ("doublet", 1.1)):
        r, f = rng.uniform(0.8, 3.0), rng.uniform(0.2, 0.8)
        th = a + f * width
        scene.append(E(kind, s, apex[0] + r * math.cos(th), apex[1] + r * math.sin(th), rng.uniform(-180, 180)))
    assert len(image_elements(scene)) == 5 * (2 * n_wedge - 1)
    assert normal_velocity_on_ray(scene, apex, a) < 1e-11
    assert normal_velocity_on_ray(scene, apex, a + width) < 1e-11


def test_fluid_region_of_a_wedge():
    scene = [E("wall", 3, 1.0, 2.0, 20.0)]
    w, a = wall_of(scene), math.radians(20.0)
    at = lambda f: (1.0 + 2.0 * math.cos(a + f * math.pi / 3), 2.0 + 2.0 * math.sin(a + f * math.pi / 3))  # noqa: E731
    for fraction, fluid in ((0.1, True), (0.5, True), (0.9, True), (-0.1, False), (1.1, False), (3.0, False)):
        assert (wall_side(w, *at(fraction)) > 0) == fluid


def test_corner_flow_with_n_equal_to_wedge_count_fits_the_wedge_exactly():
    th = math.radians(30.0)
    scene = [
        E("wall", 2, 0, 0, 30.0),
        E("corner", 1.0, 0, 0, 30.0, n=2.0),
        E("source", 2.0, 1.2 * math.cos(th + 0.4), 1.2 * math.sin(th + 0.4)),
    ]
    assert corner_matches_wall(scene[1], wall_of(scene))
    assert not corner_matches_wall(E("corner", 1.0, 0, 0, 30.0, n=3.0), wall_of(scene))
    assert normal_velocity_on_ray(scene, (0, 0), th, 5.0, 60) < 1e-11
    assert normal_velocity_on_ray(scene, (0, 0), th + math.pi / 2, 5.0, 60) < 1e-11
    assert not any("not imaged" in w for w in scene_warnings(scene))


def test_wall_count_comes_from_the_strength_and_is_clamped():
    assert wall_count(E("wall", 1)) == 1 and wall_count(E("wall", 3)) == 3
    assert wall_count(E("wall", 99)) == 12 and wall_count(E("wall", 0)) == 1


# ---------------------------------------------------------------- warnings
def test_a_uniform_stream_must_be_parallel_to_a_wall_and_cannot_be_in_a_wedge():
    assert scene_warnings([E("wall", 1, 0, 0, 0), E("uniform", 1.0)]) == []
    assert len(scene_warnings([E("wall", 1, 0, 0, 0), E("uniform", 1.0, angle=20.0)])) == 1
    wedge = scene_warnings([E("wall", 2, 0, 0, 0), E("uniform", 1.0)])
    assert len(wedge) == 1 and "both walls" in wedge[0]


def test_elements_behind_the_wall_are_reported():
    msgs = scene_warnings([E("wall", 1, 0, 0, 0), E("source", 1, 0, -1.0)])
    assert len(msgs) == 1 and "#2" in msgs[0]


def test_panel_bodies_in_a_wedge_are_reported():
    scene = [E("wall", 2, 0, 0, 0), E("panel", 1.0, 2, 2, 0, shape="ellipse")]
    assert any("not imaged in a wedge" in w for w in scene_warnings(scene))


def test_no_warnings_without_a_wall():
    assert scene_warnings([E("uniform", 1.0), E("source", 1, 0, 0)]) == []


def test_transform_group_has_2n_minus_1_elements():
    from flowforge.core import wall_transforms

    for n in range(1, 7):
        trs = wall_transforms(wall_of([E("wall", n, 0, 0, 0)]))
        assert len(trs) == 2 * n - 1
