import numpy as np
import pytest

from bad_apple import codegen
from bad_apple import particle_system as psys
from bad_apple.particle_system import ParticleSystem, pair_local
from bad_apple.utils import build_color_lut, smoothstep

W, H = 60, 20


@pytest.fixture
def ps():
    chars, mix, bright = codegen.generate(W, H, seed=3)
    n_code = int((chars != 32).sum())
    return ParticleSystem(W, H, chars, mix, bright, reserve=max(0, 40 * 10 - n_code) + 50, seed=3)


def rect(x0, x1, y0=0, y1=10, rows=10, cols=40):
    m = np.zeros((rows, cols), bool)
    m[y0:y1, x0:x1] = True
    return m


def occupied(ps):
    """Set of (x, y) cells where a visible, settled particle sits."""
    vis = (ps.alpha > 0.06) & (ps.prog >= 1)
    return set(zip(np.rint(ps.x[vis]).astype(int).tolist(), np.rint(ps.y[vis]).astype(int).tolist()))


# ---------------------------------------------------------------- initialisation
def test_codegen_is_dense_and_deterministic():
    a = codegen.generate(80, 24, 1)
    b = codegen.generate(80, 24, 1)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert (a[0] != 32).mean() > 0.5
    assert set(np.unique(a[1])) <= {0.0, 1.0}                       # cyan or white


def test_particles_initialised_from_code(ps):
    chars, _, _ = codegen.generate(W, H, seed=3)
    assert ps.n_code == (chars != 32).sum()
    assert ps.n >= 40 * 10
    i = 5
    p = ps.particle(i)
    assert p["id"] == i and p["visible"] and p["cell"] == -1
    assert (p["x"], p["y"]) == p["origin"] == p["target"]
    assert chars[int(p["y"]), int(p["x"])] == ord(p["char"])
    assert not ps.particle(ps.n - 1)["visible"]                      # reserve starts hidden


# ------------------------------------------------------------------ interpolation
def test_smoothstep_endpoints_and_symmetry():
    assert smoothstep(0) == 0 and smoothstep(1) == 1
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert smoothstep(0.25) + smoothstep(0.75) == pytest.approx(1.0)
    assert smoothstep(-3) == 0 and smoothstep(9) == 1


def test_motion_is_eased_and_lands_exactly(ps):
    i = np.array([0])
    x0, y0 = float(ps.x[0]), float(ps.y[0])
    ps.retarget(i, 30.0, 10.0, t=0.0, dur=1.0, arc=0.0)
    ps.update(0.5)
    assert ps.x[0] == pytest.approx((x0 + 30.0) / 2, abs=1e-3)       # halfway at the midpoint (smoothstep)
    ps.update(0.1)
    assert abs(ps.x[0] - x0) < 0.1 * abs(30 - x0)                    # ease-in: slow start
    ps.update(1.5)
    assert (ps.x[0], ps.y[0]) == (30.0, 10.0) and ps.prog[0] == 1


def test_retarget_starts_from_current_position(ps):
    ps.retarget(np.array([0]), 40.0, 5.0, 0.0, 1.0)
    ps.update(0.5)
    mid = (float(ps.x[0]), float(ps.y[0]))
    ps.retarget(np.array([0]), 10.0, 10.0, 0.5, 1.0)
    ps.update(0.5)
    assert (ps.x[0], ps.y[0]) == pytest.approx(mid)                  # no jump when redirected


def test_delay_keeps_particle_still(ps):
    p0 = (ps.x[3], ps.y[3])
    ps.retarget(np.array([3]), 1.0, 1.0, 0.0, 1.0, delay=0.5)
    ps.update(0.3)
    assert (ps.x[3], ps.y[3]) == p0


# ------------------------------------------------------------- spatial matching
def test_pair_local_is_a_bijection_on_the_smaller_side():
    rng = np.random.default_rng(0)
    px, py = rng.uniform(0, 60, 300), rng.uniform(0, 20, 300)
    cx, cy = rng.integers(0, 60, 200).astype(float), rng.integers(0, 20, 200).astype(float)
    ia, ib = pair_local(px, py, cx, cy)
    assert len(ia) == len(ib) == 200
    assert len(set(ia.tolist())) == 200 and len(set(ib.tolist())) == 200
    assert pair_local(px, py, cx[:0], cy[:0])[0].size == 0


def test_pair_local_is_spatially_coherent():
    rng = np.random.default_rng(1)
    px, py = rng.uniform(0, 100, 500), rng.uniform(0, 30, 500)
    cx, cy = rng.uniform(0, 100, 500), rng.uniform(0, 30, 500)
    ia, ib = pair_local(px, py, cx, cy)
    d_local = np.hypot(px[ia] - cx[ib], (py[ia] - cy[ib]) * 2).mean()
    perm = rng.permutation(500)
    d_random = np.hypot(px - cx[perm], (py - cy[perm]) * 2).mean()
    assert d_local < 0.4 * d_random


def test_assign_mask_fills_exactly_the_bright_cells(ps):
    m = rect(5, 25)
    ps.assign_mask(m, 10, 5, t=0.0, mode="snap")
    ps.update(0.1)
    cells = {(x + 10, y + 5) for y, x in zip(*np.nonzero(m))}
    assert occupied(ps) == cells
    assert (ps.cell >= 0).sum() == m.sum()


def test_unchanged_mask_moves_nothing(ps):
    m = rect(5, 25)
    ps.assign_mask(m, 10, 5, 0.0, "snap"); ps.update(0.1)
    before = (ps.x.copy(), ps.y.copy(), ps.cell.copy())
    ps.assign_mask(m, 10, 5, 0.2, "frame"); ps.update(0.3)
    assert (ps.prog >= 1).all()
    assert np.array_equal(before[2], ps.cell)
    assert np.array_equal(before[0], ps.x) and np.array_equal(before[1], ps.y)


def test_small_change_moves_few_particles_locally(ps):
    ps.assign_mask(rect(5, 25), 10, 5, 0.0, "snap"); ps.update(0.1)
    ps.assign_mask(rect(7, 27), 10, 5, 0.2, "frame")                 # silhouette slides 2 cells
    moving = ps.prog < 1
    assert moving.sum() <= 2 * 2 * 10 * 2 + 10                       # about the changed columns, not all
    ps.update(0.2)
    d = np.hypot(ps.tx - ps.sx, ps.ty - ps.sy)[moving]
    assert d.max() < 30                                              # nobody crosses the whole screen
    assert np.median(d) < 25


def test_motion_is_continuous_no_teleporting(ps):
    ps.assign_mask(rect(0, 20), 10, 5, 0.0, "snap"); ps.update(0.1)
    ps.assign_mask(rect(18, 38), 10, 5, 1.0, "frame")
    prev = np.c_[ps.x, ps.y]
    worst = 0.0
    for k in range(1, 40):
        ps.update(1.0 + k / 120)
        cur = np.c_[ps.x, ps.y]
        worst = max(worst, np.abs(cur - prev).max())
        prev = cur
    assert worst < 3.0       # cells per 1/120 s step


def test_shrinking_mask_releases_particles_gracefully(ps):
    ps.assign_mask(rect(0, 30), 10, 5, 0.0, "snap"); ps.update(0.1)
    ps.assign_mask(rect(0, 10), 10, 5, 1.0, "frame")
    assert (ps.cell >= 0).sum() == 100
    ps.update(1.0 + 0.5)
    assert (ps.alpha > 0.06).sum() == 100                            # the rest faded out
    assert ps.hid.sum() >= ps.n - 100 - 1


def test_growing_mask_draws_on_reserve(ps):
    n_vis = (ps.alpha > 0.06).sum()
    ps.assign_mask(np.ones((10, 40), bool), 10, 5, 0.0, "snap")
    ps.update(0.1)
    assert (ps.cell >= 0).sum() == 400 > 0
    assert len(occupied(ps)) == 400 and n_vis < ps.n


def test_transform_mode_finishes_within_total_time(ps):
    ps.scatter(0.0, 0.7)
    ps.update(0.7)
    ps.assign_mask(rect(3, 33), 10, 5, 0.7, "transform", total=1.3)
    ps.update(0.7 + 1.3 + 1e-6)
    assert ps.settled()
    assert len(occupied(ps)) == 300


def test_return_home_restores_the_source_code(ps):
    chars, _, _ = codegen.generate(W, H, seed=3)
    ps.assign_mask(rect(3, 33), 10, 5, 0.0, "snap"); ps.update(0.1)
    ps.return_home(1.0, 1.0)
    ps.update(2.5)
    assert ps.settled()
    canvas = np.full((H, W), 32, np.uint32)
    lut = build_color_lut((0, 235, 255), (255, 255, 255))
    ps.render(canvas, np.zeros((H, W), np.uint8), lut)
    assert (canvas == chars).mean() > 0.98


def test_render_is_clipped_to_the_canvas(ps):
    ps.retarget(np.arange(10), -50.0, 500.0, 0.0, 1e-3, delay=-1.0)
    ps.update(1.0)
    ch = np.full((H, W), 32, np.uint32); co = np.zeros((H, W), np.uint8)
    ps.render(ch, co, build_color_lut((0, 235, 255), (255, 255, 255)))     # must not raise
