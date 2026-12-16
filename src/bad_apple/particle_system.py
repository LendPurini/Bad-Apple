"""Character-particle engine (struct-of-arrays).

Every glyph of the start-screen source code is a persistent particle.  A video frame is a boolean
mask of target cells; particles are matched to cells *locally* so the picture is reassembled by
short, coherent moves instead of re-randomising every frame:

  1. particles already sitting on a cell that stays bright are left untouched,
  2. particles whose cell went dark are "freed" (they keep their position and momentum),
  3. newly bright cells are paired with freed particles, first within the same small block of the
     grid, then by Z-order rank for whatever is left,
  4. if cells are still unfilled, hidden reserve particles fade in; surplus freed particles fade out.

Motion between waypoints is smoothstep-eased, with a small sideways arc for an organic feel.
"""
from __future__ import annotations

import numpy as np

from bad_apple import config
from bad_apple.utils import ALPHA_LEVELS, MIX_LEVELS, morton, smoothstep

BLOCK_W, BLOCK_H = 8, 4


def _rank_in_group(keys: np.ndarray) -> np.ndarray:
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    first = np.searchsorted(sk, sk, side="left")
    rank = np.empty(len(keys), dtype=np.int64)
    rank[order] = np.arange(len(keys)) - first
    return rank


def pair_local(px, py, cx, cy):
    """Pair sources (px,py) with cells (cx,cy); returns (idx_sources, idx_cells), len = min(na, nb).

    Block-local pairing first, then Z-order rank pairing for leftovers.  No global matching.
    """
    na, nb = len(px), len(cx)
    empty = np.empty(0, dtype=np.int64)
    if na == 0 or nb == 0:
        return empty, empty
    pxi = np.floor(px).astype(np.int64)
    pyi = np.floor(py).astype(np.int64)
    cxi = np.floor(cx).astype(np.int64)
    cyi = np.floor(cy).astype(np.int64)
    ka = np.clip(pyi // BLOCK_H, 0, 4095) * 4096 + np.clip(pxi // BLOCK_W, 0, 4095)
    kb = np.clip(cyi // BLOCK_H, 0, 4095) * 4096 + np.clip(cxi // BLOCK_W, 0, 4095)
    fa = ka * 65536 + _rank_in_group(ka)
    fb = kb * 65536 + _rank_in_group(kb)
    _, ia, ib = np.intersect1d(fa, fb, assume_unique=True, return_indices=True)

    ma = np.ones(na, bool)
    ma[ia] = False
    mb = np.ones(nb, bool)
    mb[ib] = False
    ra, rb = np.flatnonzero(ma), np.flatnonzero(mb)
    if len(ra) and len(rb):
        oa = ra[np.argsort(morton(pxi[ra], pyi[ra]), kind="stable")]
        ob = rb[np.argsort(morton(cxi[rb], cyi[rb]), kind="stable")]
        m = min(len(oa), len(ob))
        if len(oa) > m:
            oa = oa[np.round(np.linspace(0, len(oa) - 1, m)).astype(np.int64)]
        if len(ob) > m:
            ob = ob[np.round(np.linspace(0, len(ob) - 1, m)).astype(np.int64)]
        ia = np.concatenate([ia, oa])
        ib = np.concatenate([ib, ob])
    return ia, ib


class ParticleSystem:
    def __init__(self, width: int, height: int, chars: np.ndarray, mix: np.ndarray,
                 bright: np.ndarray, reserve: int = 0, seed: int = config.CODE_SEED):
        self.rng = np.random.default_rng(seed)
        self.width, self.height = width, height
        ys, xs = np.nonzero(chars != 32)
        n_code = len(xs)
        self.n_code = n_code
        n = n_code + reserve
        self.n = n

        def full(v=0.0):
            return np.full(n, v, dtype=np.float32)

        self.id = np.arange(n)
        # original source-code layout
        self.ox, self.oy = full(), full()
        self.ox[:n_code], self.oy[:n_code] = xs, ys
        self.ch = np.full(n, ord("#"), dtype=np.uint32)
        self.ch[:n_code] = chars[ys, xs]
        self.bright = full(0.7)
        self.bright[:n_code] = bright[ys, xs]
        self.mix_orig = full()
        self.mix_orig[:n_code] = mix[ys, xs]
        if reserve:
            pick = self.rng.integers(0, max(n_code, 1), reserve)
            self.ox[n_code:] = self.ox[pick]
            self.oy[n_code:] = self.oy[pick]
            self.ch[n_code:] = self.ch[pick]
            self.mix_orig[n_code:] = self.mix_orig[pick]

        # motion state
        self.x, self.y = self.ox.copy(), self.oy.copy()
        self.sx, self.sy = self.x.copy(), self.y.copy()
        self.tx, self.ty = self.x.copy(), self.y.copy()
        self.t0, self.dur, self.arc = full(-10.0), full(1.0), full()
        self.prog = full(1.0)
        # appearance (alpha / colour mix are interpolated with the same easing)
        self.alpha = full()
        self.alpha[:n_code] = self.bright[:n_code]
        self.a0, self.a1 = self.alpha.copy(), self.alpha.copy()
        self.mix = self.mix_orig.copy()
        self.m0, self.m1 = self.mix.copy(), self.mix.copy()
        # state
        self.cell = np.full(n, -1, dtype=np.int64)        # target grid cell, -1 = none
        self.hid = np.zeros(n, dtype=bool)                # hidden reserve pool
        self.hid[n_code:] = True

    # ------------------------------------------------------------------ inspection
    def particle(self, i: int) -> dict:
        """Readable view of one particle (the arrays are the real storage)."""
        return {"id": int(self.id[i]), "x": float(self.x[i]), "y": float(self.y[i]),
                "target": (float(self.tx[i]), float(self.ty[i])),
                "origin": (float(self.ox[i]), float(self.oy[i])), "char": chr(self.ch[i]),
                "alpha": float(self.alpha[i]), "mix": float(self.mix[i]), "visible": bool(self.alpha[i] > 0.05),
                "progress": float(self.prog[i]), "cell": int(self.cell[i]),
                "duration": float(self.dur[i]), "arc": float(self.arc[i])}

    def settled(self) -> bool:
        return bool((self.prog >= 1.0).all())

    # ----------------------------------------------------------------------- motion
    def update(self, t: float) -> None:
        p = np.clip((t - self.t0) / self.dur, 0.0, 1.0)
        e = smoothstep(p)
        dx, dy = self.tx - self.sx, self.ty - self.sy
        x = self.sx + dx * e
        y = self.sy + dy * e
        moving = (p > 0) & (p < 1)
        if moving.any():
            ln = np.maximum(np.hypot(dx, dy), 1e-6)
            bow = self.arc * np.sin(np.pi * p)
            x = np.where(moving, x - dy / ln * bow, x)
            y = np.where(moving, y + dx / ln * bow * 0.5, y)
        self.x, self.y, self.prog = x, y, p
        self.alpha = self.a0 + (self.a1 - self.a0) * e
        self.mix = self.m0 + (self.m1 - self.m0) * e

    def retarget(self, idx, tx, ty, t, dur, delay=0.0, a1=1.0, m1=1.0, arc=0.0, spawn=False) -> None:
        """Start a move for particles `idx` from wherever they are right now."""
        if len(idx) == 0:
            return
        self.sx[idx], self.sy[idx] = self.x[idx], self.y[idx]
        self.a0[idx] = 0.0 if spawn else self.alpha[idx]
        self.m0[idx] = self.mix[idx]
        self.tx[idx], self.ty[idx] = tx, ty
        self.t0[idx] = t + delay
        self.dur[idx] = np.maximum(dur, 1e-3)
        self.a1[idx], self.m1[idx] = a1, m1
        self.arc[idx] = arc
        self.prog[idx] = 0.0

    # ---------------------------------------------------------------- choreography
    def scatter(self, t: float, dur: float) -> None:
        """Code breaks apart: every visible glyph drifts outward in a random direction."""
        idx = np.flatnonzero(~self.hid & (self.cell < 0))
        n = len(idx)
        ang = self.rng.uniform(0, 2 * np.pi, n)
        rad = self.rng.uniform(*config.SCATTER_RADIUS, n)
        tx = np.clip(self.x[idx] + np.cos(ang) * rad, 0, self.width - 1)
        ty = np.clip(self.y[idx] + np.sin(ang) * rad * 0.5, 0, self.height - 1)
        delay = self.rng.uniform(0, 0.4 * dur, n)
        self.retarget(idx, tx, ty, t, dur - delay, delay,
                      a1=np.clip(self.alpha[idx] * self.rng.uniform(0.6, 1.0, n), 0, 1),
                      m1=self.mix[idx], arc=self.rng.uniform(-2, 2, n))

    def assign_mask(self, mask: np.ndarray, offx: int, offy: int, t: float, mode: str = "frame",
                    total: float = 1.0) -> None:
        """Move particles so that exactly the True cells of `mask` end up occupied.

        mode "frame":     short, distance-proportional moves (continuity between video frames)
        mode "transform": everything arrives within `total` seconds, staggered
        mode "snap":      teleport (used after a terminal resize)
        """
        rows, cols = mask.shape
        flat = mask.ravel()
        assigned = self.cell >= 0
        keep = assigned & flat[np.where(assigned, self.cell, 0)]
        self.cell[assigned & ~keep] = -1                       # freed, still visible
        occ = np.zeros(flat.size, bool)
        occ[self.cell[self.cell >= 0]] = True
        needy = np.flatnonzero(flat & ~occ)

        free = np.flatnonzero((self.cell < 0) & ~self.hid)     # visible, unassigned
        pool = np.flatnonzero(self.hid)                        # invisible reserve
        used_free = np.zeros(len(free), bool)

        def place(src, cells, spawn):
            cx = (cells % cols + offx).astype(np.float32)
            cy = (cells // cols + offy).astype(np.float32)
            n = len(src)
            dist = np.hypot(cx - self.x[src], cy - self.y[src])
            if mode == "transform":
                delay = self.rng.uniform(0, 0.3 * total, n)
                dur = (total - delay) * self.rng.uniform(0.85, 1.0, n)
                arc = self.rng.uniform(-1, 1, n) * np.minimum(0.25 * dist, 9.0)
            elif mode == "snap":
                delay, dur, arc = -1.0, 1e-3, 0.0
            else:
                delay = 0.0
                dur = np.clip(config.MOVE_MIN + config.MOVE_PER_CELL * dist, config.MOVE_MIN, config.MOVE_MAX)
                arc = self.rng.uniform(-1, 1, n) * np.minimum(0.12 * dist, 1.5)
            self.retarget(src, cx, cy, t, dur, delay, a1=1.0, m1=1.0, arc=arc, spawn=spawn)
            self.cell[src] = cells
            self.hid[src] = False

        # tier 1: freed / visible particles, matched locally
        if len(needy) and len(free):
            cx, cy = needy % cols + offx, needy // cols + offy
            ia, ib = pair_local(self.x[free], self.y[free], cx, cy)
            place(free[ia], needy[ib], spawn=False)
            used_free[ia] = True
            needy = np.delete(needy, ib)
        # tier 2: still-unfilled cells draw on the hidden reserve
        if len(needy) and len(pool):
            cx, cy = needy % cols + offx, needy // cols + offy
            ia, ib = pair_local(self.x[pool], self.y[pool], cx, cy)
            place(pool[ia], needy[ib], spawn=True)
        # surplus free particles dissolve in place
        rest = free[~used_free]
        if len(rest):
            drift = self.rng.uniform(-1, 1, (2, len(rest))) * (3.0 if mode == "transform" else 0.7)
            d = (total * 0.8 if mode == "transform" else config.MOVE_MIN)
            self.retarget(rest, self.x[rest] + drift[0], self.y[rest] + drift[1] * 0.5, t,
                          0.001 if mode == "snap" else d, -1.0 if mode == "snap" else 0.0,
                          a1=0.0, m1=self.mix[rest])
            self.hid[rest] = True

    def return_home(self, t: float, total: float) -> None:
        """Letters flow back into the original source-code layout."""
        idx = np.arange(self.n)
        n = self.n
        dist = np.hypot(self.ox - self.x, self.oy - self.y)
        delay = self.rng.uniform(0, 0.3 * total, n)
        dur = (total - delay) * self.rng.uniform(0.85, 1.0, n)
        arc = self.rng.uniform(-1, 1, n) * np.minimum(0.2 * dist, 8.0)
        is_code = np.arange(n) < self.n_code
        a1 = np.where(is_code, self.bright, 0.0)
        self.retarget(idx, self.ox, self.oy, t, dur, delay, a1=a1, m1=self.mix_orig, arc=arc)
        self.cell[:] = -1
        self.hid[:] = ~is_code

    # --------------------------------------------------------------------- drawing
    def render(self, chars: np.ndarray, colors: np.ndarray, lut: np.ndarray, flash: float = 0.0) -> None:
        """Write visible particles into (H, W) uint32 / uint8 buffers."""
        vis = np.flatnonzero(self.alpha > 0.06)
        if len(vis) == 0:
            return
        ix = np.rint(self.x[vis]).astype(np.int32)
        iy = np.rint(self.y[vis]).astype(np.int32)
        ok = (ix >= 0) & (ix < chars.shape[1]) & (iy >= 0) & (iy < chars.shape[0])
        vis, ix, iy = vis[ok], ix[ok], iy[ok]
        # settled particles are drawn last so they win over glyphs still in flight
        order = np.argsort(self.prog[vis] >= 1.0, kind="stable")
        vis, ix, iy = vis[order], ix[order], iy[order]
        a = np.clip(np.rint(self.alpha[vis] * (ALPHA_LEVELS - 1)), 0, ALPHA_LEVELS - 1).astype(np.int32)
        m = np.clip(np.rint(self.mix[vis] * (MIX_LEVELS - 1)), 0, MIX_LEVELS - 1).astype(np.int32)
        chars[iy, ix] = self.ch[vis]
        colors[iy, ix] = lut[a, m]
