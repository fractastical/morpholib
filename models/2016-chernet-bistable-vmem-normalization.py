#!/usr/bin/env python3
"""bistable-vmem-normalization: can coupling to polarized neighbours pull a depolarized patch back?

Smallest model of "tissue context normalizes tumour cells" in voltage terms. Identical cells with a
cubic bistable membrane voltage, coupled passively to the cells they touch:

    dV_i/dt = -g (V_i - V_l)(V_i - V_t)(V_i - V_h) + G sum_{j~i} (V_j - V_i) - s_i(t) J_stim + o_i J_onc     (1)

      cubic drift and passive network: registry law `bioelectric-bistable-memory`
      (delphisci lean/Delphi/BioelectricMemory.lean: BistableVmem.drift, GapJunctionNetwork.networkDrift),
      after Law & Levin 2015, doi:10.1186/s12976-015-0019-9. The stimulus term (a light-gated
      hyperpolarizing current, Chernet et al. 2016, doi:10.18632/oncotarget.8036) and the optional
      lasting depolarizing drive are added by this model (model.md section 2).

Dimensionless form used throughout (model.md eq. 2): u = (V - V_l)/dV, dV = V_h - V_l,
a = (V_t - V_l)/dV, tau = k t with k = g dV^2, d = G/k, j = J/(k dV):

    du_i/dtau = f(u_i) + d sum_{j~i} (u_j - u_i) - s_i j_stim + o_i j_onc,   f(u) = u (1 - u)(u - a)       (2)

Geometries: ring, periodic square sheet, face-centred-cubic packed ball ("spheroid", generated here),
all-to-all, and a cell with clamped neighbours. Numerical method (sparse BDF with an analytic
Jacobian) and the default voltages are those of the private anatomical-compiler bistable replay of
MesmerPrism (commit 50fbfb13eb9a27e01b14547c4613d8ed47e811eb, review/visualisation-tools/spheroid/);
its method and values are reused with attribution, nothing of it is copied or imported.

Four words are kept apart: measured (a number printed in a fetched paper), assumed (a modelling
choice), simulated (what this script computes), proved (what Lean checked). No cell dies or is
removed in this model, so it cannot say anything about selective killing.

Usage
    python models/2016-chernet-bistable-vmem-normalization.py --self-test
    python models/2016-chernet-bistable-vmem-normalization.py --params
    python models/2016-chernet-bistable-vmem-normalization.py --run --geometry spheroid --patch 55 \
        --protocol prevention --stim-amp 1.5 --stim-unit jsn
    python models/2016-chernet-bistable-vmem-normalization.py --stage ensemble      (one study stage)
    python models/2016-chernet-bistable-vmem-normalization.py --study               (all stages + report)
    python models/2016-chernet-bistable-vmem-normalization.py --report --result-json PATH

Self-contained: imports only numpy, scipy, matplotlib and the standard library.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

SLUG = "bistable-vmem-normalization"
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets" / SLUG
STAGES = DATA / "stages"
MEDIA = HERE.parent / "docs" / "media"

# SHA-256 of the vendored source texts (datasets/<slug>/SOURCES.json); verified before they are read.
VENDORED = {
    "sources/voltage-2016-optogenetic-tumor.txt": "914bcdb6646fad45d184831a716b48bfca3409dde3c3d581c418f3df3dcdae5e",
    "sources/coupling-2014-xenopus-long-range.txt": "ec274a43aee0f37d4dceed44d7c1dd68765ba389177d3b917477ecb684771932",
}

# Every parameter: default, status (measured / from paper / assumed) and where it comes from.
# "library" = MesmerPrism anatomical-compiler @ 50fbfb13, review/visualisation-tools/spheroid (private; it
# calls its values illustrative). Line numbers are lines of the fetched texts named in SOURCES.json.
PARAMS = [
    ("v_l", -65.0, "assumed", "polarized resting voltage, mV (library)"),
    ("v_t", -42.0, "assumed", "threshold voltage, mV (library)"),
    ("v_h", -20.0, "assumed", "depolarized resting voltage, mV (library)"),
    ("g", 2.0 / 1035.0, "assumed", "scale of the cubic current over capacitance, 1/(mV^2 s) (library)"),
    ("edge_rate", 75.0, "assumed", "junctional conductance of one contact over capacitance, 1/s (library base)"),
    ("dv_b", 11.0, "measured", "depolarization of oncogene-expressing cells, mV, n=5 (Chernet & Levin 2013, cache text L40); "
                               "reading it as the gap between two stable states is assumed"),
    ("shift_b", 19.4, "measured", "forced hyperpolarization by GlyRF99A in 70 mM Cl-, mV, n=5 (Chernet & Levin 2013, L45); "
                                  "no voltage is printed for Arch or ChR2D156A in the 2016 text"),
    ("tau_on", 50.0, "assumed", "duration of the stimulus in units of 1/k (the paper: 24 h of light, 2016 text L33)"),
    ("tau_est", 200.0, "assumed", "time a patch runs alone before a stimulus 'after formation'"),
    ("tau_max", 20000.0, "assumed", "latest time at which an outcome is read"),
    ("tol_stat", 1e-7, "assumed", "a state is stationary when max |du/dtau| is below this"),
    ("radius", 5.3, "assumed", "spheroid radius in cell diameters (the generator gives 935 cells)"),
    ("cell_um", 13.3, "from paper", "cell diameter in micrometres (Chernet, Fields & Levin 2014, L94)"),
    ("range_mm", (1.3, 4.0), "from paper", "scale of long-range signalling, mm (same line)"),
    ("seed", 20261205, "assumed", "seed of every random draw"),
]


# ----------------------------------------------------------------------------------------------
# single-cell functions (dimensionless)
# ----------------------------------------------------------------------------------------------
def f(u, a):
    """Cubic drift of eq. (2); the dimensionless form of BistableVmem.drift."""
    return u * (1.0 - u) * (u - a)


def fprime(u, a):
    return -3.0 * u * u + 2.0 * (1.0 + a) * u - a


def potential(u, a):
    """P with P' = -f (model.md section 4, T4): P(0) = 0, P(1) = (2a - 1)/12 (rule R2, proved in Lean)."""
    return u ** 4 / 4.0 - (1.0 + a) * u ** 3 / 3.0 + a * u * u / 2.0


def u_plus(a):
    return ((1.0 + a) + math.sqrt(1.0 - a + a * a)) / 3.0


def u_minus(a):
    return ((1.0 + a) - math.sqrt(1.0 - a + a * a)) / 3.0


def j_sn(a):
    """Hyperpolarizing drive above which an isolated cell has no depolarized state (model.md section 5)."""
    return f(u_plus(a), a)


def j_sn_low(a):
    """Depolarizing drive above which an isolated cell has no polarized state (model.md section 5)."""
    return -f(u_minus(a), a)


def max_slope(a):
    """Largest slope of f: (1 - a + a^2)/3 = BistableVmem.maxSlope / k (rule R3, proved in Lean)."""
    return (1.0 - a + a * a) / 3.0


def front_speed_theory(a, D):
    """T1 (model.md section 4): u = 1/(1 + exp((x - c tau)/sqrt(2D))) solves u_t = D u_xx + f(u)."""
    return math.sqrt(D / 2.0) * (1.0 - 2.0 * a)


def critical_radius_theory(a, D, dim):
    """T2: normal speed c - (dim-1) D/R = 0."""
    return (dim - 1) * math.sqrt(2.0 * D) / (1.0 - 2.0 * a)


# ----------------------------------------------------------------------------------------------
# contact graphs
# ----------------------------------------------------------------------------------------------
class Tissue:
    """Cells on a contact graph. rhs and jac implement eq. (2); `free` marks cells that are not clamped."""

    def __init__(self, rows, cols, n, pos, name, sign=1.0):
        w = np.ones(len(rows))
        A = sparse.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
        A.sum_duplicates()
        A.data[:] = 1.0
        self.N = n
        self.A = A
        self.deg = np.asarray(A.sum(axis=1)).ravel()
        self.maxdeg = float(self.deg.max()) if n else 0.0
        c = A.tocoo()
        r2 = np.concatenate([c.row, np.arange(n)])
        c2 = np.concatenate([c.col, np.arange(n)])
        v2 = np.concatenate([c.data, -self.deg])
        self.sign = sign  # +1: passive coupling; -1: the deliberately broken variant of the self-test
        L = sparse.coo_matrix((v2, (r2, c2)), shape=(n, n))
        self.L = L.tocsr()
        Lc = L.tocsc()
        Lc.sort_indices()
        self._ind, self._ptr, self._dat = Lc.indices, Lc.indptr, Lc.data.copy()
        self._diag = np.array([self._ptr[j] + np.searchsorted(self._ind[self._ptr[j]:self._ptr[j + 1]], j)
                               for j in range(n)], dtype=np.int64)
        self.pos = pos
        self.name = name
        self.free = np.ones(n)

    def rhs(self, u, a, d, drive=None):
        r = f(u, a) + (self.sign * d) * (self.L @ u)
        if drive is not None:
            r = r + drive
        return r * self.free

    def jac(self, u, a, d):
        dat = (self.sign * d) * self._dat
        dat[self._diag] += fprime(u, a)
        dat *= self.free[self._ind]
        return sparse.csc_matrix((dat, self._ind, self._ptr), shape=(self.N, self.N))

    def energy(self, u, a, d):
        """S4: E = sum P(u_i) + (d/2) sum_edges (u_i - u_j)^2; dE/dtau = -|du/dtau|^2 without drive."""
        return float(potential(u, a).sum() - 0.5 * d * (u @ (self.L @ u)))


def ring_graph(n):
    i = np.arange(n)
    return Tissue(np.concatenate([i, i]), np.concatenate([(i + 1) % n, (i - 1) % n]), n,
                  i[:, None].astype(float), f"ring{n}")


def sheet_graph(side):
    x, y = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    x, y = x.ravel(), y.ravel()
    idx = x * side + y
    rows = np.concatenate([idx] * 4)
    cols = np.concatenate([((x + 1) % side) * side + y, ((x - 1) % side) * side + y,
                           x * side + (y + 1) % side, x * side + (y - 1) % side])
    return Tissue(rows, cols, side * side, np.stack([x, y], 1).astype(float), f"sheet{side}")


def fcc_ball(radius):
    """Equal spheres of diameter 1 in face-centred cubic packing, centres inside a ball of the given radius
    around a lattice site. Sites: (i, j, k)/sqrt(2) with i + j + k even; 12 neighbours at distance 1."""
    m = int(math.ceil(radius * math.sqrt(2.0))) + 1
    r = np.arange(-m, m + 1)
    I, J, K = np.meshgrid(r, r, r, indexing="ij")
    keep = ((I + J + K) % 2 == 0) & ((I * I + J * J + K * K) <= 2.0 * radius * radius + 1e-9)
    c = np.stack([I[keep], J[keep], K[keep]], 1)
    base = 2 * m + 3
    key = ((c[:, 0] + m + 1) * base + (c[:, 1] + m + 1)) * base + (c[:, 2] + m + 1)
    order = np.argsort(key)
    c, key = c[order], key[order]
    n = len(c)
    offs = [(1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
            (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1)]
    rows, cols = [], []
    for o in offs:
        k2 = ((c[:, 0] + o[0] + m + 1) * base + (c[:, 1] + o[1] + m + 1)) * base + (c[:, 2] + o[2] + m + 1)
        p = np.searchsorted(key, k2)
        p[p >= n] = n - 1
        ok = key[p] == k2
        rows.append(np.arange(n)[ok])
        cols.append(p[ok])
    return Tissue(np.concatenate(rows), np.concatenate(cols), n, c / math.sqrt(2.0), f"fcc{radius:g}")


def complete_graph(n):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    m = i != j
    return Tissue(i[m], j[m], n, np.arange(n)[:, None].astype(float), f"all{n}")


def star_graph(z):
    """Cell 0 with z neighbours that will be clamped (rule R1)."""
    i = np.arange(1, z + 1)
    T = Tissue(np.concatenate([np.zeros(z, int), i]), np.concatenate([i, np.zeros(z, int)]), z + 1,
               np.arange(z + 1)[:, None].astype(float), f"star{z}")
    T.free[1:] = 0.0
    return T


_TISSUES = {}


def tissue(kind, size):
    key = (kind, float(size))
    if key not in _TISSUES:
        _TISSUES[key] = {"ring": lambda s: ring_graph(int(s)), "sheet": lambda s: sheet_graph(int(s)),
                         "spheroid": fcc_ball, "alltoall": lambda s: complete_graph(int(s))}[kind](size)
    return _TISSUES[key]


def order_from(T, point):
    """Cells sorted by distance from a point (ties by index): the first n are 'the n cells nearest the point'."""
    dist = np.sqrt(((T.pos - np.asarray(point, float)[None, :]) ** 2).sum(1))
    return np.lexsort((np.arange(T.N), np.round(dist, 9)))


def patch_order(T, kind, size, site):
    if kind == "ring":
        return order_from(T, [T.N // 2 - 0.25])
    if kind == "sheet":
        return order_from(T, [int(size) // 2, int(size) // 2])
    if kind == "spheroid":
        return order_from(T, [float(size), 0.0, 0.0] if site == "surface" else [0.0, 0.0, 0.0])
    return np.arange(T.N)


# ----------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------
class Cfg:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def copy(self, **kw):
        c = Cfg(**self.__dict__)
        c.__dict__.update(kw)
        return c

    @property
    def dV(self):
        return self.v_h - self.v_l

    @property
    def a0(self):
        return (self.v_t - self.v_l) / self.dV

    @property
    def k(self):
        return self.g * self.dV ** 2

    @property
    def d_base(self):
        return self.edge_rate / self.k


def frac(s):
    return float(Fraction(str(s)))


def amp_value(spec, a, cfg):
    """Stimulus amplitude from '<x>jsn' (multiples of the saddle-node drive), 'jB' (calibration B) or a number."""
    if spec == "jB":
        # calibration B: the drive that holds an isolated polarized cell shift_b mV below V_l when the gap
        # between the states is dv_b mV:  f(u*) - j = 0 at u* = -shift_b/dv_b   (model.md section 5)
        return f(-cfg.shift_b / cfg.dv_b, a)
    if spec.endswith("jsn"):
        return float(spec[:-3]) * j_sn(a)
    return float(spec)


# ----------------------------------------------------------------------------------------------
# integration
# ----------------------------------------------------------------------------------------------
class Tracker:
    """Counts violations of rule R0 (basin invariance, law bioelectric-bistable-memory) on sampled states:
    once all cells are below the threshold with no depolarizing drive on, no later sample may have a cell
    at or above it; the same above the threshold while no hyperpolarizing drive is on."""

    def __init__(self):
        self.samples = 0
        self.viol = 0
        self.locked = 0
        self.new_run()

    def new_run(self):
        self.lock_below = False
        self.lock_above = False

    def observe(self, u, a, hyper_on=False, depol_on=False):
        self.samples += 1
        mx, mn = float(u.max()), float(u.min())
        if depol_on:
            self.lock_below = False
        if hyper_on:
            self.lock_above = False
        if self.lock_below:
            self.locked += 1
            if mx >= a:
                self.viol += 1
        if self.lock_above:
            self.locked += 1
            if mn <= a:
                self.viol += 1
        if not depol_on and mx < a:
            self.lock_below = True
        if not hyper_on and mn > a:
            self.lock_above = True


def evolve_rk4(T, u, t0, t1, a, d, drive, cfg, events, tol, samples):
    """Explicit classical Runge-Kutta, for the large non-stiff theory check (V4 on the big ball)."""
    dt = cfg.rk4_safety / (2.0 * T.maxdeg * abs(d) + 2.0)
    nsteps = max(1, int(math.ceil((t1 - t0) / dt)))
    dt = (t1 - t0) / nsteps
    se = max(1, nsteps // samples) if samples else 0
    smp = []
    for s in range(1, nsteps + 1):
        k1 = T.rhs(u, a, d, drive)
        k2 = T.rhs(u + 0.5 * dt * k1, a, d, drive)
        k3 = T.rhs(u + 0.5 * dt * k2, a, d, drive)
        k4 = T.rhs(u + dt * k3, a, d, drive)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if se and s % se == 0:
            smp.append((t0 + s * dt, u.copy()))
        if events and s % cfg.rk4_check == 0:
            if "below" in events and u.max() < a:
                return u, t0 + s * dt, "below", smp
            if "above" in events and u.min() > a:
                return u, t0 + s * dt, "above", smp
            if "stat" in events and np.abs(T.rhs(u, a, d, drive)).max() < tol:
                return u, t0 + s * dt, "stat", smp
    return u, t1, "time", smp


def evolve(T, u, t0, t1, a, d, drive, cfg, events=("below", "above", "stat"), tol=None, samples=0):
    """Integrate eq. (2) from t0 to t1 or to the first event:
       below = no cell above the threshold, above = every cell above it, stat = max|du/dtau| < tol."""
    tol = cfg.tol_stat if tol is None else tol
    u = np.asarray(u, float)
    if "below" in events and u.max() < a + 1e-9:
        return u, t0, "below", []
    if "above" in events and u.min() > a - 1e-9:
        return u, t0, "above", []
    if "stat" in events and np.abs(T.rhs(u, a, d, drive)).max() < tol:
        return u, t0, "stat", []
    if t1 <= t0:
        return u, t0, "time", []
    if cfg.solver == "rk4":
        return evolve_rk4(T, u, t0, t1, a, d, drive, cfg, events, tol, samples)
    evs, names = [], []

    def add(name, g, direction):
        g.terminal = True
        g.direction = direction
        evs.append(g)
        names.append(name)

    if "below" in events:
        add("below", lambda t, y: y.max() - a, -1)
    if "above" in events:
        add("above", lambda t, y: y.min() - a, 1)
    if "stat" in events:
        add("stat", lambda t, y: np.abs(T.rhs(y, a, d, drive)).max() - tol, -1)
    t_eval = np.linspace(t0, t1, samples + 1)[1:] if samples else None
    sol = solve_ivp(lambda t, y: T.rhs(y, a, d, drive), (t0, t1), u, method="BDF",
                    jac=lambda t, y: T.jac(y, a, d), events=evs or None,
                    rtol=cfg.rtol, atol=cfg.atol, t_eval=t_eval)
    if sol.status == -1:
        raise RuntimeError("integration failed: " + sol.message)
    smp = [(float(t), sol.y[:, i].copy()) for i, t in enumerate(sol.t)] if samples else []
    if sol.status == 1:
        for kk, name in enumerate(names):
            if len(sol.t_events[kk]):
                return sol.y_events[kk][0].copy(), float(sol.t_events[kk][0]), name, smp
    return sol.y[:, -1].copy(), float(sol.t[-1]), "time", smp


def classify(u, a):
    na = int((u > a).sum())
    return ("normalized" if na == 0 else "spread" if na == len(u) else "persists"), na


def finish(T, u, t, a, d, cfg, tracker, drive=None, by_stationarity=False):
    """Run without stimulus to a final outcome (model.md section 2): normalized / spread (final by rule R0,
    confirmed on later samples), persists (mixed and stationary) or unresolved (mixed and moving at tau_max)."""
    depol = drive is not None
    if by_stationarity:  # a lasting depolarizing drive is on: R0 does not apply, read the stationary state
        u, t, reason, _ = evolve(T, u, t, cfg.tau_max, a, d, drive, cfg, events=("stat",))
        out, na = classify(u, a)
        tracker.observe(u, a, depol_on=depol)
        return {"outcome": out if reason == "stat" else "unresolved", "tau": t, "n_above": na, "u": u}
    guard = 0
    while True:
        u, t, reason, _ = evolve(T, u, t, cfg.tau_max, a, d, drive, cfg)
        if reason in ("below", "above"):
            uc, tc, _, smp = evolve(T, u, t, t + cfg.confirm, a, d, drive, cfg, events=(), samples=cfg.confirm_samples)
            for _, y in smp:
                tracker.observe(y, a)
            ok = (uc.max() < a) if reason == "below" else (uc.min() > a)
            if ok:
                return {"outcome": "normalized" if reason == "below" else "spread", "tau": t,
                        "n_above": 0 if reason == "below" else T.N, "u": uc}
            u, t, guard = uc, tc, guard + 1
            if guard > 5:
                return {"outcome": "unresolved", "tau": t, "n_above": int((u > a).sum()), "u": u}
            continue
        out, na = classify(u, a)
        tracker.observe(u, a)
        return {"outcome": out if reason == "stat" else "unresolved", "tau": t, "n_above": na, "u": u}


def establish(T, u0, a, d, cfg):
    """A patch runs alone until it is stationary, gone, or tau_est (the 'after formation' protocol)."""
    return evolve(T, u0, 0.0, cfg.tau_est, a, d, None, cfg, events=("below", "stat"))[:3]


def run_stim(T, u_start, t_start, cells, a, d, j, tau_on, cfg, tracker, j_onc=0.0, onc_cells=None, series=None):
    """Hyperpolarizing current j on `cells` for tau_on (optionally pulsed), then removed; run on to the final
    outcome, which is the durability readout. The drive enters eq. (2) as -s_i j_stim + o_i j_onc."""
    tracker.new_run()
    on = np.zeros(T.N)
    on[cells] -= j
    off = None
    if j_onc:
        off = np.zeros(T.N)
        off[onc_cells if onc_cells is not None else cells] += j_onc
        on = on + off
    above_start = u_start > a
    u, t = np.array(u_start, float), t_start
    t_end = t_start + tau_on
    period = cfg.pulse_period if cfg.pulse_period > 0 else tau_on
    width = cfg.pulse_on if cfg.pulse_period > 0 else tau_on
    while t < t_end - 1e-12:
        for dr, hyper, length in ((on, True, width), (off, False, period - width)):
            seg_end = min(t + length, t_end)
            if seg_end <= t:
                continue
            u, t, _, smp = evolve(T, u, t, seg_end, a, d, dr, cfg, events=(), samples=cfg.stim_samples)
            for ts, y in smp:
                tracker.observe(y, a, hyper_on=hyper, depol_on=bool(j_onc))
                if series is not None:
                    series.append((ts, float(y[cells].mean()), int((y > a).sum())))
    n_off = int((u > a).sum())
    if series is not None:  # sample the return (or not) after the stimulus; does not change the outcome
        u, t, _, smp = evolve(T, u, t, t + 1.2 * tau_on, a, d, off, cfg, events=(), samples=120)
        for ts, y in smp:
            tracker.observe(y, a, depol_on=bool(j_onc))
            series.append((ts, float(y[cells].mean()), int((y > a).sum())))
    res = finish(T, u, t, a, d, cfg, tracker, drive=off, by_stationarity=bool(j_onc))
    n0 = int(above_start.sum())
    res.update({"n_on": n0, "n_off": n_off,
                "changed_frac": float((res["u"][above_start] < a).sum() / n0) if n0 else None})
    return res


def slim(r):
    return {k: v for k, v in r.items() if k != "u"}


def control(T, patch, a, d, cfg, tracker):
    u0 = np.zeros(T.N)
    u0[patch] = 1.0
    tracker.new_run()
    ue, te, re_ = establish(T, u0, a, d, cfg)
    res = finish(T, ue, te, a, d, cfg, tracker)
    res.update({"u_est": ue, "t_est": te, "est_reason": re_, "u0": u0})
    return res


def critical_n(T, order, a, d, cfg, tracker, lo=0, hi=None, rel_tol=0.0):
    """Smallest n whose control outcome is not 'normalized' (model.md section 2). Nested patches give ordered
    solutions because the system is cooperative (all off-diagonal Jacobian entries are d >= 0), so bisect."""
    N = T.N
    memo = {0: "normalized", N: "spread"}

    def notnorm(n):
        if n not in memo:
            memo[n] = control(T, order[:n], a, d, cfg, tracker)["outcome"]
        return memo[n] != "normalized"

    hi = N if hi is None else min(int(hi), N)
    lo = max(0, min(int(lo), hi - 1))
    if not notnorm(hi):  # the hint was too small
        lo, hi = hi, N
    if notnorm(lo):  # the hint was too large
        lo, hi = 0, lo
    while hi - lo > max(1, rel_tol * hi):
        mid = (lo + hi) // 2
        if notnorm(mid):
            hi = mid
        else:
            lo = mid
    return {"n_c": int(hi), "bracket": [int(lo), int(hi)], "outcome_at_n_c": memo[hi], "runs": len(memo) - 2}


# ----------------------------------------------------------------------------------------------
# verification stages (criteria V*, O1 of prereg.json)
# ----------------------------------------------------------------------------------------------
def front_speed(a, d, cfg, n=600, block=300, tmax=4000.0):
    """Ring with a depolarized block: the total of u changes by 2c per unit time (two fronts, one cell each)."""
    T = tissue("ring", n)
    u0 = np.zeros(n)
    u0[(n - block) // 2:(n + block) // 2] = 1.0

    def g_hi(t, y): return y.sum() - (block + 200)

    def g_lo(t, y): return y.sum() - (block - 200)

    def g_st(t, y): return np.abs(T.rhs(y, a, d)).max() - 1e-9

    g_hi.terminal = g_lo.terminal = g_st.terminal = True
    g_hi.direction, g_lo.direction, g_st.direction = 1, -1, -1
    sol = solve_ivp(lambda t, y: T.rhs(y, a, d), (0.0, tmax), u0, method="BDF", jac=lambda t, y: T.jac(y, a, d),
                    events=[g_hi, g_lo, g_st], rtol=1e-8, atol=1e-12, dense_output=True)
    if sol.status == 1 and len(sol.t_events[2]):
        return {"a": a, "d": d, "c_sim": 0.0, "pinned": True, "c_theory": front_speed_theory(a, d)}
    ts = np.linspace(0.0, sol.t[-1], 801)
    disp = sol.sol(ts).sum(axis=0) - block
    m = (np.abs(disp) >= 40) & (np.abs(disp) <= 180)
    if m.sum() < 10:
        m = ts >= 0.5 * ts[-1]
    c = float(np.polyfit(ts[m], disp[m], 1)[0] / 2.0)
    return {"a": a, "d": d, "c_sim": c, "pinned": False, "c_theory": front_speed_theory(a, d),
            "t_end": float(sol.t[-1]), "cells_moved_per_front": float(abs(disp[-1]) / 2.0)}


def clamp_case(a, kappa, start, held, cfg, z=4, sign=1.0):
    """Rule R1: one cell with total conductance kappa to z neighbours held at `held`."""
    T = star_graph(z)
    T.sign = sign
    u0 = np.full(z + 1, float(held))
    u0[0] = start
    u, t, reason, _ = evolve(T, u0, 0.0, cfg.tau_max, a, kappa / z, None, cfg, events=("stat",), tol=1e-9)
    return float(u[0]), reason


def stage_verify(cfg):
    t0 = time.time()
    out = {"stage": "verify"}
    tr = Tracker()
    # V1 / V2: front speed and sign on the ring
    speeds = []
    for a in cfg.v2_a:
        for d in cfg.v2_d:
            speeds.append(front_speed(a, d, cfg, cfg.n_ring, cfg.n_ring // 2))
    out["front"] = speeds
    # V4 (sheet): critical radius against the eikonal estimate
    cases = [(a, d) for a in cfg.v4_a for d in cfg.v4_d] + [(cfg.v4_slope_a, d) for d in cfg.v4_slope_d]
    T = tissue("sheet", cfg.sheet_side)
    order = patch_order(T, "sheet", cfg.sheet_side, "centre")
    seen, sheet = set(), []
    for a, d in cases:
        if (a, d) in seen:
            continue
        seen.add((a, d))
        rc = critical_radius_theory(a, d, 2)
        nth = math.pi * rc * rc
        r = critical_n(T, order, a, d, cfg, tr, lo=int(nth / 6), hi=min(T.N, int(nth * 4) + 8))
        r.update({"a": a, "d": d, "R_theory": rc, "R_sim": math.sqrt(r["n_c"] / math.pi), "geometry": T.name})
        sheet.append(r)
        print("  V4 sheet", a, d, r["n_c"], round(r["R_sim"], 3), round(rc, 3), flush=True)
    out["critical_sheet"] = sheet
    # V5: strong-coupling limit on the spheroid
    T = tissue("spheroid", cfg.radius)
    order = patch_order(T, "spheroid", cfg.radius, "surface")
    v5 = []
    for mult in cfg.v5_mult:
        for a in cfg.v5_a:
            r = critical_n(T, order, a, mult * cfg.d_base, cfg, tr)
            r.update({"a": a, "d": mult * cfg.d_base, "mult": mult, "N": T.N, "frac": r["n_c"] / T.N})
            v5.append(r)
    out["meanfield_limit"] = v5
    # V8: clamp thresholds (rule R1, proved), 2% either side
    v8 = []
    for a in cfg.v8_a:
        for fac in (1.02, 0.98):
            u, _ = clamp_case(a, fac * (1 - a) ** 2 / 4, 1.0, 0.0, cfg)
            v8.append({"a": a, "side": "normalization", "factor": fac, "u_final": u,
                       "ok": (u < a) if fac > 1 else (u > a)})
            u, _ = clamp_case(a, fac * a * a / 4, 0.0, 1.0, cfg)
            v8.append({"a": a, "side": "recruitment", "factor": fac, "u_final": u,
                       "ok": (u > a) if fac > 1 else (u < a)})
    out["clamp"] = v8
    # V9: all-to-all coupling just above the bound of rule R3 leaves only uniform final states
    rng = np.random.default_rng(cfg.seed)
    tight = cfg.copy(rtol=1e-10, atol=1e-13)
    v9 = []
    for n in cfg.v9_n:
        Tn = tissue("alltoall", n)
        for a in cfg.v9_a:
            w = 1.05 * max_slope(a) / n
            worst = 0.0
            for _ in range(cfg.v9_starts):
                u, _, reason, _ = evolve(Tn, rng.uniform(0, 1, n), 0.0, cfg.tau_max, a, w, None, tight,
                                         events=("stat",), tol=1e-10)
                worst = max(worst, float(u.max() - u.min()))
            v9.append({"n": n, "a": a, "n_w": n * w, "bound": max_slope(a), "starts": cfg.v9_starts,
                       "worst_spread": worst, "ok": worst < 1e-6})
    out["meanfield_uniform"] = v9
    # two cells, a = 1/2: mixed equilibria u = 1/2 +- sqrt(1/4 - 2d) exist iff d < 1/8, stable iff d < 1/12
    T2 = tissue("alltoall", 2)

    def F(x, d):
        return T2.rhs(np.asarray(x, float), 0.5, d)

    two = {}
    d = 0.95 / 12
    u, _, _, _ = evolve(T2, np.array([1.0, 0.0]), 0.0, cfg.tau_max, 0.5, d, None, tight, events=("stat",), tol=1e-10)
    s = math.sqrt(0.25 - 2 * d)
    two["stable_mixed"] = {"d": d, "u": [float(u[0]), float(u[1])], "formula": [0.5 + s, 0.5 - s],
                           "ok": abs(u[0] - 0.5 - s) < 1e-5 and abs(u[1] - 0.5 + s) < 1e-5}
    d = 0.9 / 8
    s = math.sqrt(0.25 - 2 * d)
    root, info, ier, _ = fsolve(F, [0.5 + s + 0.01, 0.5 - s - 0.01], args=(d,), full_output=True, xtol=1e-13)
    ev = np.linalg.eigvals(T2.jac(root, 0.5, d).toarray()).real.max()
    uf, _, _, _ = evolve(T2, np.array([1.0, 0.0]), 0.0, cfg.tau_max, 0.5, d, None, tight, events=("stat",), tol=1e-10)
    two["unstable_mixed"] = {"d": d, "root": [float(root[0]), float(root[1])], "residual": float(np.abs(F(root, d)).max()),
                             "max_eigenvalue": float(ev), "dynamics_end": [float(uf[0]), float(uf[1])],
                             "ok": ier == 1 and abs(root[0] - root[1]) > 0.1 and np.abs(F(root, d)).max() < 1e-10
                             and ev > 0 and abs(uf[0] - uf[1]) < 1e-6}
    d = 1.05 / 8
    mixed = 0
    for x0 in rng.uniform(-0.5, 1.5, (cfg.two_cell_starts, 2)):
        root, info, ier, _ = fsolve(F, x0, args=(d,), full_output=True, xtol=1e-13)
        if ier == 1 and np.abs(F(root, d)).max() < 1e-10 and abs(root[0] - root[1]) > 1e-6:
            mixed += 1
    two["none_above"] = {"d": d, "starts": cfg.two_cell_starts, "mixed_roots_found": mixed, "ok": mixed == 0}
    out["two_cell"] = two
    # V10: pinning bound S2: a single depolarized cell persists at d = 0.99 (1 - a)^2 / (4 z)
    v10 = []
    for kind, size, z in (("ring", 50, 2), ("sheet", 20, 4), ("spheroid", cfg.radius, 12)):
        Tg = tissue(kind, size)
        cell = order_from(Tg, [0.0, 0.0, 0.0])[:1] if kind == "spheroid" else np.array([0])
        assert Tg.deg[cell[0]] == z
        for a in cfg.v8_a:
            r = control(Tg, cell, a, 0.99 * (1 - a) ** 2 / (4 * z), cfg, tr)
            v10.append({"geometry": Tg.name, "z": z, "a": a, "d": 0.99 * (1 - a) ** 2 / (4 * z),
                        "outcome": r["outcome"], "ok": r["outcome"] == "persists"})
    out["pinning"] = v10
    # O1: lasting depolarizing drive in an isolated cell: relapse after the stimulus iff j_onc > -f(u_minus)
    T1 = tissue("alltoall", 1)
    o1 = []
    for a in cfg.o1_a:
        jb = amp_value("jB", a, cfg)

        def relapse(jo):
            ue, _, _, _ = evolve(T1, np.array([1.0]), 0.0, cfg.tau_max, a, 0.0, np.array([jo]), cfg, events=("stat",))
            r = run_stim(T1, ue, 0.0, np.array([0]), a, 0.0, jb, cfg.tau_on, cfg, tr, j_onc=jo)
            return r["outcome"] != "normalized"

        lo, hi = 0.0, 2.0 * j_sn_low(a)
        assert relapse(hi) and not relapse(1e-9)
        while hi - lo > 0.002 * j_sn_low(a):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if relapse(mid) else (mid, hi)
        o1.append({"a": a, "boundary_sim": 0.5 * (lo + hi), "boundary_theory": j_sn_low(a),
                   "ratio": 0.5 * (lo + hi) / j_sn_low(a), "ok": abs(0.5 * (lo + hi) / j_sn_low(a) - 1) <= 0.02})
    out["lasting_drive"] = o1
    out["tracker"] = {"samples": tr.samples, "locked_samples": tr.locked, "violations": tr.viol}
    out["elapsed_s"] = time.time() - t0
    return out


def stage_v4ball(cfg):
    """V4 on a large close-packed ball with a central ball patch; explicit solver (the system is not stiff here)."""
    t0 = time.time()
    T = tissue("spheroid", cfg.big_radius)
    order = patch_order(T, "spheroid", cfg.big_radius, "centre")
    c = cfg.copy(solver="rk4")
    tr = Tracker()
    res = []
    for d in cfg.v4_ball_d:
        a = cfg.v4_ball_a
        rc = critical_radius_theory(a, 2.0 * d, 3)  # close packing: D = d z/(2 dim) = 2d
        nth = 4.0 * math.pi * math.sqrt(2.0) / 3.0 * rc ** 3
        r = critical_n(T, order, a, d, c, tr, lo=int(nth / 8), hi=min(T.N, int(nth * 3)), rel_tol=cfg.nc_rel_tol)
        r.update({"a": a, "d": d, "N": T.N, "R_theory": rc,
                  "R_sim": (3.0 * r["n_c"] / (4.0 * math.pi * math.sqrt(2.0))) ** (1.0 / 3.0), "geometry": T.name})
        res.append(r)
        print("  V4 ball", a, d, r["n_c"], round(r["R_sim"], 3), round(rc, 3), flush=True)
    return {"stage": "v4ball", "critical_ball": res, "nc_rel_tol": cfg.nc_rel_tol,
            "tracker": {"samples": tr.samples, "locked_samples": tr.locked, "violations": tr.viol},
            "elapsed_s": time.time() - t0}


# ----------------------------------------------------------------------------------------------
# the spheroid ensemble (criteria E1 to E5, E7; V6)
# ----------------------------------------------------------------------------------------------
def ensemble_sizes(cfg, N):
    out = []
    for s in cfg.ensemble:
        n = int(round(N / float(s[2:]))) if str(s).startswith("N/") else int(s)
        if n not in out:
            out.append(n)
    return sorted(out)


def _ensemble_task(p):
    cfg = Cfg(**p["cfg"])
    a, d = p["a"], p["d"]
    t0 = time.time()
    T = tissue("spheroid", cfg.radius)
    order = patch_order(T, "spheroid", cfg.radius, "surface")
    tr = Tracker()
    runs, recs = 0, []
    amps = {s: amp_value(s, a, cfg) for s in cfg.amps}
    for n in ensemble_sizes(cfg, T.N):
        patch = order[:n]
        c = control(T, patch, a, d, cfg, tr)
        runs += 1
        rec = {"n": n, "ctrl": c["outcome"], "ctrl_tau": c["tau"], "ctrl_n_above": c["n_above"],
               "est_reason": c["est_reason"], "n_above_est": int((c["u_est"] > a).sum())}
        if c["outcome"] != "normalized":
            rec["stim"] = {}
            for name, j in amps.items():
                pv = run_stim(T, c["u0"], 0.0, patch, a, d, j, cfg.tau_on, cfg, tr)
                af = run_stim(T, c["u_est"], c["t_est"], patch, a, d, j, cfg.tau_on, cfg, tr)
                rec["stim"][name] = {"prev": slim(pv), "after": slim(af)}
                runs += 2
        recs.append(rec)
    # the shortcut "control normalized => stimulated normalized" (monotonicity) is checked on the largest such patch
    shortcut = None
    normed = [r["n"] for r in recs if r["ctrl"] == "normalized"]
    if normed:
        patch = order[:max(normed)]
        u0 = np.zeros(T.N)
        u0[patch] = 1.0
        pv = run_stim(T, u0, 0.0, patch, a, d, amps[cfg.amps[-1]], cfg.tau_on, cfg, tr)
        runs += 1
        shortcut = pv["outcome"] == "normalized"
    return {"ia": p["ia"], "id": p["id"], "recs": recs, "amps": amps, "samples": tr.samples, "locked": tr.locked,
            "viol": tr.viol, "runs": runs, "shortcut_ok": shortcut, "elapsed_s": time.time() - t0}


def pool_map(fn, tasks, jobs):
    if jobs <= 1:
        return [fn(t) for t in tasks]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, tasks))


def stage_ensemble(cfg):
    t0 = time.time()
    T = tissue("spheroid", cfg.radius)
    d_grid = [cfg.d_base * 4.0 ** m for m in cfg.d_exponents]
    tasks = [{"cfg": cfg.__dict__, "a": a, "d": d, "ia": ia, "id": i_d}
             for ia, a in enumerate(cfg.a_grid) for i_d, d in enumerate(d_grid)]
    res = pool_map(_ensemble_task, tasks, cfg.jobs)
    recs = [[None] * len(d_grid) for _ in cfg.a_grid]
    amps = [None] * len(cfg.a_grid)
    for r in res:
        recs[r["ia"]][r["id"]] = r["recs"]
        amps[r["ia"]] = r["amps"]
    sc = [r["shortcut_ok"] for r in res if r["shortcut_ok"] is not None]
    return {"stage": "ensemble", "N": T.N, "a_grid": cfg.a_grid, "d_grid": d_grid, "d_exponents": cfg.d_exponents,
            "sizes": ensemble_sizes(cfg, T.N), "amp_names": cfg.amps, "amps_by_a": amps, "records": recs,
            "runs": sum(r["runs"] for r in res), "shortcut_checks": len(sc), "shortcut_confirmed": int(sum(sc)),
            "tracker": {"samples": sum(r["samples"] for r in res), "locked_samples": sum(r["locked"] for r in res),
                        "violations": sum(r["viol"] for r in res)},
            "cpu_s": sum(r["elapsed_s"] for r in res), "elapsed_s": time.time() - t0}


# ----------------------------------------------------------------------------------------------
# drive, durability, reach, precedent, documentary, post-hoc stages
# ----------------------------------------------------------------------------------------------
def min_drive(T, patch, a, d, tau_on, cfg, tr):
    """Smallest stimulus (in multiples of j_sn) on the patch, from tau = 0 for tau_on, that ends normalized."""
    if control(T, patch, a, d, cfg, tr)["outcome"] == "normalized":
        return 0.0
    u0 = np.zeros(T.N)
    u0[patch] = 1.0

    def ok(m):
        return run_stim(T, u0, 0.0, patch, a, d, m * j_sn(a), tau_on, cfg, tr)["outcome"] == "normalized"

    lo, hi = 0.0, 2.0
    while not ok(hi):
        lo, hi = hi, hi * 4.0
        if hi > 4096:
            return float("inf")
    while hi - lo > 0.01 * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def stage_drive(cfg):
    t0 = time.time()
    T = tissue("spheroid", cfg.radius)
    order = patch_order(T, "spheroid", cfg.radius, "surface")
    n = int(round(T.N / 16.0))
    patch = order[:n]
    a = cfg.a0
    tr = Tracker()
    d_grid = [cfg.d_base * 4.0 ** m for m in cfg.d_exponents]
    out = {"stage": "drive", "a": a, "n": n, "N": T.N, "d_grid": d_grid, "j_sn": j_sn(a), "j_B": amp_value("jB", a, cfg)}
    # V7: the drive needed, along the coupling grid, and the uncoupled limit with a long stimulus
    out["min_drive"] = [min_drive(T, patch, a, d, cfg.tau_on, cfg, tr) for d in d_grid]
    out["min_drive_d0_tau_on"] = min_drive(T, patch, a, 0.0, cfg.tau_on, cfg, tr)
    out["min_drive_d0_long"] = min_drive(T, patch, a, 0.0, cfg.tau_long, cfg, tr)
    out["tau_long"] = cfg.tau_long
    print("  V7", out["min_drive"], out["min_drive_d0_tau_on"], out["min_drive_d0_long"], flush=True)
    # duration of the stimulus needed at 1.5 j_sn (reported; model.md section 5)
    u0 = np.zeros(T.N)
    u0[patch] = 1.0
    dur = []
    for d in [0.0] + d_grid:
        if control(T, patch, a, d, cfg, tr)["outcome"] == "normalized":
            dur.append({"d": d, "control": "normalized"})
            continue
        row = {"d": d, "control": "not normalized", "by_duration": {}}
        for tau in cfg.durations:
            row["by_duration"][str(tau)] = run_stim(T, u0, 0.0, patch, a, d, 1.5 * j_sn(a), tau, cfg, tr)["outcome"]
        ok = [tau for tau in cfg.durations if row["by_duration"][str(tau)] == "normalized"]
        row["shortest_normalizing"] = min(ok) if ok else None
        dur.append(row)
    out["duration"] = dur
    # tau_on = 50 against 500 (model.md section 5), prevention at 1.5 j_sn, n = N/16, the whole grid
    same, total, diff = 0, 0, []
    for a2 in cfg.a_grid:
        for d in d_grid:
            if control(T, patch, a2, d, cfg, tr)["outcome"] == "normalized":
                continue
            o1 = run_stim(T, u0, 0.0, patch, a2, d, 1.5 * j_sn(a2), cfg.tau_on, cfg, tr)["outcome"]
            o2 = run_stim(T, u0, 0.0, patch, a2, d, 1.5 * j_sn(a2), 10 * cfg.tau_on, cfg, tr)["outcome"]
            total += 1
            same += o1 == o2
            if o1 != o2:
                diff.append({"a": a2, "d": d, "tau_on": o1, "ten_tau_on": o2})
    out["tau_on_check"] = {"compared": total, "same_outcome": same, "different": diff}
    # time courses for the figure and the durability statement: weak coupling, below and above the saddle-node drive
    d_tc = d_grid[0]
    tcs = {}
    for name, m in (("0.5jsn", 0.5), ("1.5jsn", 1.5)):
        series = [(0.0, 1.0, n)]
        r = run_stim(T, u0, 0.0, patch, a, d_tc, m * j_sn(a), cfg.tau_on, cfg.copy(stim_samples=100), tr, series=series)
        tcs[name] = {"d": d_tc, "series": series, "outcome": r["outcome"], "n_off": r["n_off"], "tau_end": r["tau"],
                     "changed_frac": r["changed_frac"]}
    out["timecourse"] = tcs
    # lasting depolarizing drive in the patch cells (reading "the oncogene keeps pushing"), reported
    onc = []
    for a2 in cfg.o1_a:
        for d in (cfg.d_base / 1024.0, cfg.d_base / 64.0, cfg.d_base):
            for mo in (0.0, 0.5, 1.5):
                jo = mo * j_sn_low(a2)
                r = run_stim(T, u0, 0.0, patch, a2, d, amp_value("jB", a2, cfg), cfg.tau_on, cfg, tr, j_onc=jo)
                onc.append({"a": a2, "d": d, "j_onc_over_bound": mo, "n_off": r["n_off"], "outcome": r["outcome"],
                            "n_above_final": r["n_above"], "changed_frac": r["changed_frac"]})
    out["lasting_drive_patch"] = onc
    out["tracker"] = {"samples": tr.samples, "locked_samples": tr.locked, "violations": tr.viol}
    out["elapsed_s"] = time.time() - t0
    return out


def reach_profile(a, d, cfg, n_ring, src):
    T = ring_graph(n_ring)
    T.free[:src] = 0.0
    u0 = np.zeros(n_ring)
    u0[:src] = 1.0
    u, t, reason, _ = evolve(T, u0, 0.0, cfg.tau_max, a, d, None, cfg.copy(rtol=1e-9, atol=1e-13),
                             events=("stat",), tol=1e-10)
    prof = u[src:src + (n_ring - src) // 2]  # prof[k-1] is the cell k diameters from the edge of the source
    return prof, reason


def stage_reach(cfg):
    """E6: how far from a clamped depolarized source the stationary depolarization exceeds eps (ring, T4)."""
    t0 = time.time()
    a, d = cfg.a0, cfg.d_base
    eps = cfg.eps_mv / cfg.dV
    lo_cells = int(round(cfg.range_mm[0] * 1000.0 / cfg.cell_um))
    hi_cells = int(round(cfg.range_mm[1] * 1000.0 / cfg.cell_um))

    def measure(dd):
        prof, reason = reach_profile(a, dd, cfg, cfg.reach_ring, cfg.reach_source)
        below = np.nonzero(prof < eps)[0]
        x = int(below[0] + 1) if len(below) else None
        m = (prof < 1e-3) & (prof > 1e-7)
        k = np.nonzero(m)[0] + 1.0
        lam = float(-1.0 / np.polyfit(k, np.log(prof[m]), 1)[0]) if m.sum() > 5 else None
        return x, lam, reason, prof

    x, lam, reason, prof = measure(d)
    out = {"stage": "reach", "a": a, "d": d, "eps_mV": cfg.eps_mv, "ring": cfg.reach_ring, "source": cfg.reach_source,
           "x_eps_cells": x, "lambda_fit": lam, "lambda_theory": math.sqrt(d / a), "end": reason,
           "ref_cells": [lo_cells, hi_cells], "profile_mV": [float(v * cfg.dV) for v in prof[:400]]}
    need = {}
    for target in (lo_cells, hi_cells):
        dd = d * (target / x) ** 2  # continuum scaling: lengths grow like sqrt(d) (T4)
        best = None
        for _ in range(5):
            xx = measure(dd)[0]
            if xx is None:
                break
            if best is None or abs(xx - target) < abs(best[1] - target):
                best = (dd, xx)
            if xx == target:
                break
            dd *= (target / xx) ** 2
        need[str(target)] = {"d": best[0], "multiple_of_d_base": best[0] / cfg.d_base, "x_eps_cells_at_that_d": best[1],
                             "edge_rate_per_s": best[0] * cfg.k} if best else None
    out["coupling_needed"] = need
    out["elapsed_s"] = time.time() - t0
    return out


def stage_precedent(cfg):
    """X1: model-to-model. The private library reports, for 258 of 859 cells seeded at -20 mV and 1x coupling,
    all cells below the threshold at 800 ms (README, 'Bistable voltage comparison'). Same question on this
    script's own contact graph."""
    t0 = time.time()
    T = tissue("spheroid", cfg.radius)
    order = patch_order(T, "spheroid", cfg.radius, "surface")
    a = cfg.a0
    tr = Tracker()
    tau_ref = cfg.x1_time_s * cfg.k
    rows = []
    for seeds in cfg.x1_seeds:
        for mult in cfg.x1_mult:
            u0 = np.zeros(T.N)
            u0[order[:seeds]] = 1.0
            d = mult * cfg.d_base
            u, t, reason, _ = evolve(T, u0, 0.0, tau_ref, a, d, None, cfg, events=())
            r = control(T, order[:seeds], a, d, cfg, tr)
            rows.append({"seeds": seeds, "coupling_mult": mult, "n_above_at_ref_time": int((u > a).sum()),
                         "max_mV_at_ref_time": float(cfg.v_l + cfg.dV * u.max()), "final": r["outcome"],
                         "final_tau": r["tau"], "final_time_s": r["tau"] / cfg.k})
    return {"stage": "precedent", "N": T.N, "a": a, "ref_time_s": cfg.x1_time_s, "ref_tau": tau_ref, "rows": rows,
            "tracker": {"samples": tr.samples, "locked_samples": tr.locked, "violations": tr.viol},
            "elapsed_s": time.time() - t0}


def verify_vendored():
    bad = []
    for rel, sha in VENDORED.items():
        p = DATA / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(rel)
    return bad


def stage_document(cfg):
    """D1: what the 2016 text says about the state after the light is off and about cell death. A text search
    with the terms fixed in prereg.json, on the vendored copy (SHA-256 verified)."""
    assert not verify_vendored(), "vendored source text missing or changed"
    lines = (DATA / "sources/voltage-2016-optogenetic-tumor.txt").read_text().split("\n")
    terms = ["apopto", "death", "necro", "caspase", "kill", "persist", "recur", "relapse", "light off", "after", "stage 45"]
    extra = ["stages 45", "regress", "remission", "normaliz", "washout", "withdraw", "turned off", "viab", "tunel"]
    hits = {}
    for term in terms + extra:
        hl = [i + 1 for i, ln in enumerate(lines) if term in ln.lower()]
        ctx = []
        for i in hl[:6]:
            p = lines[i - 1].lower().find(term)
            ctx.append({"line": i, "text": lines[i - 1][max(0, p - 110):p + 130]})
        hits[term] = {"lines": hl, "preregistered_term": term in terms, "context": ctx}
    return {"stage": "document", "file": "sources/voltage-2016-optogenetic-tumor.txt", "n_lines": len(lines),
            "sha256": VENDORED["sources/voltage-2016-optogenetic-tumor.txt"], "hits": hits}


def stage_posthoc(cfg):
    """P1, post hoc and NOT pre-registered: the fraction of randomly chosen depolarized cells above which the
    whole tissue depolarizes, at the asymmetry a = 0.40 that the stable points and divide of Carvalho 2021
    (doi:10.1038/s41598-021-92951-0; -57, -2 and -35 mV) would give a cubic. That paper's model is different
    (sigmoidal channels, gated junctions, Moore neighbourhoods); it reports about 25% (2D) and 39% (3D)."""
    t0 = time.time()
    a = cfg.p1_a
    tr = Tracker()
    rows = []
    for kind, size in (("sheet", cfg.p1_sheet), ("spheroid", cfg.p1_radius)):
        T = tissue(kind, size)
        for d in cfg.p1_d:
            for s in range(cfg.p1_seeds):
                order = np.random.default_rng(cfg.seed + s).permutation(T.N)
                lo, hi = 0, T.N
                while hi - lo > max(1, int(0.005 * T.N)):
                    mid = (lo + hi) // 2
                    if control(T, order[:mid], a, d, cfg, tr)["outcome"] == "spread":
                        hi = mid
                    else:
                        lo = mid
                rows.append({"geometry": T.name, "N": T.N, "d": d, "seed": cfg.seed + s, "fraction_for_spread": hi / T.N})
                print("  P1", T.name, d, s, hi / T.N, flush=True)
    return {"stage": "posthoc", "a": a, "rows": rows, "preregistered": False,
            "tracker": {"samples": tr.samples, "locked_samples": tr.locked, "violations": tr.viol},
            "elapsed_s": time.time() - t0}


STAGE_FUNCS = {"verify": stage_verify, "v4ball": stage_v4ball, "ensemble": stage_ensemble, "drive": stage_drive,
               "reach": stage_reach, "precedent": stage_precedent, "document": stage_document, "posthoc": stage_posthoc}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None if math.isnan(o) else str(o)
    return o


def run_stage(name, cfg):
    STAGES.mkdir(parents=True, exist_ok=True)
    print(f"stage {name} ...", flush=True)
    out = STAGE_FUNCS[name](cfg)
    out["command"] = " ".join([Path(sys.argv[0]).name] + sys.argv[1:])
    out["seed"] = cfg.seed
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (STAGES / f"{name}.json").write_text(json.dumps(jsonable(out), indent=1))
    print(f"stage {name} done in {out.get('elapsed_s', 0):.0f} s", flush=True)
    return out


# ----------------------------------------------------------------------------------------------
# rules pinned in Lean, tested on this script's own output
# ----------------------------------------------------------------------------------------------
def pinned_rule_checks(cfg, sign=1.0):
    """Each rule proved in Lean (R0: lean/Delphi/BioelectricMemory.lean; R1-R3: claim-sources/
    cancer-cell-cooperation/lean/BistableNormalization.lean), tested on simulated output. sign = -1 is the
    broken variant (coupling with the wrong sign), which must fail."""
    res = []
    rng = np.random.default_rng(cfg.seed)
    a = cfg.a0

    def attempt(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:  # the broken variant may blow up; that is a failure of the rule test
            ok, detail = False, f"integration failed ({type(e).__name__})"
        res.append((name, bool(ok), detail))

    def r0(side):
        T = fcc_ball(2.5)
        T.sign = sign
        u0 = rng.uniform(-0.2, a - 0.02, T.N) if side == "below" else rng.uniform(a + 0.02, 1.2, T.N)
        _, _, _, smp = evolve(T, u0, 0.0, 20.0, a, 0.4, None, cfg, events=(), samples=200)
        bad = sum((y.max() >= a) if side == "below" else (y.min() <= a) for _, y in smp)
        return bad == 0, f"{bad} of {len(smp)} samples left the basin"

    attempt("R0 below-threshold basin invariant (network_hyper_basin_invariant)", lambda: r0("below"))
    attempt("R0 above-threshold basin invariant (network_depol_basin_invariant)", lambda: r0("above"))

    def r1():
        ok = True
        for fac in (1.02, 0.98):
            u, _ = clamp_case(a, fac * (1 - a) ** 2 / 4, 1.0, 0.0, cfg, sign=sign)
            ok &= (u < a) if fac > 1 else (u > a)
            u, _ = clamp_case(a, fac * a * a / 4, 0.0, 1.0, cfg, sign=sign)
            ok &= (u > a) if fac > 1 else (u < a)
        return ok, "clamp thresholds (1-a)^2/4 and a^2/4 at +-2%"

    attempt("R1 clamp thresholds, sharp (normalized_by_polarized_neighbours and mirror)", r1)

    def r2():
        ok = True
        for aa in np.linspace(0.05, 0.95, 19):
            gap = potential(1.0, aa) - potential(0.0, aa)
            ok &= abs(gap - (2 * aa - 1) / 12) < 1e-12
            if abs(aa - 0.5) > 1e-9:
                ok &= (gap > 0) == ((1 - aa) ** 2 / 4 < aa * aa / 4)
        return ok, "well gap (2a-1)/12 and its sign against the two thresholds, 19 values of a"

    attempt("R2 deeper well (potential_gap, normalizing_easier_iff_polarized_well_deeper)", r2)

    def r3a():
        x, y = rng.uniform(-2, 3, 20000), rng.uniform(-2, 3, 20000)
        worst = ((f(x, a) - f(y, a)) * (x - y) - max_slope(a) * (x - y) ** 2).max()
        return worst <= 1e-12, f"largest excess {worst:.2e} over 20000 pairs"

    attempt("R3 one-sided Lipschitz bound (drift_one_sided_lipschitz)", r3a)

    def r3b():
        T = complete_graph(5)
        T.sign = sign
        worst = 0.0
        for _ in range(10):
            u, _, _, _ = evolve(T, rng.uniform(0, 1, 5), 0.0, 5000.0, 0.3, 1.05 * max_slope(0.3) / 5, None,
                                cfg.copy(rtol=1e-10, atol=1e-13), events=("stat",), tol=1e-10)
            worst = max(worst, float(u.max() - u.min()))
        return worst < 1e-6, f"worst final spread {worst:.2e} over 10 starts"

    attempt("R3 mean-field coupling above the bound: uniform final states (meanfield_equilibria_uniform)", r3b)
    return res


def self_test(cfg):
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""), flush=True)

    tr = Tracker()
    a = cfg.a0
    # 1 vendored files
    bad = verify_vendored()
    check("SHA-256 of the vendored source texts", not bad, ", ".join(bad))
    # 2 T1 by substitution: -c U' = D U'' + f(U) with U' = -U(1-U)/w, U'' = U(1-U)(1-2U)/w^2, w = sqrt(2D)
    worst = 0.0
    for aa in (0.2, 0.5, 23 / 45, 0.8):
        for D in (0.5, 2.0, 19.0):
            U = 1.0 / (1.0 + np.exp(np.linspace(-30, 30, 2001) / math.sqrt(2 * D)))
            w = math.sqrt(2 * D)
            res = front_speed_theory(aa, D) * (-U * (1 - U) / w) + D * U * (1 - U) * (1 - 2 * U) / w ** 2 + f(U, aa)
            worst = max(worst, float(np.abs(res).max()))
    check("travelling front solves the continuum equation (T1)", worst < 1e-12, f"largest residual {worst:.1e}")
    # 3 conservation: passive coupling moves charge between cells and creates none
    T = tissue("spheroid", 3.0)
    rng = np.random.default_rng(cfg.seed)
    u = rng.uniform(-1, 2, T.N)
    tot = abs(float((T.L @ u).sum()))
    sym = abs(T.L - T.L.T).max()
    centre = order_from(T, [0, 0, 0])[0]
    check("coupling conserves the total (rows of the Laplacian sum to zero, symmetric)", tot < 1e-9 and sym == 0,
          f"|sum| = {tot:.1e}")
    big = fcc_ball(12.0)
    dens = big.N / (math.sqrt(2.0) * 4.0 / 3.0 * math.pi * 12.0 ** 3)
    check("close packing: 12 neighbours in the interior, density sqrt(2) per unit volume within 2% (ball of radius 12)",
          T.deg[centre] == 12 and big.deg.max() == 12 and abs(dens - 1) < 0.02,
          f"N = {big.N}, ratio {dens:.4f}; the default spheroid (radius {cfg.radius:g}) has {tissue('spheroid', cfg.radius).N} cells")
    # 4 energy never increases without drive (S4)
    u0 = np.zeros(T.N)
    u0[patch_order(T, "spheroid", 3.0, "surface")[:20]] = 1.0
    _, _, _, smp = evolve(T, u0, 0.0, 40.0, 0.4, 0.3, None, cfg, events=(), samples=200)
    E = np.array([T.energy(y, 0.4, 0.3) for _, y in smp])
    check("energy is non-increasing along a run (S4)", np.all(np.diff(E) <= 1e-9), f"largest increase {np.diff(E).max():.1e}")
    # 5 known answers for an isolated cell
    T1 = tissue("alltoall", 1)
    up = evolve(T1, np.array([a + 0.01]), 0, 500, a, 0.0, None, cfg, events=("stat",))[0][0]
    dn = evolve(T1, np.array([a - 0.01]), 0, 500, a, 0.0, None, cfg, events=("stat",))[0][0]
    check("isolated cell goes to the state on its side of the threshold", abs(up - 1) < 1e-5 and abs(dn) < 1e-5)
    weak = run_stim(T1, np.array([1.0]), 0.0, np.array([0]), a, 0.0, 0.98 * j_sn(a), 2000.0, cfg, tr)
    strong = run_stim(T1, np.array([1.0]), 0.0, np.array([0]), a, 0.0, 1.02 * j_sn(a), 2000.0, cfg, tr)
    check("saddle-node drive j_sn: 0.98 j_sn is transient (cell returns), 1.02 j_sn normalizes for good",
          weak["outcome"] == "spread" and strong["outcome"] == "normalized", f'{weak["outcome"]} / {strong["outcome"]}')
    # 6 front speed and its symmetry
    s1, s2 = front_speed(0.3, 16.0, cfg), front_speed(0.7, 16.0, cfg)
    check("front speed on the ring within 5% of sqrt(d/2)(1-2a) at d = 16, a = 0.3",
          abs(s1["c_sim"] / s1["c_theory"] - 1) <= 0.05, f'{s1["c_sim"]:.4f} against {s1["c_theory"]:.4f}')
    check("symmetry c(a, d) = -c(1-a, d)", abs(s1["c_sim"] + s2["c_sim"]) < 1e-3 * abs(s1["c_sim"]),
          f'{s1["c_sim"]:.6f}, {s2["c_sim"]:.6f}')
    # 7 two cells, a = 1/2
    T2 = tissue("alltoall", 2)
    d = 0.95 / 12
    u = evolve(T2, np.array([1.0, 0.0]), 0, 20000, 0.5, d, None, cfg.copy(rtol=1e-10, atol=1e-13), events=("stat",), tol=1e-10)[0]
    s = math.sqrt(0.25 - 2 * d)
    check("two cells, a = 1/2: stable mixed state at 1/2 +- sqrt(1/4 - 2d) below d = 1/12",
          abs(u[0] - 0.5 - s) < 1e-5 and abs(u[1] - 0.5 + s) < 1e-5)
    # 8 the rules pinned in Lean hold on the output, and a broken variant fails them
    rules = pinned_rule_checks(cfg)
    for name, ok, detail in rules:
        check("Lean-pinned rule: " + name, ok, detail)
    broken = pinned_rule_checks(cfg, sign=-1.0)
    nfail = sum(not ok for _, ok, _ in broken)
    check("broken variant (coupling with the wrong sign) fails the pinned rules", nfail >= 1,
          f"{nfail} of {len(broken)} rule tests fail, as they must: "
          + "; ".join(n.split(" (")[0] for n, ok, _ in broken if not ok))
    # 9 comparison principle: nested patches give ordered solutions
    order = patch_order(T, "spheroid", 3.0, "surface")
    ya = np.zeros(T.N)
    yb = np.zeros(T.N)
    ya[order[:8]] = 1.0
    yb[order[:16]] = 1.0
    ua = evolve(T, ya, 0, 5.0, 0.45, 0.2, None, cfg, events=())[0]
    ub = evolve(T, yb, 0, 5.0, 0.45, 0.2, None, cfg, events=())[0]
    check("nested patches give ordered solutions (cooperative system)", (ua <= ub + 1e-6).all())
    # 10 the shortcut of the ensemble: a patch normalized without stimulus is normalized with one
    c = control(T, order[:8], 0.6, 2.0, cfg, tr)
    pv = run_stim(T, c["u0"], 0.0, order[:8], 0.6, 2.0, amp_value("jB", 0.6, cfg), cfg.tau_on, cfg, tr)
    check("control normalized implies stimulated normalized (sample)", c["outcome"] == "normalized" and pv["outcome"] == "normalized")
    # 11 basin invariance on every sampled state of this self-test (rule R0)
    check("no sampled state left a basin after entering it (R0)", tr.viol == 0, f"{tr.locked} locked samples")
    # 12 determinism
    r1 = np.random.default_rng(cfg.seed).uniform(size=3)
    r2 = np.random.default_rng(cfg.seed).uniform(size=3)
    c2 = control(T, order[:8], 0.6, 2.0, cfg, Tracker())
    check("fixed seed and deterministic integration reproduce the same numbers", (r1 == r2).all() and c2["tau"] == c["tau"])
    npass = sum(ok for _, ok in checks)
    print(f"SELF-TEST {'PASSED' if npass == len(checks) else 'FAILED'}: {npass}/{len(checks)} checks passed "
          f"(seed {cfg.seed}; the broken variant failed as required)")
    return npass == len(checks)


# ----------------------------------------------------------------------------------------------
# report: criteria of prereg.json, metrics.csv, figure, result.json
# ----------------------------------------------------------------------------------------------
def load_stage(name):
    p = STAGES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ens_tables(E, mode):
    """Per grid point: control incidence and, per amplitude, paired control/prevention incidence and the share of
    established patches normalized after formation. mode 'count': unresolved = not normalized; 'exclude': dropped."""
    nA, nD = len(E["a_grid"]), len(E["d_grid"])
    Ic = np.full((nA, nD), np.nan)
    Isp = np.full((nA, nD), np.nan)
    tab = {amp: {"Ic": np.full((nA, nD), np.nan), "Is": np.full((nA, nD), np.nan), "den": np.zeros((nA, nD), int),
                 "Sa": np.full((nA, nD), np.nan), "n_est": np.zeros((nA, nD), int)} for amp in E["amp_names"]}
    for ia in range(nA):
        for i_d in range(nD):
            recs = E["records"][ia][i_d]
            keep = [r for r in recs if mode == "count" or r["ctrl"] != "unresolved"]
            if keep:
                Ic[ia, i_d] = sum(r["ctrl"] != "normalized" for r in keep) / len(keep)
                Isp[ia, i_d] = sum(r["ctrl"] == "spread" for r in keep) / len(keep)
            for amp in E["amp_names"]:
                pairs, est = [], []
                for r in recs:
                    o = "normalized" if r["ctrl"] == "normalized" else r["stim"][amp]["prev"]["outcome"]
                    if mode == "count" or (r["ctrl"] != "unresolved" and o != "unresolved"):
                        pairs.append((r["ctrl"], o))
                    if r["ctrl"] != "normalized":
                        oa = r["stim"][amp]["after"]["outcome"]
                        if mode == "count" or (r["ctrl"] != "unresolved" and oa != "unresolved"):
                            est.append(oa)
                t = tab[amp]
                t["den"][ia, i_d] = len(pairs)
                if pairs:
                    t["Ic"][ia, i_d] = sum(c != "normalized" for c, _ in pairs) / len(pairs)
                    t["Is"][ia, i_d] = sum(o != "normalized" for _, o in pairs) / len(pairs)
                t["n_est"][ia, i_d] = len(est)
                if est:
                    t["Sa"][ia, i_d] = sum(o == "normalized" for o in est) / len(est)
    return Ic, Isp, tab


def eval_E(E, mode, cfg):
    Ic, Isp, tab = ens_tables(E, mode)
    jb = E["amp_names"][-1]
    res = {}
    ev = Ic > 0
    res["n_evaluable"] = int(np.nansum(ev))
    res["n_grid"] = int(Ic.size)
    # E1
    raised, strict = 0, 0
    for amp in E["amp_names"]:
        t = tab[amp]
        e = t["Ic"] > 0
        raised += int(np.sum(t["Is"][e] > t["Ic"][e] + 1e-12))
        if amp == jb:
            strict = int(np.sum(t["Is"][e] < t["Ic"][e] - 1e-12))
    res["E1"] = {"points_raised": raised, "points_strictly_lower_jB": strict,
                 "outcome": "inconclusive" if res["n_evaluable"] == 0 else ("pass" if raised == 0 and strict > 0 else "fail")}
    # E2
    res["rel_reduction"] = {}
    for amp in E["amp_names"]:
        t = tab[amp]
        e = t["Ic"] > 0
        r = (t["Ic"][e] - t["Is"][e]) / t["Ic"][e]
        res["rel_reduction"][amp] = {"median": float(np.median(r)) if r.size else None, "min": float(r.min()) if r.size else None,
                                     "max": float(r.max()) if r.size else None, "n_points": int(r.size)}
    med = res["rel_reduction"][jb]["median"]
    if med is None:
        res["E2"] = {"median": None, "outcome": "inconclusive"}
    else:
        inR, inP = 0.16 <= med <= 0.48, 0.457 <= med <= 1.0
        res["E2"] = {"median": med, "in_band_R": inR, "in_band_P": inP,
                     "outcome": "pass" if inR and inP else "fail" if not inR and not inP else "inconclusive"}
    # E3 / E4
    res["after_share"] = {}
    for amp in E["amp_names"]:
        t = tab[amp]
        e = t["n_est"] > 0
        s = t["Sa"][e]
        res["after_share"][amp] = {"median": float(np.median(s)) if s.size else None, "min": float(s.min()) if s.size else None,
                                   "max": float(s.max()) if s.size else None, "n_points": int(s.size),
                                   "patches_normalized": int(np.nansum(t["Sa"][e] * t["n_est"][e]).round()),
                                   "patches_established": int(t["n_est"][e].sum())}
    nonmono = 0
    for ia in range(len(E["a_grid"])):
        for i_d in range(len(E["d_grid"])):
            for r in E["records"][ia][i_d]:
                if r["ctrl"] == "normalized":
                    continue
                seq = [r["stim"][amp]["after"]["outcome"] == "normalized" for amp in E["amp_names"]]
                nonmono += any(seq[i] and not seq[i + 1] for i in range(len(seq) - 1))
    s = res["after_share"][jb]
    res["E3"] = {"points_with_normalization": int(np.sum(tab[jb]["Sa"][tab[jb]["n_est"] > 0] > 0)), "non_monotone_patches": nonmono,
                 "outcome": "inconclusive" if s["n_points"] == 0 else
                 ("pass" if np.any(tab[jb]["Sa"][tab[jb]["n_est"] > 0] > 0) and nonmono == 0 else "fail")}
    res["E4"] = {"median": s["median"], "outcome": "inconclusive" if s["median"] is None else
                 ("pass" if 0.155 <= s["median"] <= 0.465 else "fail")}
    # E5: direction of the coupling effect on control incidence
    def direction(I):
        cnt = {"agrees": 0, "opposes": 0, "flat": 0, "non-monotone": 0}
        lab = {}
        for ia in range(I.shape[0]):
            for m in range(1, I.shape[1] - 1):
                lo, mid, hi = I[ia, m - 1], I[ia, m], I[ia, m + 1]
                if lo == mid == hi:
                    k = "flat"
                elif lo <= mid <= hi:
                    k = "agrees"
                elif lo >= mid >= hi:
                    k = "opposes"
                else:
                    k = "non-monotone"
                cnt[k] += 1
                lab[(ia, m)] = k
        return cnt, lab

    cnt, lab = direction(Ic)
    ia0 = int(np.argmin(np.abs(np.array(E["a_grid"]) - cfg.a0)))
    id0 = int(np.argmin(np.abs(np.array(E["d_grid"]) - cfg.d_base)))
    at_default = lab.get((ia0, id0))
    res["E5"] = {"counts": cnt, "at_default": at_default, "counts_spread": direction(Isp)[0],
                 "outcome": "pass" if cnt["agrees"] > cnt["opposes"] and at_default != "opposes"
                 else "fail" if cnt["opposes"] > cnt["agrees"] else "inconclusive"}
    # E7: does the suppression by the stimulus need coupling? (a = default)
    t = tab[jb]

    def share(i_d):
        recs = [r for r in E["records"][ia0][i_d] if r["ctrl"] != "normalized"
                and (mode == "count" or (r["ctrl"] != "unresolved" and r["stim"][jb]["prev"]["outcome"] != "unresolved"))]
        if not recs:
            return None, 0
        return sum(r["stim"][jb]["prev"]["outcome"] == "normalized" for r in recs) / len(recs), len(recs)

    lo_share, lo_n = share(0)
    use = id0
    hi_share, hi_n = share(use)
    if hi_share is None:  # prereg: "evaluated at the largest d of the grid where one does" survive
        for use in range(len(E["d_grid"]) - 1, -1, -1):
            hi_share, hi_n = share(use)
            if hi_share is not None:
                break
    if hi_share is None or lo_share is None or use == 0:
        res["E7"] = {"outcome": "inconclusive", "share_low_coupling": lo_share}
    else:
        res["E7"] = {"share_low_coupling": lo_share, "n_low": lo_n, "share_high_coupling": hi_share, "n_high": hi_n,
                     "d_high": E["d_grid"][use], "substituted": use != id0, "difference": abs(hi_share - lo_share),
                     "outcome": "pass" if abs(hi_share - lo_share) <= 0.05 else "fail"}
    res["tables"] = {"I_ctrl": Ic, "I_spread": Isp,
                     "I_prev": {amp: tab[amp]["Is"] for amp in tab}, "share_after": {amp: tab[amp]["Sa"] for amp in tab},
                     "n_established": {amp: tab[amp]["n_est"] for amp in tab}}
    return res


def durability_counts(E):
    """After the stimulus is removed: of the stimulated runs, how many were below threshold everywhere at light-off,
    how many of those stayed normalized (must be all, rule R0), how many relapsed or were finished by the neighbours."""
    out = {}
    for amp in E["amp_names"]:
        c = {"runs": 0, "all_below_at_off": 0, "all_below_at_off_and_final_normalized": 0,
             "not_all_below_at_off_but_final_normalized": 0, "final_not_normalized": 0,
             "fewer_above_at_off_but_final_not_normalized": 0, "changed_frac_sum": 0.0, "changed_runs": 0}
        for row in E["records"]:
            for recs in row:
                for r in recs:
                    if r["ctrl"] == "normalized":
                        continue
                    for prot in ("prev", "after"):
                        s = r["stim"][amp][prot]
                        c["runs"] += 1
                        below = s["n_off"] == 0
                        norm = s["outcome"] == "normalized"
                        c["all_below_at_off"] += below
                        c["all_below_at_off_and_final_normalized"] += below and norm
                        c["not_all_below_at_off_but_final_normalized"] += (not below) and norm
                        c["final_not_normalized"] += not norm
                        c["fewer_above_at_off_but_final_not_normalized"] += (not norm) and s["n_off"] < s["n_on"]
                        if s["changed_frac"] is not None:
                            c["changed_frac_sum"] += s["changed_frac"]
                            c["changed_runs"] += 1
        c["mean_fraction_of_depolarized_cells_changed_in_state"] = c["changed_frac_sum"] / c["changed_runs"] if c["changed_runs"] else None
        c["cells_removed"] = 0
        del c["changed_frac_sum"]
        out[amp] = c
    return out


def build_report(cfg, result_json=None, lean_log=None):
    S = {n: load_stage(n) for n in STAGE_FUNCS}
    missing = [n for n, v in S.items() if v is None and n != "posthoc"]
    crit, rows, numbers = {}, [], {}

    def add(cid, quantity, ref, kind, sim, resid, rule, outcome, detail=None):
        crit[cid] = {"outcome": outcome, "simulated": sim, "reference": ref, "criterion": rule, "detail": detail}
        rows.append([cid, quantity, ref, kind, sim, resid, rule, outcome])

    V = S["verify"]
    if V:
        fr = {(round(r["a"], 6), r["d"]): r for r in V["front"]}
        worst, det = 0.0, []
        for a in cfg.v1_a:
            r = fr[(round(a, 6), cfg.v1_d)]
            ratio = r["c_sim"] / r["c_theory"]
            worst = max(worst, abs(ratio - 1))
            det.append({"a": a, "c_sim": r["c_sim"], "c_theory": r["c_theory"], "ratio": ratio})
            rows.append([f"V1 a={a:g}", f"front speed on the ring, d={cfg.v1_d:g} (cells per unit tau)", r["c_theory"], "theory",
                         r["c_sim"], r["c_sim"] - r["c_theory"], "|c_sim/c_theory - 1| <= 0.05", "pass" if abs(ratio - 1) <= 0.05 else "fail"])
        crit["V1"] = {"outcome": "pass" if worst <= 0.05 else "fail", "simulated": worst, "reference": 0.05,
                      "criterion": "|c_sim/c_theory - 1| <= 0.05 at d = 16 for a in {0.30, 0.40, 0.60, 0.70}", "detail": det}
        numbers["front_speed_all"] = V["front"]
        moving = [r for r in V["front"] if not r["pinned"] and abs(r["c_sim"]) > 1e-6]
        viol = [r for r in moving if (r["c_sim"] > 0) != (r["a"] < 0.5)]
        add("V2", "moving fronts that advance the state with the shallower well (of 30 cases)", 0, "theory", len(viol), len(viol),
            "0 violations among moving fronts", "pass" if not viol else "fail",
            {"cases": len(V["front"]), "moving": len(moving), "pinned": len(V["front"]) - len(moving),
             "pinned_cases": [[r["a"], r["d"]] for r in V["front"] if r not in moving]})
        sh = {(round(r["a"], 6), r["d"]): r for r in V["critical_sheet"]}
        v4 = []
        for a in cfg.v4_a:
            for d in cfg.v4_d:
                r = sh[(round(a, 6), d)]
                v4.append(("sheet", a, d, r["R_sim"], r["R_theory"], r["n_c"], r["outcome_at_n_c"]))
        B = S["v4ball"]
        if B:
            for r in B["critical_ball"]:
                v4.append(("close-packed ball", r["a"], r["d"], r["R_sim"], r["R_theory"], r["n_c"], r["outcome_at_n_c"]))
        ok4 = True
        for g_, a, d, rs, rt, nc, oc in v4:
            ok = abs(rs / rt - 1) <= 0.30
            ok4 &= ok
            rows.append([f"V4 {g_} a={a:g} d={d:g}", "critical patch radius (cell diameters)", rt, "theory (eikonal estimate)", rs, rs - rt,
                         "|R_sim/R_c - 1| <= 0.30", "pass" if ok else "fail"])
        xs = [math.log(d) for d in cfg.v4_slope_d]
        ys = [math.log(sh[(round(cfg.v4_slope_a, 6), d)]["n_c"]) for d in cfg.v4_slope_d]
        slope = float(np.polyfit(xs, ys, 1)[0])
        rows.append(["V4 slope", f"slope of log n_c against log d on the sheet, a={cfg.v4_slope_a:g}", 1.0, "theory", slope, slope - 1.0,
                     "slope in [0.8, 1.2]", "pass" if 0.8 <= slope <= 1.2 else "fail"])
        complete = B is not None and len(v4) == 6
        crit["V4"] = {"outcome": ("pass" if ok4 and 0.8 <= slope <= 1.2 else "fail") if complete else "incomplete",
                      "simulated": {"cases": [{"geometry": g_, "a": a, "d": d, "R_sim": rs, "R_theory": rt, "ratio": rs / rt, "n_c": nc,
                                               "outcome_at_n_c": oc} for g_, a, d, rs, rt, nc, oc in v4], "slope": slope},
                      "reference": "R_c = (dim-1) sqrt(2D)/(1-2a); slope 1", "criterion": "all six within 30% and slope in [0.8, 1.2]"}
        v5 = [r for r in V["meanfield_limit"] if r["mult"] == max(cfg.v5_mult)]
        ok5 = True
        for r in v5:
            ok = abs(r["frac"] - r["a"]) <= 0.02
            ok5 &= ok
            rows.append([f"V5 a={r['a']:g}", f"critical patch fraction n_c/N at d = {r['mult']:g} d_base", r["a"], "theory (strong-coupling limit)",
                         r["frac"], r["frac"] - r["a"], "|n_c/N - a| <= 0.02", "pass" if ok else "fail"])
        crit["V5"] = {"outcome": "pass" if ok5 else "fail", "simulated": [{"a": r["a"], "n_c": r["n_c"], "N": r["N"], "frac": r["frac"]} for r in v5],
                      "reference": "a", "criterion": "|n_c/N - a| <= 0.02 at d = 64 d_base",
                      "detail": {"reported_not_deciding": [{"a": r["a"], "mult": r["mult"], "frac": r["frac"]} for r in V["meanfield_limit"]
                                                            if r["mult"] != max(cfg.v5_mult)]}}
        n8 = sum(r["ok"] for r in V["clamp"])
        add("V8", "clamp threshold cases that behave as rule R1 says (2% either side)", len(V["clamp"]), "proved (R1)", n8, n8 - len(V["clamp"]),
            "all 12 cases", "pass" if n8 == len(V["clamp"]) else "fail")
        n9 = sum(r["ok"] for r in V["meanfield_uniform"])
        two_ok = all(v["ok"] for v in V["two_cell"].values())
        add("V9", "all-to-all settings (of 9, 50 starts each) with only uniform final states; two-cell sharpness checks (of 3)",
            f"{len(V['meanfield_uniform'])} and 3", "proved (R3) / derived", f"{n9} and {sum(v['ok'] for v in V['two_cell'].values())}",
            None, "all", "pass" if n9 == len(V["meanfield_uniform"]) and two_ok else "fail",
            {"worst_spread": max(r["worst_spread"] for r in V["meanfield_uniform"]), "two_cell": V["two_cell"]})
        n10 = sum(r["ok"] for r in V["pinning"])
        nn10 = sum(r["outcome"] != "normalized" for r in V["pinning"])
        add("V10", "single depolarized cell persists at d = 0.99 (1-a)^2/(4z) (of 9 cases)", len(V["pinning"]), "theory (S2)", n10,
            n10 - len(V["pinning"]), "all 9 cases", "pass" if n10 == len(V["pinning"]) else "fail",
            {"cases": V["pinning"], "outcome_class_persists": f"{n10} of {len(V['pinning'])}",
             "cell_not_normalized": f"{nn10} of {len(V['pinning'])}",
             "note": "The check coded before the run requires the outcome class 'persists' (mixed and stationary). Every case that is not in that "
                     "class is listed above with its outcome. S2 as derived in model.md bounds only whether the depolarized cell can be pulled "
                     "down by its neighbours; it says nothing about whether the cell recruits them. Where the depolarized well is deeper "
                     "(a < 1/2) and the same coupling exceeds what a neighbour can resist, the single cell spreads instead of staying a "
                     "stationary mixed state. The criterion as coded therefore fails and is reported as failed; the tolerance was not changed."})
        o1 = V["lasting_drive"]
        for r in o1:
            rows.append([f"O1 a={r['a']:g}", "lasting depolarizing drive above which an isolated cell relapses after the stimulus", r["boundary_theory"],
                         "theory (-f(u_minus))", r["boundary_sim"], r["boundary_sim"] - r["boundary_theory"], "within 2%", "pass" if r["ok"] else "fail"])
        crit["O1"] = {"outcome": "pass" if all(r["ok"] for r in o1) else "fail", "simulated": o1, "reference": "-f(u_minus)",
                      "criterion": "within 2% for a in {0.40, 23/45, 0.60}"}
    Dr = S["drive"]
    if Dr:
        md = [float(x) for x in Dr["min_drive"]]
        incr = [(md[i], md[i + 1]) for i in range(len(md) - 1) if md[i + 1] > md[i] + 0.01 * max(1.0, md[i + 1])]
        lim = float(Dr["min_drive_d0_long"])
        ok7 = not incr and abs(lim - 1) <= 0.02
        add("V7", "smallest normalizing drive along the coupling grid (multiples of j_sn); uncoupled limit with a long stimulus",
            "non-increasing; 1.00", "theory", f"{[round(x, 3) for x in md]}; {lim:.3f}", lim - 1.0,
            "0 increases beyond the bisection tolerance, and the d = 0 limit within 2% of j_sn", "pass" if ok7 else "fail",
            {"min_drive_by_d": md, "d_grid": Dr["d_grid"], "increases": incr, "d0_tau_on_50": Dr["min_drive_d0_tau_on"], "d0_long": lim})
        numbers["stimulus_duration"] = Dr["duration"]
        numbers["tau_on_50_against_500"] = Dr["tau_on_check"]
        numbers["lasting_drive_in_patch"] = Dr["lasting_drive_patch"]
        numbers["timecourse_outcomes"] = {k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in Dr["timecourse"].items()}
    E = S["ensemble"]
    if E:
        ec, ex = eval_E(E, "count", cfg), eval_E(E, "exclude", cfg)
        n_unres = sum(1 for row in E["records"] for recs in row for r in recs
                      if r["ctrl"] == "unresolved" or any(s[p]["outcome"] == "unresolved" for s in r.get("stim", {}).values() for p in ("prev", "after")))

        def both(k):
            return ec[k]["outcome"] if ec[k]["outcome"] == ex[k]["outcome"] else "inconclusive"

        jb = E["amp_names"][-1]
        add("E1", "grid points where the stimulus raises the share of patches not normalized; points strictly lowered at j_B",
            "incidence lowered (measured direction; claims -04, -05)", "measured (direction)",
            f"{ec['E1']['points_raised']} raised; {ec['E1']['points_strictly_lower_jB']} of {ec['n_evaluable']} evaluable points lowered",
            None, "never raised, and strictly lowered somewhere at j_B", both("E1"), {"evaluable": ec["n_evaluable"], "grid": ec["n_grid"]})
        add("E2", "relative reduction of incidence at j_B, median over evaluable grid points", "0.32 (band 0.16-0.48) or 0.914 (band 0.457-1.0)",
            "derived-from-measured", ec["E2"]["median"], None if ec["E2"]["median"] is None else ec["E2"]["median"] - 0.32,
            "median inside the band under both readings of '32%'", both("E2"),
            {"in_band_relative_reading": ec["E2"].get("in_band_R"), "in_band_percentage_point_reading": ec["E2"].get("in_band_P"),
             "by_amplitude": ec["rel_reduction"], "also_reported": "Kir4.1 1.54-fold and GlyRF99A 1.62-fold (2013): relative reductions 0.351 and 0.383"})
        add("E3", "grid points where some established patch is normalized at j_B; patches with a non-monotone response to amplitude",
            "more embryos normalized (measured direction; claim -06)", "measured (direction)",
            f"{ec['E3']['points_with_normalization']} points; {ec['E3']['non_monotone_patches']} non-monotone", None,
            "normalization somewhere, and monotone in amplitude", both("E3"))
        add("E4", "share of established patches normalized at j_B (controls: 0), median over evaluable grid points", "0.31 (band 0.155-0.465)",
            "derived-from-measured", ec["E4"]["median"], None if ec["E4"]["median"] is None else ec["E4"]["median"] - 0.31,
            "median inside [0.155, 0.465]", both("E4"), {"by_amplitude": ec["after_share"]})
        add("E5", "interior grid points (of 48) where less coupling gives fewer surviving patches and more gives more",
            "H7: -5.8 to -15.8% of embryos; Cx26: +6.4 to +11.4% (claims coupling-2014 -03, -04)", "measured (direction)",
            json.dumps(ec["E5"]["counts"]), None, "agrees at more points than it opposes, and does not oppose at the default point", both("E5"),
            {"at_default": ec["E5"]["at_default"], "same_count_for_spread_only": ec["E5"]["counts_spread"]})
        e7 = ec["E7"]
        add("E7", "share of surviving patches normalized by the stimulus at j_B: lowest coupling against the library's coupling (a = 23/45)",
            "blocker did not significantly affect the suppression (claim 2013 -08, no number)", "stated-by-paper",
            None if "difference" not in e7 else f"{e7['share_low_coupling']:.3f} (n={e7['n_low']}) against {e7['share_high_coupling']:.3f} (n={e7['n_high']})",
            e7.get("difference"), "difference <= 0.05", both("E7"),
            dict(e7, note="Where 'substituted' is true no control patch survives at the library's coupling, so the comparison is made at the "
                          "largest coupling of the grid with a survivor, as pre-registered; the two couplings then differ by the factor "
                          "d_high / d_low only, and n_high is the number of surviving patches there. At j_B the drive is far above j_sn, so "
                          "each stimulated cell is normalized on its own whatever the coupling: a pass here says the model's suppression "
                          "does not need coupling at this amplitude, not that coupling was tested.",
                 d_low=E["d_grid"][0], d_ratio=(e7["d_high"] / E["d_grid"][0]) if "d_high" in e7 else None))
        numbers["ensemble"] = {"N": E["N"], "patch_sizes": E["sizes"], "a_grid": E["a_grid"], "d_grid": E["d_grid"], "runs": E["runs"],
                               "runs_unresolved": n_unres, "shortcut_checks": E["shortcut_checks"], "shortcut_confirmed": E["shortcut_confirmed"],
                               "I_nonnormalized_control": ec["tables"]["I_ctrl"], "I_spread_control": ec["tables"]["I_spread"],
                               "I_nonnormalized_prevention": ec["tables"]["I_prev"], "share_normalized_after_formation": ec["tables"]["share_after"],
                               "patches_established": ec["tables"]["n_established"][jb], "amplitudes_by_a": E["amps_by_a"],
                               "verdicts_if_unresolved_excluded": {k: ex[k]["outcome"] for k in ("E1", "E2", "E3", "E4", "E5", "E7")}}
        numbers["durability"] = durability_counts(E)
    Rc = S["reach"]
    if Rc:
        add("E6", "distance from a clamped depolarized source at which the stationary depolarization is below 1 mV (cell diameters)",
            f"{Rc['ref_cells'][0]} to about {Rc['ref_cells'][1]} (1.3 to 4 mm at 13.3 micrometres per cell)", "stated-by-paper", Rc["x_eps_cells"],
            Rc["x_eps_cells"] - Rc["ref_cells"][0], f">= {Rc['ref_cells'][0]} cell diameters", "pass" if Rc["x_eps_cells"] >= Rc["ref_cells"][0] else "fail",
            {"lambda_fit": Rc["lambda_fit"], "lambda_theory": Rc["lambda_theory"], "coupling_needed": Rc["coupling_needed"]})
    X = S["precedent"]
    if X:
        r0 = [r for r in X["rows"] if r["seeds"] == 258 and r["coupling_mult"] == 1.0][0]
        add("X1", "cells above the threshold at 0.8 s, 258 seeded cells, 1x coupling (model-to-model, not biology)", 0, "library (simulation)",
            r0["n_above_at_ref_time"], r0["n_above_at_ref_time"], "0 cells above V_t", "pass" if r0["n_above_at_ref_time"] == 0 else "fail",
            {"sweep": X["rows"], "N_here": X["N"], "N_library": 859})
    Dc = S["document"]
    if Dc:
        h = Dc["hits"]
        death = sum(len(h[t]["lines"]) for t in ("apopto", "death", "necro", "caspase", "kill"))
        pers = sum(len(h[t]["lines"]) for t in ("persist", "recur", "relapse", "light off"))
        add("D1", "lines of the 2016 text with a cell-death term; with a persistence term", "project's reading: silent on both", "documentary",
            f"{death}; {pers}", None, "record with line numbers", "recorded",
            {"cell_death_terms": {t: h[t]["lines"] for t in ("apopto", "death", "necro", "caspase", "kill")},
             "persistence_terms": {t: h[t]["lines"] for t in ("persist", "recur", "relapse", "light off")},
             "after": h["after"]["lines"], "stage_45": h["stage 45"]["lines"], "added_terms_not_preregistered": {t: h[t]["lines"] for t in h if not h[t]["preregistered_term"]},
             "reading": "Exact for cell death: no term for cell death, apoptosis or viability occurs. For persistence: no sentence says the tissue was examined "
                        "after the light was off, for how long a normalized state held, or whether any structure returned. The timing implies a gap: light from "
                        "stage 28 to stage 35 (line 33; line 62), scoring at stages 45-47 (line 38); its length in hours is not in the text. So 'silent on "
                        "persistence' is exact as a statement about what the text says, and the scored endpoint was nevertheless read after stimulation ended."})
    # V6 over every stage
    tot = {"samples": 0, "locked_samples": 0, "violations": 0}
    for s in S.values():
        if s and "tracker" in s:
            for k in tot:
                tot[k] += s["tracker"][k]
    add("V6", "sampled states that left a basin after all cells had entered it (rule R0), over every run of the study", 0, "proved (R0)",
        tot["violations"], tot["violations"], "0 violations", "pass" if tot["violations"] == 0 else "fail", tot)
    P = S["posthoc"]
    if P:
        numbers["posthoc_P1_not_preregistered"] = {"a": P["a"], "rows": P["rows"],
                                                   "reference": "Carvalho 2021 (a different model): about 0.25 (2D), about 0.39 (3D)"}
    # overall status, by the rule fixed in prereg.json
    e = {k: crit.get(k, {}).get("outcome") for k in ("E1", "E2", "E3", "E4", "E5", "E6", "E7")}
    if missing or None in e.values():
        status = "blocked"
    elif e["E1"] == "fail" or e["E3"] == "fail":
        status = "refuted"
    elif e["E1"] == "inconclusive" or e["E3"] == "inconclusive":
        status = "inconclusive"
    elif any(v == "fail" for v in e.values()):
        status = "mixed"
    elif all(v == "pass" for v in e.values()):
        status = "supported"
    else:
        status = "inconclusive"
    order = ["V1", "V2", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "O1", "X1", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "D1"]
    crit = {k: crit[k] for k in order if k in crit}
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["criterion", "quantity", "reference_value", "reference_kind", "simulated_value", "residual", "preregistered_criterion", "outcome"])
        for r in rows:
            w.writerow([("" if v is None else (f"{v:.6g}" if isinstance(v, float) else v)) for v in r])
    summary = {"model": SLUG, "status": status, "criteria": crit, "numbers": numbers, "missing_stages": missing}
    (DATA / "study.json").write_text(json.dumps(jsonable(summary), indent=1))
    make_figure(cfg, S, crit, numbers)
    if result_json:
        write_result(cfg, S, crit, numbers, status, result_json, lean_log)
    print(f"status: {status}")
    for k, v in crit.items():
        print(f"  {k}: {v['outcome']}")
    return status


def git_head(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        return None


def write_result(cfg, S, crit, numbers, status, path, lean_log):
    def oc(k):
        return crit.get(k, {}).get("outcome", "not run")

    def tally(keys):
        return f"{sum(oc(k) == 'pass' for k in keys)} of {len(keys)} pass ({', '.join(k + ' ' + oc(k) for k in keys)})"

    dev_path = DATA / "deviations.json"
    deviations = json.loads(dev_path.read_text()) if dev_path.exists() else []
    lean_tail = None
    if lean_log and Path(lean_log).exists():
        txt = Path(lean_log).read_text()
        try:  # the registry's propose.mjs prints one JSON object between a date line and an EXIT line
            obj = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
            mut = obj["steps"].get("mutants", {}).get("results", [])
            lean_tail = {"command": "node lean/registry/propose.mjs claim-sources/cancer-cell-cooperation/lean/BistableNormalization.lean "
                                    "--meta claim-sources/cancer-cell-cooperation/lean/bistable-normalization.meta.json (no --write)",
                         "law_id": obj["law_id"], "status": obj["status"], "reasons": obj["reasons"], "lawset": obj.get("lawset"),
                         "steps_ok": {k: v.get("ok") for k, v in obj["steps"].items()},
                         "axioms": obj["steps"].get("axioms", {}).get("printed"),
                         "witness": obj["steps"].get("witness", {}).get("statement"),
                         "mutants_rejected": f"{sum(bool(m.get('rejected')) for m in mut)} of {len(mut)}",
                         "checked_at": obj.get("checked_at"), "exit_line": [l for l in txt.split("\n") if l.startswith("EXIT")][-1:],
                         "log_file": "models/bistable-vmem-normalization/scratch/" + Path(lean_log).name, "log_sha256": hashlib.sha256(txt.encode()).hexdigest()}
        except Exception:
            lean_tail = txt.strip().split("\n")[-40:]
    Vk = ["V1", "V2", "V4", "V5", "V6", "V7", "V8", "V9", "V10"]
    Ek = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    per = {
        "I1-coupling-removes-mixed-states": {
            "kind": "model consequence (proved in Lean for clamped neighbours and mean-field coupling; simulated on lattices)",
            "status": "supported" if all(oc(k) == "pass" for k in ("V8", "V9", "V10")) else "mixed",
            "criteria": tally(["V8", "V9", "V10"]),
            "what_it_is": "a statement about the model, true by proof; it says nothing about embryos"},
        "I2-deeper-well-decides": {
            "kind": "model consequence (sign rule proved; front speed and critical size compared with theory)",
            "status": "supported" if all(oc(k) == "pass" for k in ("V1", "V2", "V4", "V5")) else "mixed",
            "criteria": tally(["V1", "V2", "V4", "V5"])},
        "I3-hyperpolarization-lowers-incidence": {
            "kind": "measured in Xenopus; the model is compared with its direction and size",
            "status": "mixed" if oc("E1") == "pass" and oc("E3") == "pass" and (oc("E2") != "pass" or oc("E4") != "pass") else
                      ("supported" if all(oc(k) == "pass" for k in ("E1", "E2", "E3", "E4")) else "refuted" if "fail" in (oc("E1"), oc("E3")) else "inconclusive"),
            "criteria": tally(["E1", "E2", "E3", "E4"]),
            "what_it_is": "the direction is reproduced, which follows from monotonicity and is weak evidence; the size is not predicted"},
        "I4-mechanism-is-neighbour-coupling": {
            "kind": "empirical bet about mechanism",
            "status": "supported" if all(oc(k) == "pass" for k in ("E5", "E6", "E7")) else
                      ("refuted" if all(oc(k) == "fail" for k in ("E5", "E6")) else "mixed"),
            "criteria": tally(["E5", "E6", "E7"]),
            "what_it_is": "tests of what the mechanism predicts against measurements that were not designed to test it",
            "scope_of_status": "The status follows a rule written into the script before the run (refuted when E5 and E6 both fail). It is about "
                               "this model with its assumed currents and couplings: at no grid point does less coupling lower the share of "
                               "surviving patches, and at the library's coupling a depolarized region is felt over fewer cell diameters than the "
                               "2014 text states. It does not exclude a coupling mechanism with other currents, a lasting drive from the oncogene, "
                               "or a long-range signal carried by something other than passive electrical coupling."},
        "I5-durable-after-removal": {
            "kind": "model consequence (rule R0) plus a documentary question about the embryos",
            "status": "supported in the model; not established in the embryos" if all(oc(k) == "pass" for k in ("V6", "V7", "O1")) else "mixed",
            "criteria": tally(["V6", "V7", "O1"]) + "; D1 recorded"},
        "I6-state-change-not-killing": {
            "kind": "outside the model",
            "status": "not testable by this model",
            "what_it_is": "no cell is ever removed in the model (0 in every run, by construction); the 2016 text reports no cell-death measurement (D1)"},
    }
    stage_cmds = {n: s.get("command") for n, s in S.items() if s}
    res = {
        "model": SLUG,
        "status": status,
        "status_rule": "prereg.json overall_status_rule: only E1 to E7 enter; V, X, O and D are reported separately",
        "pass_rate": {"empirical_E": tally(Ek), "verification_V": tally(Vk), "other": tally(["O1", "X1"]) + "; D1 recorded"},
        "criteria": crit,
        "per_interpretation": per,
        "numbers": numbers,
        "deviations": deviations,
        "provenance": {
            "script": "morpholib models/2016-chernet-bistable-vmem-normalization.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "script_sha256_by_stage": {n: s.get("script_sha256") for n, s in S.items() if s},
            "morpholib_branch": "feat/cancer-cell-cooperation-models",
            "morpholib_commit": f"{git_head(HERE.parent)} (branch head; the script and datasets/{SLUG}/ are not committed: the builder may not commit there)",
            "preregistration_commit": "f6fe803179351927db368edc37178a2e0955336d (delphisci-cancer, branch feat/cancer-cell-cooperation)",
            "command_lines": stage_cmds,
            "report_command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]).replace(str(Path.home()), "~"),
            "seed": cfg.seed,
            "python": sys.version.split()[0], "numpy": np.__version__,
            "outputs": [f"datasets/{SLUG}/metrics.csv", f"datasets/{SLUG}/study.json", f"datasets/{SLUG}/stages/*.json", f"docs/media/{SLUG}_comparison.png"],
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "lean": [
            {"law_id": "bioelectric-bistable-memory", "reused": True, "rule": "R0 basin invariance", "tested_on_output": "V6", "outcome": oc("V6")},
            {"law_id": "bistable-vmem-neighbour-normalization", "reused": False, "status": "proposed (dry run, not registered)",
             "rule": "R1 clamp threshold, sharp", "tested_on_output": "V8", "outcome": oc("V8")},
            {"law_id": "bistable-vmem-neighbour-normalization", "rule": "R2 deeper well decides which threshold is lower", "tested_on_output": "V2 and the self-test",
             "outcome": oc("V2")},
            {"law_id": "bistable-vmem-neighbour-normalization", "rule": "R3 no mixed equilibria under strong mean-field coupling", "tested_on_output": "V9",
             "outcome": oc("V9")},
        ],
        "lean_dry_run": lean_tail,
        "assumed_values": json.loads((DATA / "reference.json").read_text()).get("assumed_because_no_measured_value_exists"),
        "not_established": [
            "That Xenopus embryonic cells, or any tumour cells, have a cubic current-voltage curve or two stable resting voltages. Every absolute voltage is assumed "
            "(the private library's illustration); the only measured voltages are two differences (11 mV, 19.4 mV, n = 5 each, from the 2013 paper).",
            "That the suppression and normalization measured in 2016 act through electrical coupling to polarized neighbours. The direction criteria follow from "
            "monotonicity of the model and would pass for any cell-autonomous model too.",
            "Any size of effect. The amplitude of the drive, the patch-size ensemble, the geometry and the time scale are assumed.",
            "Durability in the embryo: the model's normalized state lasts by a theorem about the model; the 2016 text reports no observation after the light was off "
            "beyond the scoring at stages 45-47.",
            "Whether cells died. No cell is removed in the model, so it cannot speak to selective killing; the 2016 text reports no cell-death measurement.",
            "Anything about mammalian tumours or therapy.",
        ],
    }
    Path(path).write_text(json.dumps(jsonable(res), indent=1))
    print(f"wrote {path}")


def make_figure(cfg, S, crit, numbers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(3, 3, figsize=(17, 14))
    V, B, E, Dr, Rc = S["verify"], S["v4ball"], S["ensemble"], S["drive"], S["reach"]
    p = ax[0, 0]
    if V:
        for d, mk in zip(sorted({r["d"] for r in V["front"]}), "ovs^D"):
            rr = [r for r in V["front"] if r["d"] == d]
            p.plot([r["a"] for r in rr], [r["c_sim"] / math.sqrt(d / 2) for r in rr], mk, label=f"simulated, d = {d:g}", ms=6, mfc="none")
        aa = np.linspace(0.28, 0.72, 50)
        p.plot(aa, 1 - 2 * aa, "k-", lw=1, label="theory: 1 - 2a")
        p.axhline(0, color="0.7", lw=0.5)
    p.set_xlabel("asymmetry a (position of the threshold)")
    p.set_ylabel("front speed / sqrt(d/2)")
    p.set_title("V1, V2: front speed on the ring\n(theory beside simulation; a point on 0 would be a pinned front)", fontsize=10)
    p.legend(fontsize=7)
    p = ax[0, 1]
    if V and "V4" in crit:
        cs = crit["V4"]["simulated"]["cases"]
        for g_, mk in (("sheet", "s"), ("close-packed ball", "o")):
            c = [x for x in cs if x["geometry"] == g_]
            p.plot([x["R_theory"] for x in c], [x["R_sim"] for x in c], mk, label=f"{g_} (simulated)", ms=8, mfc="none")
        sl = [r for r in V["critical_sheet"] if abs(r["a"] - cfg.v4_slope_a) < 1e-9]
        p.plot([r["R_theory"] for r in sl], [r["R_sim"] for r in sl], "x", color="0.4", label=f"sheet, a = {cfg.v4_slope_a:g} (slope series)")
        m = max([x["R_theory"] for x in cs] + [r["R_theory"] for r in sl]) * 1.1
        p.plot([0, m], [0, m], "k-", lw=1, label="eikonal estimate")
        p.fill_between([0, m], [0, 0.7 * m], [0, 1.3 * m], color="0.9", label="pre-registered +-30%")
    p.set_xlabel("theory: (dim-1) sqrt(2D)/(1-2a), cell diameters")
    p.set_ylabel("simulated critical radius")
    p.set_title("V4: critical patch radius (depolarized well deeper)", fontsize=10)
    p.legend(fontsize=7)
    p = ax[0, 2]
    if E:
        I = np.array(numbers["ensemble"]["I_nonnormalized_control"], float)
        im = p.imshow(I, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=1)
        p.set_xticks(range(len(E["d_grid"])))
        p.set_xticklabels([f"{d:.3g}" for d in E["d_grid"]], rotation=45, fontsize=7)
        p.set_yticks(range(len(E["a_grid"])))
        p.set_yticklabels([f"{a:.3f}" for a in E["a_grid"]], fontsize=7)
        for ia in range(I.shape[0]):
            for i_d in range(I.shape[1]):
                p.text(i_d, ia, f"{I[ia, i_d]:.1f}", ha="center", va="center", fontsize=7, color="w" if I[ia, i_d] < 0.6 else "k")
        ia0 = int(np.argmin(np.abs(np.array(E["a_grid"]) - cfg.a0)))
        id0 = int(np.argmin(np.abs(np.array(E["d_grid"]) - cfg.d_base)))
        p.plot([id0], [ia0], "s", mfc="none", mec="c", ms=22, mew=2)
        fig.colorbar(im, ax=p, fraction=0.046)
    p.set_xlabel("coupling d = G/k (cyan: the library's assumed point)")
    p.set_ylabel("asymmetry a")
    p.set_title(f"simulated: share of the ten patch sizes NOT normalized\n(spheroid of {E['N'] if E else '?'} cells, no stimulus)", fontsize=10)
    p = ax[1, 0]
    if V:
        for a in sorted({r["a"] for r in V["meanfield_limit"]}):
            rr = sorted([r for r in V["meanfield_limit"] if r["a"] == a], key=lambda r: r["d"])
            ln, = p.plot([r["d"] for r in rr], [r["frac"] for r in rr], "o-", label=f"simulated, a = {a:.3f}")
            p.axhline(a, color=ln.get_color(), ls="--", lw=0.8)
    p.set_xscale("log")
    p.set_xlabel("coupling d")
    p.set_ylabel("critical patch fraction n_c / N")
    p.set_title("V5: strong-coupling limit n_c/N -> a (dashed)", fontsize=10)
    p.legend(fontsize=7)
    p = ax[1, 1]
    if E and "E2" in crit:
        by = crit["E2"]["detail"]["by_amplitude"]
        af = crit["E4"]["detail"]["by_amplitude"]
        labels = ["measured\nArch", "measured\nChR2", "measured as\npoints/35%", "Kir4.1\n(2013)", "GlyR\n(2013)"] + [f"sim.\n{k}" for k in by]
        vals = [0.32, 0.314, 32 / 35, 1 - 1 / 1.54, 1 - 1 / 1.62] + [(by[k]["median"] or 0) for k in by]
        cols = ["0.3", "0.3", "0.6", "0.45", "0.45"] + ["C0"] * len(by)
        p.bar(range(len(vals)), vals, color=cols)
        for i, k in enumerate(by):
            if by[k]["median"] is not None:
                p.plot([5 + i, 5 + i], [by[k]["min"], by[k]["max"]], "k-", lw=1)
        x0 = len(vals) + 1
        p.bar([x0], [0.31], color="0.3")
        p.bar([x0 + 1 + i for i in range(len(af))], [(af[k]["median"] or 0) for k in af], color="C1")
        for i, k in enumerate(af):
            if af[k]["median"] is not None:
                p.plot([x0 + 1 + i] * 2, [af[k]["min"], af[k]["max"]], "k-", lw=1)
        p.set_xticks(list(range(len(vals))) + [x0] + [x0 + 1 + i for i in range(len(af))])
        p.set_xticklabels([x.replace("\n", " ") for x in labels + ["measured\nnormal."] + [f"sim.\n{k}" for k in af]],
                          fontsize=6.5, rotation=55, ha="right")
        p.axhspan(0.16, 0.48, xmax=0.62, color="g", alpha=0.08)
        p.axhspan(0.155, 0.465, xmin=0.66, color="g", alpha=0.08)
    p.set_ylabel("relative reduction of incidence | share normalized")
    p.set_title("E2, E4: size of the effect, measured (grey) beside simulated\n(median over grid points, bar = range; green = pre-registered band)", fontsize=10)
    p = ax[1, 2]
    if E:
        I = np.array(numbers["ensemble"]["I_nonnormalized_control"], float)
        for ia, a in enumerate(E["a_grid"]):
            p.plot(E["d_grid"], I[ia], "o-", ms=3, label=f"a = {a:.3f}", lw=2.5 if abs(a - cfg.a0) < 1e-9 else 1)
        p.set_xscale("log")
        p.annotate("measured (2014): blocking gap junctions\nLOWERS incidence (-5.8 to -15.8%),\nadding them raises it (+6.4 to +11.4%)",
                   xy=(0.03, 0.05), xycoords="axes fraction", fontsize=7, bbox=dict(fc="w", ec="0.6"))
    p.set_xlabel("coupling d")
    p.set_ylabel("simulated share of patches not normalized")
    p.set_title("E5: direction of the coupling effect", fontsize=10)
    p.legend(fontsize=6, ncol=2)
    p = ax[2, 0]
    if Rc:
        prof = np.array(Rc["profile_mV"])
        p.semilogy(np.arange(1, len(prof) + 1), np.maximum(prof, 1e-12), "C0-", label="simulated, library coupling")
        p.axhline(Rc["eps_mV"], color="k", ls=":", lw=0.8)
        p.axvspan(Rc["ref_cells"][0], Rc["ref_cells"][1], color="0.85", label="stated range of long-range signalling (2014)")
        p.axvline(Rc["x_eps_cells"], color="C0", ls="--", lw=0.8)
        p.set_ylim(1e-6, 60)
        p.set_xlim(0, 320)
    p.set_xlabel("distance from the depolarized source (cell diameters)")
    p.set_ylabel("depolarization above V_l (mV, calibration A: assumed)")
    p.set_title("E6: reach of a depolarized region (ring, stationary)", fontsize=10)
    p.legend(fontsize=7)
    p = ax[2, 1]
    if Dr:
        for k, col in (("0.5jsn", "C3"), ("1.5jsn", "C2")):
            tc = Dr["timecourse"][k]
            t = np.array([s[0] for s in tc["series"]]) / cfg.k
            v = cfg.v_l + cfg.dV * np.array([s[1] for s in tc["series"]])
            p.plot(t, v, col + "-", label=f"drive {k[:-3]} x j_sn: {tc['outcome']}")
        p.axvspan(0, cfg.tau_on / cfg.k, color="y", alpha=0.25, label="light on")
        p.axhline(cfg.v_t, color="k", ls=":", lw=0.8)
        p.set_xlim(0, 2.2 * cfg.tau_on / cfg.k)
    p.set_xlabel("time (s; the time scale 1/k is assumed)")
    p.set_ylabel("mean voltage of the patch (mV, assumed calibration)")
    p.set_title("durability: after the light is off the patch either\nstays normalized or returns (weak coupling)", fontsize=10)
    p.legend(fontsize=7)
    p = ax[2, 2]
    if Dr:
        md = [float(x) for x in Dr["min_drive"]]
        p.plot(Dr["d_grid"], md, "o-", label="simulated: smallest normalizing drive")
        p.axhline(1.0, color="k", ls="--", lw=0.8, label="isolated cell, long stimulus (theory)")
        p.axhline(float(Dr["min_drive_d0_tau_on"]), color="0.5", ls=":", lw=0.8, label="isolated cell, tau_on = 50 (simulated)")
        p.set_xscale("log")
    p.set_xlabel("coupling d")
    p.set_ylabel("drive needed / j_sn")
    p.set_title("V7: coupling to polarized neighbours lowers the drive needed", fontsize=10)
    p.legend(fontsize=7)
    fig.suptitle("bistable-vmem-normalization: simulated (colour) beside theory (black) and measured or stated values (grey).\n"
                 "All voltages and couplings are assumed; only effect sizes and the 11 mV / 19.4 mV differences are measured. No cell dies in the model.",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(MEDIA / f"{SLUG}_comparison.png", dpi=110)
    plt.close(fig)
    print(f"wrote {MEDIA / (SLUG + '_comparison.png')}")


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def flist(s):
    return [frac(x) for x in str(s).split(",") if x != ""]


def build_cfg(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("actions")
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--params", action="store_true", help="print every parameter with its status")
    g.add_argument("--run", action="store_true", help="one simulation; prints the outcome and a time course")
    g.add_argument("--stage", choices=list(STAGE_FUNCS), action="append", help="run one stage of the pre-registered study")
    g.add_argument("--study", action="store_true", help="all stages, then the report")
    g.add_argument("--report", action="store_true", help="criteria, metrics.csv, figure (and result.json) from the stage files")
    g.add_argument("--result-json", default=None)
    g.add_argument("--lean-log", default=None, help="file with the output of the dry-run propose.mjs, copied into result.json")
    g = ap.add_argument_group("cell (calibration A: assumed, MesmerPrism anatomical-compiler)")
    g.add_argument("--v-l", type=float, default=-65.0)
    g.add_argument("--v-t", type=float, default=-42.0)
    g.add_argument("--v-h", type=float, default=-20.0)
    g.add_argument("--g", type=float, default=2.0 / 1035.0, help="1/(mV^2 s)")
    g.add_argument("--edge-rate", type=float, default=75.0, help="G, 1/s")
    g.add_argument("--a", type=frac, default=None, help="asymmetry; overrides the voltages for --run")
    g.add_argument("--d", type=float, default=None, help="dimensionless coupling; overrides the edge rate for --run")
    g = ap.add_argument_group("calibration B (measured differences, Chernet & Levin 2013)")
    g.add_argument("--dv-b", type=float, default=11.0)
    g.add_argument("--shift-b", type=float, default=19.4)
    g = ap.add_argument_group("geometry and start")
    g.add_argument("--geometry", choices=["ring", "sheet", "spheroid", "alltoall"], default="spheroid")
    g.add_argument("--n-ring", type=int, default=600)
    g.add_argument("--sheet-side", type=int, default=96)
    g.add_argument("--radius", type=float, default=5.3)
    g.add_argument("--n-all", type=int, default=5)
    g.add_argument("--patch", type=int, default=55)
    g.add_argument("--patch-site", choices=["surface", "centre"], default="surface")
    g = ap.add_argument_group("intervention")
    g.add_argument("--protocol", choices=["control", "prevention", "after"], default="control")
    g.add_argument("--stim-amp", type=float, default=1.5)
    g.add_argument("--stim-unit", choices=["jsn", "jB", "abs"], default="jsn")
    g.add_argument("--tau-on", type=float, default=50.0)
    g.add_argument("--tau-est", type=float, default=200.0)
    g.add_argument("--onc-amp", type=float, default=0.0, help="lasting depolarizing drive in the patch, multiples of -f(u_minus)")
    g.add_argument("--pulse-period", type=float, default=0.0, help="0 = constant current; else period of a pulsed stimulus")
    g.add_argument("--pulse-on", type=float, default=0.0)
    g = ap.add_argument_group("numerics")
    g.add_argument("--tau-max", type=float, default=20000.0)
    g.add_argument("--tol-stat", type=float, default=1e-7)
    g.add_argument("--rtol", type=float, default=1e-7)
    g.add_argument("--atol", type=float, default=1e-10)
    g.add_argument("--confirm", type=float, default=5.0)
    g.add_argument("--confirm-samples", type=int, default=5)
    g.add_argument("--stim-samples", type=int, default=10)
    g.add_argument("--solver", choices=["bdf", "rk4"], default="bdf")
    g.add_argument("--rk4-safety", type=float, default=2.0)
    g.add_argument("--rk4-check", type=int, default=10)
    g.add_argument("--seed", type=int, default=20261205)
    g.add_argument("--jobs", type=int, default=3)
    g = ap.add_argument_group("study grids (fixed in prereg.json)")
    g.add_argument("--a-grid", type=flist, default=flist("0.30,0.40,0.45,0.50,23/45,0.55,0.60,0.70"))
    g.add_argument("--d-exponents", type=lambda s: [int(x) for x in s.split(",")], default=[-6, -5, -4, -3, -2, -1, 0, 1])
    g.add_argument("--ensemble", type=lambda s: s.split(","), default="1,2,4,8,16,32,64,128,256,N/16".split(","))
    g.add_argument("--amps", type=lambda s: s.split(","), default=["0.5jsn", "1.5jsn", "jB"], help="weakest first; the last is the deciding one")
    g.add_argument("--v1-a", type=flist, default=flist("0.30,0.40,0.60,0.70"))
    g.add_argument("--v1-d", type=float, default=16.0)
    g.add_argument("--v2-a", type=flist, default=flist("0.30,0.40,0.45,0.55,0.60,0.70"))
    g.add_argument("--v2-d", type=flist, default=flist("0.25,1,4,16,64"))
    g.add_argument("--v4-a", type=flist, default=flist("0.30,0.40"))
    g.add_argument("--v4-d", type=flist, default=flist("1,4"))
    g.add_argument("--v4-slope-a", type=frac, default=0.40)
    g.add_argument("--v4-slope-d", type=flist, default=flist("1,2,4,8"))
    g.add_argument("--big-radius", type=float, default=16.0)
    g.add_argument("--v4-ball-a", type=frac, default=0.30)
    g.add_argument("--v4-ball-d", type=flist, default=flist("0.5,1"))
    g.add_argument("--nc-rel-tol", type=float, default=0.01, help="relative width at which the bisection on the big ball stops")
    g.add_argument("--v5-a", type=flist, default=flist("0.30,23/45,0.70"))
    g.add_argument("--v5-mult", type=flist, default=flist("1,4,64"))
    g.add_argument("--v8-a", type=flist, default=flist("0.30,23/45,0.70"))
    g.add_argument("--v9-n", type=lambda s: [int(x) for x in s.split(",")], default=[2, 5, 20])
    g.add_argument("--v9-a", type=flist, default=flist("0.30,0.50,0.70"))
    g.add_argument("--v9-starts", type=int, default=50)
    g.add_argument("--two-cell-starts", type=int, default=200)
    g.add_argument("--o1-a", type=flist, default=flist("0.40,23/45,0.60"))
    g.add_argument("--tau-long", type=float, default=5000.0)
    g.add_argument("--durations", type=flist, default=flist("0.25,0.5,1,2,4,8,16,50"))
    g.add_argument("--reach-ring", type=int, default=4000)
    g.add_argument("--reach-source", type=int, default=20)
    g.add_argument("--eps-mv", type=float, default=1.0)
    g.add_argument("--cell-um", type=float, default=13.3)
    g.add_argument("--range-mm", type=flist, default=[1.3, 4.0])
    g.add_argument("--x1-seeds", type=lambda s: [int(x) for x in s.split(",")], default=[42, 126, 258])
    g.add_argument("--x1-mult", type=flist, default=[0.25, 1.0, 4.0])
    g.add_argument("--x1-time-s", type=float, default=0.8)
    g.add_argument("--p1-a", type=frac, default=0.40)
    g.add_argument("--p1-sheet", type=int, default=48)
    g.add_argument("--p1-radius", type=float, default=6.5)
    g.add_argument("--p1-d", type=flist, default=flist("0.25,1,4,16"))
    g.add_argument("--p1-seeds", type=int, default=2)
    args = ap.parse_args(argv)
    return Cfg(**vars(args))


def run_single(cfg):
    a = cfg.a if cfg.a is not None else cfg.a0
    d = cfg.d if cfg.d is not None else cfg.d_base
    size = {"ring": cfg.n_ring, "sheet": cfg.sheet_side, "spheroid": cfg.radius, "alltoall": cfg.n_all}[cfg.geometry]
    T = tissue(cfg.geometry, size)
    patch = patch_order(T, cfg.geometry, size, cfg.patch_site)[:cfg.patch]
    tr = Tracker()
    j = amp_value({"jsn": f"{cfg.stim_amp}jsn", "jB": "jB", "abs": str(cfg.stim_amp)}[cfg.stim_unit], a, cfg)
    print(f"{T.name}: N = {T.N}, patch = {len(patch)} cells, a = {a:.4f}, d = {d:.4g} (G = {d * cfg.k:.4g} /s), "
          f"j_sn = {j_sn(a):.5f}, protocol = {cfg.protocol}" + (f", j_stim = {j:.5f} ({j * cfg.k * cfg.dV:.3g} mV/s)" if cfg.protocol != "control" else ""))
    c = control(T, patch, a, d, cfg, tr)
    print(f"control: {c['outcome']} at tau = {c['tau']:.2f} ({c['tau'] / cfg.k:.2f} s), cells above threshold: {c['n_above']}")
    if cfg.protocol != "control":
        series = []
        jo = cfg.onc_amp * j_sn_low(a)
        start = (c["u0"], 0.0) if cfg.protocol == "prevention" else (c["u_est"], c["t_est"])
        r = run_stim(T, start[0], start[1], patch, a, d, j, cfg.tau_on, cfg.copy(stim_samples=20), tr, j_onc=jo, series=series)
        for ts, m, na in series:
            print(f"  t = {ts / cfg.k:8.3f} s   mean patch voltage = {cfg.v_l + cfg.dV * m:7.2f} mV   cells above threshold = {na}")
        print(f"stimulated: {r['outcome']} (cells above threshold when the stimulus stopped: {r['n_off']}; "
              f"fraction of depolarized cells changed in state: {r['changed_frac']}; cells removed: 0, no cell dies in this model)")
    print(f"rule R0 violations on sampled states: {tr.viol}")


def main():
    cfg = build_cfg()
    if cfg.params:
        for name, val, status, what in PARAMS:
            print(f"{name:10s} {str(getattr(cfg, name, val)):>24s}  {status:10s}  {what}")
        print(f"derived: dV = {cfg.dV:g} mV, a = {cfg.a0:.4f}, k = {cfg.k:.4f} /s, d_base = {cfg.d_base:.4f}")
        return 0
    if cfg.self_test:
        return 0 if self_test(cfg) else 1
    if cfg.run:
        run_single(cfg)
        return 0
    stages = list(STAGE_FUNCS) if cfg.study else (cfg.stage or [])
    for s in stages:
        run_stage(s, cfg)
    if cfg.study or cfg.report:
        build_report(cfg, cfg.result_json, cfg.lean_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
