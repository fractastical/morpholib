#!/usr/bin/env python3
"""
2026-spheroid-voltage-public-goods.py
=====================================
A public goods game on a 3D tumour spheroid whose cost or sharing range is ASSUMED to depend on
membrane voltage or on gap-junction coupling.

THE DEPENDENCE IS AN ASSUMPTION. No source held by the project measures the cost or the benefit of
producing a growth factor as a function of membrane voltage, or the sharing range of a growth
factor as a function of junctional coupling. This program derives what would follow from two named
hypotheses (H-cost, H-range) and from a null with neither, so that a measurement could tell them
apart. A simulation that runs proves that the program executes and nothing more.

There is no open specimen that joins voltage, coupling and producer frequency
(datasets/spheroid-voltage-public-goods/reference.json, "specimens": "none found"). The comparison
made here is against theorems and limits, not against a specimen.

What is implemented, and where each piece comes from
----------------------------------------------------
[GEOM]   A packed ball of equal spheres generated here (random points relaxed by a repulsive overlap
         force). ASSUMED geometry; no cell position is taken from any other repository.
[CONTACT] i ~ j iff |x_i - x_j| <= 1.06 (a_i + a_j).
         MesmerPrism/anatomical-compiler (private; method and values reused with attribution, no file
         copied), branch handoff, commit 50fbfb13eb9a27e01b14547c4613d8ed47e811eb,
         review/visualisation-tools/spheroid/passive_model.py lines 14, 17-21; contact-graph.js line 17.
[RC]     Passive voltage: C dV_i/dt = -g_leak (V_i - E_leak) + kappa G sum_{j~i} (V_j - V_i).
         Same commit, passive_model.py lines 9-13 (values) and 24-36 (operator, matrix-exponential
         reference solver). Laws: passive-rc-network (RC1 envelope, RC2 mean decay, RC3 uncoupled
         rest), delphisci lean/Delphi/PassiveRCNetwork.lean.
[BIST]   Bistable voltage: dV_i/dt = -g (V_i - V_low)(V_i - V_thr)(V_i - V_high)
                                     + kappa (G/C) sum_{j~i} (V_j - V_i).
         Same commit, generate_bistable.py lines 13 (equilibria), 22-44 (BDF with analytic Jacobian),
         87-89 (g = (g_leak/C)/((V_low - V_thr)(V_low - V_high)), edge rate G/C).
         Law: bioelectric-bistable-memory, delphisci lean/Delphi/BioelectricMemory.lean.
[GAME]   Benefit V(j) = 1/[1 + exp(-s (j/n - h))]; producer and non-producer receive the normalized
         V(j+1) and V(j), j the producers among the other n-1 cells of the group; producers pay c.
         In space the group is every cell within d edges. Death-birth update, reproduction
         probability proportional to fitness.
         Archetti, Ferraro, Christofori (2015) PNAS, doi:10.1073/pnas.1414653112, PMC4330744,
         Materials and Methods "Public Goods Game" (no reuse licence: read on the PMC page, restated).
         Claims cancer-game-2015-igf2-public-goods-01..04.
[NORM]   b(j) = [V(j) - V(0)]/[V(n) - V(0)]; interaction group decoupled from the update
         neighbourhood; a random cell dies and is replaced from its neighbours.
         Archetti (2013) Evol. Appl., doi:10.1111/eva.12092 (CC BY); delphisci
         claim-sources/cancer-cell-cooperation/inputs/text/game-2013-monolayer-voronoi.txt lines 39, 43.
[THEORY] Well-mixed gain(x) = sum_j Binomial(n-1, x)(j) [b(j+1) - b(j)]; interior rest points are the
         roots of gain(x) = c. Archetti (2013) Br. J. Cancer, doi:10.1038/bjc.2013.336, claims
         cancer-game-2013-growth-factor-game-01..09, -11. Laws public-goods-cost-benefit-ratio and
         public-goods-sharing-range (delphisci claim-sources/cancer-cell-cooperation/lean/).
[HCOST]  ASSUMED. c_i = c0 * F^(sigma (V_i - V_ref)/(DeltaV/2)): function h_cost_ratio.
[HRANGE] ASSUMED. d(kappa) from the steady state of (I + kappa lambda_J L) u = e_s: function
         h_range_distance.
[VPG]    Proposed Lean file delphisci claim-sources/cancer-cell-cooperation/lean/VoltagePublicGoods.lean
         (dry run only): the two memory states carry different stable producer shares, ordered by
         the monotonicity of the ratio; sharing with the whole population removes the producer's gain.

Labels used on parameters below: [paper] taken from the paper, [library] assumed by the
anatomical-compiler spheroid library (which calls its values illustrative), [assumed] chosen here.
Nothing in this file is [measured]; measured resting potentials are in reference.json and are used
only to say where the model's two voltage states sit.

Run
---
  python models/2026-spheroid-voltage-public-goods.py --self-test
  python models/2026-spheroid-voltage-public-goods.py            # full run, default seed 20261205
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix, diags, eye
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.sparse.linalg import expm_multiply
from scipy.spatial import cKDTree
from scipy.stats import binom, hypergeom

SLUG = "spheroid-voltage-public-goods"
REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "datasets" / SLUG
MEDIA_DIR = REPO / "docs" / "media"
REFERENCE_PATH = DATA_DIR / "reference.json"
# SHA-256 of the vendored reference file; the script refuses a changed file.
REFERENCE_SHA256 = "9e6a7295b99d4f7fbc791c0bd34fbd61270a7e9eaacf677ff0ad59ada43aa84d"

LIBRARY = "MesmerPrism/anatomical-compiler@50fbfb13eb9a27e01b14547c4613d8ed47e811eb"
FITNESS_FLOOR = 1e-12  # [assumed] a cell with non-positive fitness reproduces with negligible probability

DEFAULTS: dict[str, Any] = dict(
    seed=20261205,            # [assumed] fixed default seed
    # geometry
    n_cells=859,              # [library] cell count of the fixture (README.md lines 372-374); positions are generated here
    radius_um=90.0,           # [library] initial tumour radius (README.md line 426)
    packing=0.64,             # [assumed] packing fraction that sets the cell radius a = R (phi/N)^(1/3)
    relax_sweeps=400,         # [assumed] relaxation sweeps
    relax_factor=0.5,         # [assumed] fraction of each overlap removed per sweep
    contact_factor=1.06,      # [library] passive_model.py line 14
    # passive RC
    c_farad=1e-11,            # [library] passive_model.py line 11
    g_leak_s=2e-11,           # [library] passive_model.py line 12
    g_gap_s=7.5e-10,          # [library] passive_model.py line 13
    e_leak_mv=-70.0,          # [library] passive_model.py line 9
    v_seed_mv=-38.0,          # [library] passive_model.py line 10
    seed_patch_fraction=0.80, # [library] generate_replay.py line 156 (x <= 0.80 x_min)
    passive_duration_s=0.8,   # [library] generate_replay.py line 24
    passive_sample_s=0.008,   # [library] frames every 8 ms (README.md lines 50-52)
    # bistable
    v_low_mv=-65.0,           # [library] generate_bistable.py line 13
    v_thr_mv=-42.0,           # [library] generate_bistable.py line 13
    v_high_mv=-20.0,          # [library] generate_bistable.py line 13
    bistable_sample_s=0.002,  # [library] generate_bistable.py line 15
    below_start_mv=-45.0,     # [library] same-side start (generate_bistable.py line 91)
    above_start_mv=-38.0,     # [assumed] mirror start: patch at -38 mV, rest at V_high
    kappa=1.0,                # [assumed] coupling factor in units of the library's G
    pattern_duration_s=20.0,  # [assumed] window of the pattern-persistence run
    # game
    h=0.5,                    # [paper] Archetti et al. 2015, network figure caption
    s=20.0,                   # [paper] same caption
    c0=0.02,                  # [paper] same caption
    c_volunteer=0.25,         # [assumed] cost of the witness in PublicGoodsSharingRange.lean
    d_null=2,                 # [assumed] sharing range of the null, in edges
    f0=0.0,                   # [assumed] baseline fitness added to the payoff
    x0=0.5,                   # [assumed] initial probability that a cell is a producer
    generations=1000,         # [paper] 1000 generations per cell (monolayer text line 43)
    window=200,               # [paper] final 200 generations averaged (same line)
    runs=5,                   # [assumed] runs per scenario (the paper uses 10)
    wm_group=30,              # [paper] n = 30, well-mixed figure caption
    wm_group_small=5,         # [assumed] second group size for the volunteer check
    wm_generations=2000,      # [assumed]
    wm_window=1000,           # [assumed]
    wm_runs=10,               # [paper] 10 runs
    range_values=(1, 2, 3),   # [assumed] sharing ranges compared in the volunteer game
    # H-cost
    hcost_fold=4.0,           # [assumed] F: fold change of the ratio between V_ref and each bistable state
    hcost_sigma=1,            # [assumed] +1 depolarization raises the ratio, -1 lowers it
    # H-range
    hrange_lambda=37.5,       # [assumed] junction-to-loss ratio of the good at kappa = 1 (= G/g_leak of the library)
    hrange_theta=0.2,         # [assumed] a cell is in range if it holds >= theta of the producer's own level
    kappa_values=(0.0, 0.001, 0.01, 0.1, 1.0),  # [assumed] coupling sweep
    jobs=4,                   # worker processes for the spatial runs (results do not depend on it)
)


# ----------------------------------------------------------------------------------------------
# Reference file
# ----------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reference(path: Path = REFERENCE_PATH, expected: str = REFERENCE_SHA256) -> dict[str, Any]:
    """Load the vendored reference file after checking its SHA-256; refuse a changed file."""
    found = sha256_file(path)
    if found != expected:
        raise RuntimeError(f"{path} has SHA-256 {found}, expected {expected}: refusing a changed reference file")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------
# [GEOM] geometry and [CONTACT] contact graph
# ----------------------------------------------------------------------------------------------
def make_spheroid(n_cells: int, radius_um: float, packing: float, seed: int,
                  sweeps: int = 400, relax: float = 0.5) -> dict[str, Any]:
    """A packed ball of equal spheres. [assumed] Random points in a ball, relaxed by pushing every
    overlapping pair apart along its line of centres and projecting escaped centres back inside.
    Cell radius a = R (phi/N)^(1/3), so that N cells at packing fraction phi fill a ball of radius R."""
    rng = np.random.default_rng(seed)
    a = radius_um * (packing / n_cells) ** (1.0 / 3.0)
    radii = np.full(n_cells, a)
    direction = rng.normal(size=(n_cells, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    pos = direction * ((radius_um - a) * rng.random(n_cells) ** (1.0 / 3.0))[:, None]
    for _ in range(sweeps):
        pairs = cKDTree(pos).query_pairs(2.0 * a, output_type="ndarray")
        if len(pairs) == 0:
            break
        vec = pos[pairs[:, 1]] - pos[pairs[:, 0]]
        dist = np.linalg.norm(vec, axis=1)
        dist = np.where(dist < 1e-9, 1e-9, dist)
        overlap = 2.0 * a - dist
        shift = (0.5 * relax * overlap / dist)[:, None] * vec
        np.add.at(pos, pairs[:, 0], -shift)
        np.add.at(pos, pairs[:, 1], shift)
        r = np.linalg.norm(pos, axis=1)
        out = r > radius_um - a
        pos[out] *= ((radius_um - a) / r[out])[:, None]
    pairs = cKDTree(pos).query_pairs(2.0 * a, output_type="ndarray")
    if len(pairs):
        left = 2.0 * a - np.linalg.norm(pos[pairs[:, 1]] - pos[pairs[:, 0]], axis=1)
        max_overlap = float(left.max() / (2.0 * a))
    else:
        max_overlap = 0.0
    return dict(pos=pos, radii=radii, cell_radius_um=float(a), max_overlap_fraction=max_overlap)


def contact_edges(pos: np.ndarray, radii: np.ndarray, factor: float) -> np.ndarray:
    """[CONTACT] centres closer than factor times the sum of radii are in contact
    (passive_model.py lines 17-21: KD-tree candidates, then the radius cutoff, sorted)."""
    pairs = cKDTree(pos).query_pairs(2.0 * radii.max() * factor, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=int)
    dist = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    pairs = pairs[dist <= radii[pairs].sum(axis=1) * factor]
    pairs = np.sort(pairs, axis=1)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].astype(int)


def adjacency(n: int, pairs: np.ndarray) -> csr_matrix:
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    return coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()


def graph_distances(n: int, pairs: np.ndarray) -> np.ndarray:
    """All-pairs graph distance in edges (breadth-first). Raises if the graph is not connected."""
    adj = adjacency(n, pairs)
    count, _ = connected_components(adj, directed=False)
    if count != 1:
        raise RuntimeError(f"contact graph has {count} components; the game needs a connected graph")
    return shortest_path(adj, method="D", unweighted=True, directed=False).astype(np.int32)


def build_tissue(p: dict[str, Any]) -> dict[str, Any]:
    geo = make_spheroid(p["n_cells"], p["radius_um"], p["packing"], p["seed"], p["relax_sweeps"], p["relax_factor"])
    pos, radii = geo["pos"], geo["radii"]
    n = len(pos)
    pairs = contact_edges(pos, radii, p["contact_factor"])
    dist = graph_distances(n, pairs)
    centre = pos.mean(axis=0)
    r = np.linalg.norm(pos - centre, axis=1)
    order = np.argsort(r, kind="stable")
    inner = np.zeros(n, dtype=bool)
    inner[order[: n // 2]] = True          # inner half of the cells by radius
    x = pos[:, 0] - centre[0]
    seeded = x <= p["seed_patch_fraction"] * x.min()   # [library] generate_replay.py line 156
    degree = np.bincount(pairs.ravel(), minlength=n)
    return dict(pos=pos, radii=radii, pairs=pairs, dist=dist, r=r, inner=inner, seeded=seeded,
                n=n, degree=degree, cell_radius_um=geo["cell_radius_um"],
                max_overlap_fraction=geo["max_overlap_fraction"], diameter=int(dist.max()))


# ----------------------------------------------------------------------------------------------
# [RC] passive RC network
# ----------------------------------------------------------------------------------------------
def passive_operator(n: int, pairs: np.ndarray, p: dict[str, Any], kappa: float = 1.0,
                     directed: bool = False) -> csr_matrix:
    """[RC] (kappa G (A - D) - g_leak I)/C, the operator of passive_model.py lines 24-29.
    directed=True is the BROKEN variant used by the self-test: cell i receives current from j
    without j losing it, so the coupling is not symmetric and RC2 no longer applies."""
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if directed:
        adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    else:
        adj = adjacency(n, pairs)
    degree = diags(np.asarray(adj.sum(axis=1)).ravel())
    return (((adj - degree) * (kappa * p["g_gap_s"]) - eye(n) * p["g_leak_s"]) / p["c_farad"]).tocsr()


def passive_solve(v0: np.ndarray, operator: csr_matrix, times: np.ndarray, e_leak: float) -> np.ndarray:
    """[RC] V(t) = E + exp(t M)(V0 - E), sparse matrix exponential (passive_model.py lines 32-36)."""
    return e_leak + expm_multiply(operator, np.asarray(v0, dtype=float) - e_leak,
                                  start=0.0, stop=float(times[-1]), num=len(times))


def check_rc1(history: np.ndarray, e_leak: float, tol: float) -> dict[str, Any]:
    """RC1 (PassiveRCNetwork.network_upper_bound / network_lower_bound): no cell leaves
    [min(V0, E_leak), max(V0, E_leak)]."""
    lo, hi = min(history[0].min(), e_leak), max(history[0].max(), e_leak)
    exit_mv = float(max(lo - history.min(), history.max() - hi, 0.0))
    return dict(max_exit_mv=exit_mv, envelope_mv=[float(lo), float(hi)], ok=bool(exit_mv <= tol))


def check_rc2(history: np.ndarray, times: np.ndarray, e_leak: float, rate: float, tol: float) -> dict[str, Any]:
    """RC2 (PassiveRCNetwork.meanVoltage_decay): mean V(t) - E = (mean V(0) - E) exp(-(g_leak/C) t)."""
    expected = e_leak + (history[0].mean() - e_leak) * np.exp(-rate * times)
    resid = float(np.max(np.abs(history.mean(axis=1) - expected)))
    return dict(max_residual_mv=resid, ok=bool(resid <= tol))


def check_rc3(history: np.ndarray, e_leak: float, tol: float) -> dict[str, Any]:
    """RC3 (PassiveRCNetwork.uncoupled_rest_invariant): uncoupled cells that start at rest stay there."""
    at_rest = np.abs(history[0] - e_leak) <= tol
    depart = float(np.max(np.abs(history[:, at_rest] - e_leak))) if at_rest.any() else float("nan")
    return dict(cells_at_rest=int(at_rest.sum()), max_departure_mv=depart, ok=bool(at_rest.any() and depart <= tol))


def two_cell_error(p: dict[str, Any], duration: float = 0.032, samples: int = 65) -> float:
    """Two coupled cells against the closed form: the mean mode decays at g_leak/C, the difference
    mode at (g_leak + 2 G)/C (the analytic check of generate_replay.py lines 74-83)."""
    times = np.linspace(0.0, duration, samples)
    op = passive_operator(2, np.array([[0, 1]]), p)
    sim = passive_solve(np.array([p["v_seed_mv"], p["e_leak_mv"]]), op, times, p["e_leak_mv"])
    delta = p["v_seed_mv"] - p["e_leak_mv"]
    mean = delta / 2 * np.exp(-times * p["g_leak_s"] / p["c_farad"])
    half = delta / 2 * np.exp(-times * (p["g_leak_s"] + 2 * p["g_gap_s"]) / p["c_farad"])
    expected = p["e_leak_mv"] + np.column_stack([mean + half, mean - half])
    return float(np.max(np.abs(sim - expected)))


# ----------------------------------------------------------------------------------------------
# [BIST] cubic bistable network
# ----------------------------------------------------------------------------------------------
def cubic_rate(p: dict[str, Any]) -> float:
    """[BIST] g = (g_leak/C)/((V_low - V_thr)(V_low - V_high)) (generate_bistable.py lines 87-88):
    the cubic's relaxation rate at V_low equals the passive leak rate. 2/1035 per mV^2 s by default."""
    return (p["g_leak_s"] / p["c_farad"]) / ((p["v_low_mv"] - p["v_thr_mv"]) * (p["v_low_mv"] - p["v_high_mv"]))


def cubic_drift(v: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """[BIST] -g (V - V_low)(V - V_thr)(V - V_high) (BioelectricMemory.BistableVmem.drift)."""
    return -cubic_rate(p) * (v - p["v_low_mv"]) * (v - p["v_thr_mv"]) * (v - p["v_high_mv"])


def bistable_rhs(v: np.ndarray, coupling: csr_matrix, p: dict[str, Any], inject: float = 0.0) -> np.ndarray:
    return cubic_drift(v, p) + coupling @ v + inject


def bistable_solve(v0: np.ndarray, n: int, pairs: np.ndarray, times: np.ndarray, p: dict[str, Any],
                   kappa: float = 1.0, inject: float = 0.0, tol: float = 1e-8, max_step: float = 0.01) -> np.ndarray:
    """[BIST] BDF with the analytic Jacobian (generate_bistable.py lines 22-44).
    inject (mV/s) is a constant drive that is NOT part of the model; it is the BROKEN variant of the
    self-test, outside the hypotheses of the bistable law."""
    adj = adjacency(n, pairs)
    coupling = (kappa * p["g_gap_s"] / p["c_farad"]) * (adj - diags(np.asarray(adj.sum(axis=1)).ravel()))
    coupling = coupling.tocsr()
    g, lo, th, hi = cubic_rate(p), p["v_low_mv"], p["v_thr_mv"], p["v_high_mv"]

    def rhs(_t, v):
        return -g * (v - lo) * (v - th) * (v - hi) + coupling @ v + inject

    def jac(_t, v):
        x, y, z = v - lo, v - th, v - hi
        return coupling - diags(g * (x * y + x * z + y * z))

    sol = solve_ivp(rhs, (float(times[0]), float(times[-1])), np.asarray(v0, dtype=float), method="BDF",
                    t_eval=times, jac=jac, atol=tol, rtol=tol, max_step=max_step)
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError(f"bistable solver failed: {sol.message}")
    return sol.y.T


def check_same_side(history: np.ndarray, threshold: float) -> dict[str, Any]:
    """Below-threshold (and above-threshold) invariance (BioelectricMemory network_hyper_basin_invariant /
    network_depol_basin_invariant, constraint BM3): a tissue that starts wholly on one side stays there."""
    start = history[0]
    if (start < threshold).all():
        side, margin = "below", float(threshold - history.max())
    elif (start > threshold).all():
        side, margin = "above", float(history.min() - threshold)
    else:
        return dict(side="mixed", ok=None, margin_mv=None)
    return dict(side=side, ok=bool(margin > 0.0), margin_mv=margin)


# ----------------------------------------------------------------------------------------------
# [GAME] benefit, payoff, well-mixed theory
# ----------------------------------------------------------------------------------------------
def benefit_row(n: int, h: float, s: float, kind: str = "sigmoid") -> np.ndarray:
    """b_n(q) for q = 0..n producers in a group of n cells.
    sigmoid  [GAME] V(q) = 1/[1 + exp(-s (q/n - h))], [NORM] b = [V(q) - V(0)]/[V(n) - V(0)].
    volunteer  b = 1 if q >= 1 else 0 (PublicGoodsSharingRange.volunteer)."""
    q = np.arange(n + 1, dtype=float)
    if kind == "volunteer":
        return (q >= 1).astype(float)
    if kind != "sigmoid":
        raise ValueError(f"unknown benefit {kind!r}")
    v = 1.0 / (1.0 + np.exp(-s * (q / n - h)))
    return (v - v[0]) / (v[-1] - v[0])


def gain_binomial(x: float, n: int, brow: np.ndarray) -> float:
    """[THEORY] gain(x) = sum_j Binomial(n-1, x)(j) [b(j+1) - b(j)] (PublicGoodsRatio.gain with m = n-1)."""
    m = n - 1
    return float(binom.pmf(np.arange(m + 1), m, x) @ (brow[1:] - brow[:-1]))


def stable_share_law(r: float, n: int, brow: np.ndarray) -> dict[str, Any]:
    """Where the ratio law puts the stable producer share: the largest root of gain(x) = r above the
    maximiser x_p of gain (PublicGoodsRatio.ratio_controls_outcome part 3; Archetti 2013 claim -04:
    the stable interior point lies above x*)."""
    grid = np.linspace(0.0, 1.0, 2001)
    g = np.array([gain_binomial(x, n, brow) for x in grid])
    ip = int(np.argmax(g))
    out = dict(ratio=float(r), x_peak=float(grid[ip]), gain_peak=float(g[ip]), gain_at_0=float(g[0]), gain_at_1=float(g[-1]))
    if r >= g[ip]:
        return dict(out, kind="no producers (ratio above the peak gain)", x_stable=0.0, x_unstable=None)
    if r <= g[-1]:
        return dict(out, kind="all producers (ratio below the last increment)", x_stable=1.0, x_unstable=None)
    root = brentq(lambda x: gain_binomial(x, n, brow) - r, grid[ip], 1.0, xtol=1e-12)
    unstable = brentq(lambda x: gain_binomial(x, n, brow) - r, 0.0, grid[ip], xtol=1e-12) if g[0] < r else None
    return dict(out, kind="coexistence", x_stable=float(root), x_unstable=None if unstable is None else float(unstable))


def stable_share_finite(r: float, n: int, brow: np.ndarray, pop: int) -> float | None:
    """The same root for a finite population of `pop` cells sampled without replacement
    (hypergeometric; a producer samples from the pop-1 others, pop-P of them non-producers).
    Returned as a share P/pop, linearly interpolated; None if producers are never favoured."""
    m = n - 1
    k = np.arange(m + 1)
    adv = np.full(pop + 1, np.nan)
    for prod in range(1, pop):
        e_p = hypergeom.pmf(k, pop - 1, prod - 1, m) @ brow[1:]
        e_n = hypergeom.pmf(k, pop - 1, prod, m) @ brow[:-1]
        adv[prod] = e_p - e_n - r
    last = None
    for prod in range(1, pop - 1):
        if adv[prod] >= 0.0 > adv[prod + 1]:
            last = prod + adv[prod] / (adv[prod] - adv[prod + 1])
    return None if last is None else float(last / pop)


def volunteer_share_law(c: float, n: int) -> float:
    """(1 - x)^(n-1) = c (PublicGoodsSharingRange.gain_volunteer), so x* = 1 - c^(1/(n-1))."""
    return 1.0 - c ** (1.0 / (n - 1))


# ----------------------------------------------------------------------------------------------
# The two coupling hypotheses and the voltage fields
# ----------------------------------------------------------------------------------------------
def h_cost_ratio(v_mv: np.ndarray, c0: float, fold: float, sigma: int, v_low: float, v_high: float) -> np.ndarray:
    """H-cost (ASSUMED, no measurement): the cost-to-benefit ratio of production as a function of a
    cell's membrane voltage, r(V) = c0 * fold^(sigma (V - V_ref)/(DeltaV/2)), V_ref the midpoint of
    the two bistable states. sigma = +1: depolarization raises the ratio; sigma = -1: lowers it.
    r(V_high) = c0 fold^sigma, r(V_low) = c0 fold^(-sigma). The benefit scale is left at 1, so the
    ratio is the cost (law public-goods-cost-benefit-ratio part 1: only the ratio matters)."""
    v_ref = 0.5 * (v_low + v_high)
    half = 0.5 * (v_high - v_low)
    return c0 * fold ** (sigma * (np.asarray(v_mv, dtype=float) - v_ref) / half)


def null_cost(v_mv: np.ndarray, c0: float) -> np.ndarray:
    """Null: the cost does not depend on voltage."""
    return np.full(len(np.asarray(v_mv)), float(c0))


def h_range_distance(kappa: float, n: int, pairs: np.ndarray, dist: np.ndarray, lam: float, theta: float) -> dict[str, Any]:
    """H-range (ASSUMED, no measurement): the sharing range of a junction-permeant good as a function
    of the coupling factor kappa. The good is lost at a constant rate and passes junctions, so its
    steady state from one producer s obeys the passive-RC operator with concentration in place of
    voltage: (I + kappa lam L) u = e_s. d(kappa) is the largest graph distance m such that, for
    every distance up to m, the median over producers s of
    [mean of u over the cells at that distance from s]/u_s is at least theta. d(0) = 0."""
    if kappa <= 0.0:
        return dict(kappa=float(kappa), d=0, shell_ratio=[])
    adj = adjacency(n, pairs).toarray()
    lap = np.diag(adj.sum(axis=1)) - adj
    u = np.linalg.inv(np.eye(n) + kappa * lam * lap)   # column s is the steady state for a unit source at s
    diag = np.diag(u)
    ratios, d = [], 0
    still = True
    for m in range(1, int(dist.max()) + 1):
        mask = dist == m
        count = mask.sum(axis=0)
        ok = count > 0
        shell_mean = (u * mask).sum(axis=0)[ok] / count[ok]
        ratio = float(np.median(shell_mean / diag[ok]))
        ratios.append(ratio)
        if still and ratio >= theta:
            d = m
        else:
            still = False
    return dict(kappa=float(kappa), d=int(d), shell_ratio=ratios)


def null_range(kappa: float, d_null: int) -> int:
    """Null: the sharing range does not depend on coupling."""
    return int(d_null)


def voltage_field(name: str, inner: np.ndarray, v_low: float, v_high: float) -> np.ndarray:
    """The voltage fields the game sees (ASSUMED fixed in time, attached to the site).
    uniform_hyper / uniform_depol: the two memory states of the bistable model (equilibria on any
    graph, BioelectricMemory uniform_hyper_equilibrium / uniform_depol_equilibrium).
    core_depol / rim_depol: inner (outer) half of the cells by radius at V_high, the rest at V_low."""
    n = len(inner)
    if name == "uniform_hyper":
        return np.full(n, v_low)
    if name == "uniform_depol":
        return np.full(n, v_high)
    if name == "core_depol":
        return np.where(inner, v_high, v_low).astype(float)
    if name == "rim_depol":
        return np.where(inner, v_low, v_high).astype(float)
    raise ValueError(f"unknown voltage field {name!r}")


# ----------------------------------------------------------------------------------------------
# [GAME] the game on the contact graph, death-birth update
# ----------------------------------------------------------------------------------------------
def group_structures(dist: np.ndarray, d: int, h: float, s: float, kind: str) -> dict[str, Any]:
    """Groups of the spatial game: the group of cell i is every cell within d edges, i included."""
    member = dist <= d
    balls = [np.flatnonzero(row) for row in member]
    sizes = member.sum(axis=1).astype(int)
    table = np.zeros((len(balls), int(sizes.max()) + 1))
    cache: dict[int, np.ndarray] = {}
    for i, size in enumerate(sizes):
        if size not in cache:
            cache[size] = benefit_row(int(size), h, s, kind)
        table[i, : size + 1] = cache[size]
    return dict(balls=balls, sizes=sizes, table=table, member=csr_matrix(member.astype(np.int32)))


def payoffs(strategy: np.ndarray, groups: dict[str, Any], cost: np.ndarray) -> np.ndarray:
    """[GAME] pi_i = b_{n_i}(q_i) - s_i c_i, q_i the producers in i's group, i included.
    (With j producers among the others, a producer has q = j + 1 and a non-producer q = j:
    the paper's V(j+1) and V(j).)"""
    q = groups["member"] @ strategy.astype(np.int32)
    return groups["table"][np.arange(len(strategy)), q] - strategy * cost


def run_death_birth(nbrs: list[np.ndarray], groups: dict[str, Any], cost: np.ndarray, strategy0: np.ndarray,
                    generations: int, f0: float, rng: np.random.Generator, inner: np.ndarray,
                    check_every: int = 0) -> dict[str, Any]:
    """[GAME] death-birth: a uniformly chosen cell dies; one of its contact neighbours, chosen with
    probability proportional to fitness max(f0 + payoff, floor), places its strategy there.
    One generation is N events. No mutation. Payoffs are updated incrementally; check_every > 0
    recomputes them from scratch every that many generations and raises on any difference."""
    n = len(strategy0)
    s = strategy0.astype(np.int8).copy()
    balls, table = groups["balls"], groups["table"]
    q = np.asarray(groups["member"] @ s.astype(np.int32)).astype(np.int64)
    idx = np.arange(n)
    fit = np.maximum(f0 + table[idx, q] - s * cost, FITNESS_FLOOR)
    outer = ~inner
    share = np.empty(generations + 1)
    share_in = np.empty(generations + 1)
    share_out = np.empty(generations + 1)
    share[0], share_in[0], share_out[0] = s.mean(), s[inner].mean(), s[outer].mean()
    absorbed_at = None
    total = int(s.sum())
    for gen in range(generations):
        if total == 0 or total == n:
            absorbed_at = gen
            share[gen + 1:], share_in[gen + 1:], share_out[gen + 1:] = share[gen], share_in[gen], share_out[gen]
            break
        dead = rng.integers(0, n, n).tolist()
        draw = rng.random(n).tolist()
        for x, u in zip(dead, draw):
            nb = nbrs[x]
            cum = np.cumsum(fit[nb])
            y = nb[min(int(np.searchsorted(cum, u * cum[-1], side="right")), len(nb) - 1)]
            sy = s[y]
            if sy != s[x]:
                s[x] = sy
                step = 1 if sy else -1
                total += step
                ball = balls[x]
                q[ball] += step
                fit[ball] = np.maximum(f0 + table[ball, q[ball]] - s[ball] * cost[ball], FITNESS_FLOOR)
        share[gen + 1], share_in[gen + 1], share_out[gen + 1] = s.mean(), s[inner].mean(), s[outer].mean()
        if check_every and (gen + 1) % check_every == 0:
            fresh = np.maximum(f0 + payoffs(s, groups, cost), FITNESS_FLOOR)
            if not np.array_equal(fresh, fit) or total != int(s.sum()):
                raise AssertionError("incremental payoff bookkeeping drifted from a full recomputation")
    return dict(share=share, share_inner=share_in, share_outer=share_out, final=s, absorbed_at=absorbed_at)


def run_well_mixed(pop: int, n: int, brow: np.ndarray, cost: float, x0: float, generations: int,
                   f0: float, rng: np.random.Generator) -> dict[str, Any]:
    """Well-mixed mode, for the law checks only. Each generation every cell draws a fresh group of
    n - 1 others without replacement from the whole population (the paper redraws well-mixed groups
    every generation); pop deaths are drawn uniformly and each is replaced by a parent drawn from
    the whole population with probability proportional to fitness (start-of-generation values)."""
    s = (rng.random(pop) < x0).astype(np.int8)
    share = np.empty(generations + 1)
    share[0] = s.mean()
    absorbed_at = None
    for gen in range(generations):
        prod = int(s.sum())
        if prod == 0 or prod == pop:
            absorbed_at = gen
            share[gen + 1:] = share[gen]
            break
        pay = np.empty(pop)
        is_p = s == 1
        j_p = rng.hypergeometric(prod - 1, pop - prod, n - 1, size=prod) if n > 1 else np.zeros(prod, dtype=int)
        j_n = rng.hypergeometric(prod, pop - 1 - prod, n - 1, size=pop - prod) if n > 1 else np.zeros(pop - prod, dtype=int)
        pay[is_p] = brow[j_p + 1] - cost       # producer: its group holds j others and itself
        pay[~is_p] = brow[j_n]                 # non-producer: only the j others
        fit = np.maximum(f0 + pay, FITNESS_FLOOR)
        dead = rng.integers(0, pop, pop)
        parents = rng.choice(pop, size=pop, p=fit / fit.sum())
        new = s.copy()
        new[dead] = s[parents]
        s = new
        share[gen + 1] = s.mean()
    return dict(share=share, absorbed_at=absorbed_at)


def neighbour_lists(n: int, pairs: np.ndarray) -> list[np.ndarray]:
    out: list[list[int]] = [[] for _ in range(n)]
    for i, j in np.asarray(pairs, dtype=int):
        out[i].append(int(j))
        out[j].append(int(i))
    return [np.array(sorted(v), dtype=np.int64) for v in out]


def _spatial_job(job: dict[str, Any]) -> dict[str, Any]:
    """One spatial run, self-contained so that it can execute in a worker process."""
    n, pairs = job["n"], job["pairs"]
    dist = graph_distances(n, pairs)
    groups = group_structures(dist, job["d"], job["h"], job["s"], job["benefit"])
    rng = np.random.default_rng(job["seed"])
    s0 = (rng.random(n) < job["x0"]).astype(np.int8)
    res = run_death_birth(neighbour_lists(n, pairs), groups, job["cost"], s0, job["generations"], job["f0"],
                          rng, job["inner"])
    w = job["window"]
    return dict(key=job["key"], seed=job["seed"], share=float(res["share"][-w:].mean()),
                share_inner=float(res["share_inner"][-w:].mean()), share_outer=float(res["share_outer"][-w:].mean()),
                final_share=float(res["share"][-1]), absorbed_at=res["absorbed_at"],
                trajectory=res["share"][:: max(1, job["generations"] // 200)].tolist(),
                mean_group=float(groups["sizes"].mean()))


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean over runs of the per-run time-averaged share; SE = sample sd / sqrt(runs)."""
    def stat(field: str) -> tuple[float, float]:
        vals = np.array([r[field] for r in runs], dtype=float)
        se = float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else float("nan")
        return float(vals.mean()), se
    mean, se = stat("share")
    delta = np.array([r["share_outer"] - r["share_inner"] for r in runs])
    return dict(runs=len(runs), share=mean, se=se, per_run=[r["share"] for r in runs],
                share_inner=stat("share_inner")[0], share_outer=stat("share_outer")[0],
                delta=float(delta.mean()), delta_se=float(delta.std(ddof=1) / math.sqrt(len(delta))) if len(delta) > 1 else float("nan"),
                absorbed=[r["absorbed_at"] for r in runs], final=[r["final_share"] for r in runs],
                mean_group=runs[0].get("mean_group"))


# ----------------------------------------------------------------------------------------------
# The full run: voltage checks, law checks, spatial scenarios, criteria
# ----------------------------------------------------------------------------------------------
def voltage_checks(tissue: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    n, pairs, seeded = tissue["n"], tissue["pairs"], tissue["seeded"]
    e, rate = p["e_leak_mv"], p["g_leak_s"] / p["c_farad"]
    times = np.linspace(0.0, p["passive_duration_s"], int(round(p["passive_duration_s"] / p["passive_sample_s"])) + 1)
    v0 = np.where(seeded, p["v_seed_mv"], e).astype(float)
    rng = np.random.default_rng(p["seed"])
    half = pairs[np.sort(rng.choice(len(pairs), size=len(pairs) // 2, replace=False))]
    full = passive_solve(v0, passive_operator(n, pairs, p, p["kappa"]), times, e)
    thin = passive_solve(v0, passive_operator(n, half, p, p["kappa"]), times, e)
    off = passive_solve(v0, passive_operator(n, pairs, p, 0.0), times, e)
    out: dict[str, Any] = dict(times=times, full=full, off=off, seeded_cells=int(seeded.sum()))
    out["V1"] = check_rc1(full, e, 1e-6)
    rc2 = {name: check_rc2(hist, times, e, rate, 1e-6) for name, hist in (("full", full), ("half_edges", thin), ("uncoupled", off))}
    out["V2"] = dict(graphs=rc2, max_residual_mv=max(v["max_residual_mv"] for v in rc2.values()), ok=all(v["ok"] for v in rc2.values()))
    out["V3"] = check_rc3(off, e, 1e-9)
    err = two_cell_error(p)
    out["V4"] = dict(max_error_mv=err, ok=bool(err <= 1e-6))
    # V5 bistable same-side invariance
    bt = np.linspace(0.0, p["passive_duration_s"], int(round(p["passive_duration_s"] / p["bistable_sample_s"])) + 1)
    below0 = np.where(seeded, p["below_start_mv"], p["v_low_mv"]).astype(float)
    above0 = np.where(seeded, p["above_start_mv"], p["v_high_mv"]).astype(float)
    v5 = {}
    for label, start in (("below", below0), ("above", above0)):
        for kappa in (p["kappa"], 0.0):
            hist = bistable_solve(start, n, pairs, bt, p, kappa)
            v5[f"{label}_kappa_{kappa:g}"] = check_same_side(hist, p["v_thr_mv"])
            if label == "below" and kappa == p["kappa"]:
                out["bistable_times"], out["bistable_below"] = bt, hist
    out["V5"] = dict(cases=v5, min_margin_mv=min(c["margin_mv"] for c in v5.values()), ok=all(c["ok"] for c in v5.values()))
    # V6 uniform states are equilibria on the full and on a cut graph
    worst = 0.0
    for level in (p["v_low_mv"], p["v_high_mv"]):
        for edges in (pairs, half):
            adj = adjacency(n, edges)
            coupling = (p["kappa"] * p["g_gap_s"] / p["c_farad"]) * (adj - diags(np.asarray(adj.sum(axis=1)).ravel()))
            worst = max(worst, float(np.max(np.abs(bistable_rhs(np.full(n, level), coupling.tocsr(), p)))))
    out["V6"] = dict(max_abs_drift_mv_per_s=worst, ok=bool(worst <= 1e-9))
    # V7 broken variants must be flagged by the same checks
    broken_rc = passive_solve(v0, passive_operator(n, pairs, p, p["kappa"], directed=True), times, e)
    rc2_broken = check_rc2(broken_rc, times, e, rate, 1e-6)
    broken_bi = bistable_solve(below0, n, pairs, bt, p, p["kappa"], inject=100.0)  # 100 mV/s constant drive, not in the model
    side_broken = check_same_side(broken_bi, p["v_thr_mv"])
    out["V7"] = dict(asymmetric_rc2_residual_mv=rc2_broken["max_residual_mv"], asymmetric_flagged=bool(rc2_broken["max_residual_mv"] > 0.01),
                     injected_current_margin_mv=side_broken["margin_mv"], injected_flagged=bool(side_broken["ok"] is False),
                     ok=bool(rc2_broken["max_residual_mv"] > 0.01 and side_broken["ok"] is False))
    return out


def pattern_persistence(tissue: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    """S5: does a core/rim two-basin voltage pattern survive in the bistable model?"""
    n, pairs = tissue["n"], tissue["pairs"]
    v0 = voltage_field("core_depol", tissue["inner"], p["v_low_mv"], p["v_high_mv"])
    times = np.linspace(0.0, p["pattern_duration_s"], int(round(p["pattern_duration_s"] / 0.1)) + 1)
    off = bistable_solve(v0, n, pairs, times, p, 0.0, max_step=0.05)
    on = bistable_solve(v0, n, pairs, times, p, p["kappa"], max_step=0.05)
    above = (on > p["v_thr_mv"]).mean(axis=1)
    one_side = np.flatnonzero((above == 0.0) | (above == 1.0))
    final_above = float(above[-1])
    return dict(times=times, fraction_above=above, mean_mv=on.mean(axis=1),
                uncoupled_max_change_mv=float(np.max(np.abs(off[-1] - v0))),
                coupled_final_fraction_above=final_above,
                coupled_final_side="depolarized" if final_above == 1.0 else "hyperpolarized" if final_above == 0.0 else "mixed",
                coupled_final_range_mv=[float(on[-1].min()), float(on[-1].max())],
                coupled_one_side_from_s=float(times[one_side[0]]) if len(one_side) else None,
                start_mean_mv=float(v0.mean()),
                ok=bool(np.max(np.abs(off[-1] - v0)) <= 1e-6 and final_above in (0.0, 1.0)))


def well_mixed_block(p: dict[str, Any]) -> dict[str, Any]:
    n, pop = p["wm_group"], p["n_cells"]
    brow = benefit_row(n, p["h"], p["s"], "sigmoid")
    states = {
        "hyperpolarized (-65 mV)": float(h_cost_ratio(np.array([p["v_low_mv"]]), p["c0"], p["hcost_fold"], p["hcost_sigma"], p["v_low_mv"], p["v_high_mv"])[0]),
        "null (c0)": float(p["c0"]),
        "depolarized (-20 mV)": float(h_cost_ratio(np.array([p["v_high_mv"]]), p["c0"], p["hcost_fold"], p["hcost_sigma"], p["v_low_mv"], p["v_high_mv"])[0]),
    }
    out: dict[str, Any] = dict(states={}, group=n, population=pop)
    for index, (name, ratio) in enumerate(states.items()):
        law = stable_share_law(ratio, n, brow)
        runs = []
        for r in range(p["wm_runs"]):
            rng = np.random.default_rng([p["seed"], 100 + index, r])
            res = run_well_mixed(pop, n, brow, ratio, p["x0"], p["wm_generations"], p["f0"], rng)
            runs.append(dict(share=float(res["share"][-p["wm_window"]:].mean()), absorbed_at=res["absorbed_at"],
                             trajectory=res["share"][:: max(1, p["wm_generations"] // 200)].tolist()))
        vals = np.array([r["share"] for r in runs])
        out["states"][name] = dict(ratio=ratio, law=law, finite_population_root=stable_share_finite(ratio, n, brow, pop),
                                   share=float(vals.mean()), se=float(vals.std(ddof=1) / math.sqrt(len(vals))),
                                   per_run=vals.tolist(), absorbed=[r["absorbed_at"] for r in runs],
                                   trajectory=runs[0]["trajectory"])
    vol = {}
    for index, group in enumerate((p["wm_group_small"], p["wm_group"])):
        row = benefit_row(group, p["h"], p["s"], "volunteer")
        vals = []
        for r in range(p["wm_runs"]):
            rng = np.random.default_rng([p["seed"], 200 + index, r])
            res = run_well_mixed(pop, group, row, p["c_volunteer"], p["x0"], p["wm_generations"], p["f0"], rng)
            vals.append(float(res["share"][-p["wm_window"]:].mean()))
        vals = np.array(vals)
        vol[group] = dict(law=volunteer_share_law(p["c_volunteer"], group), share=float(vals.mean()),
                          se=float(vals.std(ddof=1) / math.sqrt(len(vals))), per_run=vals.tolist())
    out["volunteer"] = vol
    return out


def whole_graph_identity(tissue: dict[str, Any], p: dict[str, Any], configs: int = 100) -> dict[str, Any]:
    """G4: with every group equal to the whole graph, producer payoff - non-producer payoff = -c
    in every configuration (VoltagePublicGoods.whole_population_group_no_gain)."""
    n = tissue["n"]
    groups = group_structures(tissue["dist"], tissue["diameter"], p["h"], p["s"], "sigmoid")
    cost = np.full(n, p["c0"])
    rng = np.random.default_rng([p["seed"], 300])
    worst = 0.0
    drawn = evaluated = 0
    while evaluated < configs:       # a draw with no producer or no non-producer has no pair to compare: draw again
        drawn += 1
        s = (rng.random(n) < rng.random()).astype(np.int8)
        if s.sum() in (0, n):
            continue
        evaluated += 1
        pay = payoffs(s, groups, cost)
        diff = pay[s == 1][:, None] - pay[s == 0][None, :]
        worst = max(worst, float(np.max(np.abs(diff + p["c0"]))))
    return dict(configurations=evaluated, drawn=drawn, max_abs_deviation=worst,
                all_groups_are_everyone=bool((groups["sizes"] == n).all()))


def make_jobs(tissue: dict[str, Any], p: dict[str, Any], key: str, benefit: str, d: int, cost: np.ndarray,
              runs: int | None = None) -> list[dict[str, Any]]:
    return [dict(key=key, n=tissue["n"], pairs=tissue["pairs"], inner=tissue["inner"], d=int(d), h=p["h"], s=p["s"],
                 benefit=benefit, cost=np.asarray(cost, dtype=float), seed=p["seed"] + 1 + r, x0=p["x0"],
                 generations=p["generations"], window=p["window"], f0=p["f0"])
            for r in range(p["runs"] if runs is None else runs)]


def spatial_block(tissue: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    n, inner = tissue["n"], tissue["inner"]
    lo, hi = p["v_low_mv"], p["v_high_mv"]
    fields = {name: voltage_field(name, inner, lo, hi) for name in ("uniform_hyper", "uniform_depol", "core_depol", "rim_depol")}
    hcost = lambda v, sigma=p["hcost_sigma"]: h_cost_ratio(v, p["c0"], p["hcost_fold"], sigma, lo, hi)  # noqa: E731
    jobs: list[dict[str, Any]] = []
    jobs += make_jobs(tissue, p, "null", "sigmoid", p["d_null"], null_cost(fields["uniform_hyper"], p["c0"]))
    for name, field in fields.items():
        jobs += make_jobs(tissue, p, f"hcost:{name}", "sigmoid", p["d_null"], hcost(field))
    vol_cost = np.full(n, p["c_volunteer"])
    for d in p["range_values"]:
        jobs += make_jobs(tissue, p, f"volunteer:d={d}", "volunteer", d, vol_cost)
    hrange = [h_range_distance(k, n, tissue["pairs"], tissue["dist"], p["hrange_lambda"], p["hrange_theta"]) for k in p["kappa_values"]]
    done = {f"volunteer:d={d}" for d in p["range_values"]}
    for item in hrange:
        key = f"volunteer:d={item['d']}"
        if key not in done:
            done.add(key)
            jobs += make_jobs(tissue, p, key, "volunteer", item["d"], vol_cost)
    jobs += make_jobs(tissue, p, "whole_graph", "sigmoid", tissue["diameter"], np.full(n, p["c0"]), runs=3)
    if p["jobs"] > 1:
        with ProcessPoolExecutor(max_workers=p["jobs"]) as pool:
            results = list(pool.map(_spatial_job, jobs))
    else:
        results = [_spatial_job(j) for j in jobs]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for res in results:
        grouped.setdefault(res["key"], []).append(res)
    summary = {key: summarize(sorted(v, key=lambda r: r["seed"])) for key, v in grouped.items()}
    traj = {key: sorted(v, key=lambda r: r["seed"])[0]["trajectory"] for key, v in grouped.items()}
    # S6: the switches are clean
    anti_core = h_cost_ratio(fields["core_depol"], p["c0"], p["hcost_fold"], -p["hcost_sigma"], lo, hi)
    pro_rim = hcost(fields["rim_depol"])
    null_fields_equal = all(np.array_equal(null_cost(f, p["c0"]), null_cost(fields["uniform_hyper"], p["c0"])) for f in fields.values())
    null_range_equal = len({null_range(k, p["d_null"]) for k in p["kappa_values"]}) == 1
    probe = make_jobs(tissue, dict(p, generations=20, window=5), "probe", "sigmoid", p["d_null"], null_cost(fields["uniform_hyper"], p["c0"]), runs=1)[0]
    probe_a = _spatial_job(probe)
    probe_b = _spatial_job(dict(probe, cost=null_cost(fields["core_depol"], p["c0"]), d=null_range(1.0, p["d_null"])))
    switches = dict(anti_core_equals_pro_rim=bool(np.array_equal(anti_core, pro_rim)),
                    null_cost_same_for_every_field=bool(null_fields_equal),
                    null_range_same_for_every_kappa=bool(null_range_equal),
                    null_trajectory_identical=bool(probe_a["trajectory"] == probe_b["trajectory"]))
    return dict(summary=summary, trajectories=traj, hrange=hrange, fields={k: v.tolist() for k, v in fields.items()},
                cost_levels=dict(hyper=float(hcost(np.array([lo]))[0]), null=float(p["c0"]), depol=float(hcost(np.array([hi]))[0])),
                switches=switches)


def evaluate(tissue, volt, pattern, wm, identity, spatial, p) -> list[dict[str, Any]]:
    """The pre-registered criteria (delphisci .../models/spheroid-voltage-public-goods/prereg.json),
    one row each, pass or fail."""
    rows: list[dict[str, Any]] = []

    def add(cid: str, ok: bool, detail: str) -> None:
        rows.append(dict(id=cid, outcome="pass" if ok else "fail", detail=detail))

    add("V1_RC1_envelope", volt["V1"]["ok"], f"max exit {volt['V1']['max_exit_mv']:.3e} mV (<= 1e-6)")
    add("V2_RC2_mean_decay", volt["V2"]["ok"], f"max residual {volt['V2']['max_residual_mv']:.3e} mV over full, half-edge and uncoupled graphs (<= 1e-6)")
    add("V3_RC3_uncoupled_rest", volt["V3"]["ok"], f"max departure {volt['V3']['max_departure_mv']:.3e} mV over {volt['V3']['cells_at_rest']} cells (<= 1e-9)")
    add("V4_two_cell", volt["V4"]["ok"], f"max error {volt['V4']['max_error_mv']:.3e} mV (<= 1e-6)")
    add("V5_bistable_same_side", volt["V5"]["ok"], f"smallest distance kept from the threshold {volt['V5']['min_margin_mv']:.4f} mV over 4 cases (> 0)")
    add("V6_uniform_equilibria", volt["V6"]["ok"], f"max |dV/dt| {volt['V6']['max_abs_drift_mv_per_s']:.3e} mV/s (<= 1e-9)")
    add("V7_broken_variants_flagged", volt["V7"]["ok"],
        f"asymmetric coupling: RC2 residual {volt['V7']['asymmetric_rc2_residual_mv']:.4f} mV (> 0.01, flagged {volt['V7']['asymmetric_flagged']}); "
        f"injected current: crossing flagged {volt['V7']['injected_flagged']}")
    st = wm["states"]
    names = list(st)
    resid = {k: st[k]["share"] - st[k]["law"]["x_stable"] for k in names}
    add("G1_ratio_law_location", all(abs(v) <= 0.05 for v in resid.values()),
        "; ".join(f"{k}: simulated {st[k]['share']:.4f}, law {st[k]['law']['x_stable']:.4f}, residual {resid[k]:+.4f}" for k in names) + " (|residual| <= 0.05)")
    gap1 = st[names[0]]["share"] - st[names[1]]["share"]
    gap2 = st[names[1]]["share"] - st[names[2]]["share"]
    add("G2_ratio_law_order", gap1 >= 0.03 and gap2 >= 0.03, f"hyper - null = {gap1:+.4f}, null - depol = {gap2:+.4f} (each >= 0.03)")
    vol = wm["volunteer"]
    small, large = p["wm_group_small"], p["wm_group"]
    add("G3_volunteer_well_mixed",
        all(abs(vol[g]["share"] - vol[g]["law"]) <= 0.03 for g in vol) and vol[large]["share"] < vol[small]["share"],
        "; ".join(f"n = {g}: simulated {vol[g]['share']:.4f}, law {vol[g]['law']:.4f}" for g in vol) + " (|residual| <= 0.03, larger group lower)")
    sm = spatial["summary"]
    wg = sm["whole_graph"]
    add("G4_whole_graph_identity", identity["max_abs_deviation"] <= 1e-12 and max(wg["final"]) <= 0.02,
        f"max |payoff difference + c0| = {identity['max_abs_deviation']:.3e} over {identity['configurations']} configurations (<= 1e-12); "
        f"final producer shares {wg['final']} (each <= 0.02)")
    hy, de, nu = sm["hcost:uniform_hyper"], sm["hcost:uniform_depol"], sm["null"]
    diff = hy["share"] - de["share"]
    se_diff = math.hypot(hy["se"], de["se"])
    add("S1_uniform_voltage_shifts_share", diff >= 0.05 and diff >= 2 * se_diff and hy["share"] >= nu["share"] >= de["share"],
        f"hyper {hy['share']:.4f} (SE {hy['se']:.4f}), null {nu['share']:.4f} (SE {nu['se']:.4f}), depol {de['share']:.4f} (SE {de['se']:.4f}); "
        f"hyper - depol = {diff:+.4f}, 2 SE_diff = {2 * se_diff:.4f} (>= 0.05, >= 2 SE_diff, null between)")
    core, rim = sm["hcost:core_depol"], sm["hcost:rim_depol"]
    shift_core, shift_rim = core["delta"] - nu["delta"], rim["delta"] - nu["delta"]
    add("S2_radial_signature", shift_core >= 0.05 and shift_rim <= -0.05,
        f"Delta(null) = {nu['delta']:+.4f}; Delta(core_depol) - Delta(null) = {shift_core:+.4f} (>= +0.05); "
        f"Delta(rim_depol) - Delta(null) = {shift_rim:+.4f} (<= -0.05)")
    ds = list(p["range_values"])
    v = [sm[f"volunteer:d={d}"] for d in ds]
    gaps = [(v[i]["share"] - v[i + 1]["share"], 2 * math.hypot(v[i]["se"], v[i + 1]["se"])) for i in range(len(v) - 1)]
    add("S3_range_lowers_share_on_graph", all(g > 0 and g >= t for g, t in gaps),
        "; ".join(f"d = {d}: {x['share']:.4f} (SE {x['se']:.4f}, mean group {x['mean_group']:.1f})" for d, x in zip(ds, v))
        + "; gaps " + ", ".join(f"{g:+.4f} vs 2 SE_diff {t:.4f}" for g, t in gaps))
    hr = spatial["hrange"]
    dvals = [item["d"] for item in hr]
    shares = [sm[f"volunteer:d={d}"]["share"] for d in dvals]
    nondecreasing = all(a <= b for a, b in zip(dvals, dvals[1:]))
    ordered = all(shares[i] > shares[i + 1] for i in range(len(dvals) - 1) if dvals[i] < dvals[i + 1])
    add("S4_h_range_dose_response", nondecreasing and len(set(dvals)) >= 3 and shares[0] >= 0.99 and ordered,
        "; ".join(f"kappa = {item['kappa']:g}: d = {item['d']}, share {x:.4f}" for item, x in zip(hr, shares))
        + f" (d non-decreasing: {nondecreasing}; distinct d: {len(set(dvals))}, need >= 3; share at kappa = 0 >= 0.99; share falls whenever d rises: {ordered})")
    add("S5_pattern_persistence", pattern["ok"],
        f"kappa = 0: max change {pattern['uncoupled_max_change_mv']:.3e} mV (<= 1e-6); kappa = {p['kappa']:g}: fraction above threshold at "
        f"{p['pattern_duration_s']:g} s = {pattern['coupled_final_fraction_above']:.3f} ({pattern['coupled_final_side']}; one side from "
        f"{pattern['coupled_one_side_from_s']} s; start mean {pattern['start_mean_mv']:.2f} mV)")
    sw = spatial["switches"]
    add("S6_switches_are_clean", all(sw.values()), ", ".join(f"{k}: {val}" for k, val in sw.items()))
    return rows


def write_metrics(path: Path, tissue, volt, pattern, wm, identity, spatial, criteria, reference, p) -> None:
    """Every compared quantity: reference value, simulated value, residual, criterion."""
    outcome = {c["id"]: c["outcome"] for c in criteria}
    rows: list[list[Any]] = []

    def add(quantity, ref, kind, source, sim, criterion, unit=""):
        resid = "" if ref is None or sim is None or isinstance(ref, str) or isinstance(sim, str) else sim - ref
        rows.append([quantity, unit, "" if ref is None else ref, kind, source, "" if sim is None else sim, resid,
                     criterion, outcome.get(criterion, "not a criterion")])

    add("RC1 envelope exit, full graph", 0.0, "proved", "law passive-rc-network (RC1)", volt["V1"]["max_exit_mv"], "V1_RC1_envelope", "mV")
    for name, item in volt["V2"]["graphs"].items():
        add(f"RC2 mean-decay residual, {name}", 0.0, "proved", "law passive-rc-network (RC2)", item["max_residual_mv"], "V2_RC2_mean_decay", "mV")
    add("RC3 departure from rest, uncoupled", 0.0, "proved", "law passive-rc-network (RC3)", volt["V3"]["max_departure_mv"], "V3_RC3_uncoupled_rest", "mV")
    add("two-cell closed form, max error", 0.0, "law-formula", "two-mode solution of the passive RC pair", volt["V4"]["max_error_mv"], "V4_two_cell", "mV")
    for name, item in volt["V5"]["cases"].items():
        add(f"bistable same-side start, distance kept from threshold, {name}", "> 0", "proved", "law bioelectric-bistable-memory (basin invariance)", item["margin_mv"], "V5_bistable_same_side", "mV")
    add("drift at the uniform memory states", 0.0, "proved", "law bioelectric-bistable-memory (uniform equilibria)", volt["V6"]["max_abs_drift_mv_per_s"], "V6_uniform_equilibria", "mV/s")
    add("BROKEN asymmetric coupling: RC2 residual", "> 0.01", "must fail", "self-check of the checker", volt["V7"]["asymmetric_rc2_residual_mv"], "V7_broken_variants_flagged", "mV")
    add("BROKEN injected current: distance from threshold", "< 0", "must fail", "self-check of the checker", volt["V7"]["injected_current_margin_mv"], "V7_broken_variants_flagged", "mV")
    for name, item in wm["states"].items():
        add(f"well-mixed stable producer share, {name}, r = {item['ratio']:g}", item["law"]["x_stable"], "law-formula",
            "law public-goods-cost-benefit-ratio: largest root of gain(x) = r (binomial, n = %d)" % wm["group"], item["share"], "G1_ratio_law_location", "share")
        add(f"same, finite-population (hypergeometric, N = {wm['population']}) root", item["finite_population_root"], "law-formula",
            "hypergeometric version of the same root", item["share"], "G1_ratio_law_location", "share")
    names = list(wm["states"])
    add("well-mixed share, hyperpolarized minus null", ">= 0.03", "proved (order)", "law public-goods-cost-benefit-ratio part 4; VoltagePublicGoods (proposed)",
        wm["states"][names[0]]["share"] - wm["states"][names[1]]["share"], "G2_ratio_law_order", "share")
    add("well-mixed share, null minus depolarized", ">= 0.03", "proved (order)", "law public-goods-cost-benefit-ratio part 4; VoltagePublicGoods (proposed)",
        wm["states"][names[1]]["share"] - wm["states"][names[2]]["share"], "G2_ratio_law_order", "share")
    for group, item in wm["volunteer"].items():
        add(f"well-mixed volunteer share, n = {group}, c = {p['c_volunteer']:g}", item["law"], "law-formula",
            "law public-goods-sharing-range: x* = 1 - c^(1/(n-1))", item["share"], "G3_volunteer_well_mixed", "share")
    add("whole-graph groups: |producer payoff - non-producer payoff + c0|", 0.0, "proved", "VoltagePublicGoods.whole_population_group_no_gain (proposed)",
        identity["max_abs_deviation"], "G4_whole_graph_identity", "benefit units")
    sm = spatial["summary"]
    add("whole-graph groups: final producer share (max over runs)", "<= 0.02", "proved (direction)", "same lemma: producers are less fit by c0 in every configuration",
        max(sm["whole_graph"]["final"]), "G4_whole_graph_identity", "share")
    for key, label in (("hcost:uniform_hyper", "H-cost, uniformly hyperpolarized"), ("null", "null"), ("hcost:uniform_depol", "H-cost, uniformly depolarized")):
        add(f"spheroid producer share, {label}", None, "no reference (no theorem on the graph, no specimen)", "", sm[key]["share"], "S1_uniform_voltage_shifts_share", "share")
    add("spheroid share, hyperpolarized minus depolarized (H-cost)", ">= 0.05", "pre-registered ordering", "prereg.json S1",
        sm["hcost:uniform_hyper"]["share"] - sm["hcost:uniform_depol"]["share"], "S1_uniform_voltage_shifts_share", "share")
    add("rim-minus-core producer share, null", None, "no reference", "", sm["null"]["delta"], "S2_radial_signature", "share")
    add("rim-minus-core shift against null, core depolarized (H-cost)", ">= 0.05", "pre-registered ordering", "prereg.json S2",
        sm["hcost:core_depol"]["delta"] - sm["null"]["delta"], "S2_radial_signature", "share")
    add("rim-minus-core shift against null, rim depolarized (H-cost)", "<= -0.05", "pre-registered ordering", "prereg.json S2",
        sm["hcost:rim_depol"]["delta"] - sm["null"]["delta"], "S2_radial_signature", "share")
    for d in p["range_values"]:
        item = sm[f"volunteer:d={d}"]
        add(f"spheroid volunteer share, d = {d} (mean group {item['mean_group']:.1f})", volunteer_share_law(p["c_volunteer"], max(2, int(round(item["mean_group"])))),
            "law-formula at the mean group size (well-mixed; NOT a prediction for the graph)", "law public-goods-sharing-range", item["share"], "S3_range_lowers_share_on_graph", "share")
    for item in spatial["hrange"]:
        add(f"H-range: sharing range at kappa = {item['kappa']:g}", None, "assumed map, no reference", "", item["d"], "S4_h_range_dose_response", "edges")
        add(f"H-range: volunteer share at kappa = {item['kappa']:g}", None, "no reference", "", sm[f"volunteer:d={item['d']}"]["share"], "S4_h_range_dose_response", "share")
    add("voltage pattern, coupling off: max change after %g s" % p["pattern_duration_s"], 0.0, "proved", "law bioelectric-bistable-memory (no autonomous crossing; equilibria)",
        pattern["uncoupled_max_change_mv"], "S5_pattern_persistence", "mV")
    add("voltage pattern, kappa = %g: fraction of cells above threshold at %g s" % (p["kappa"], p["pattern_duration_s"]), "0 or 1", "pre-registered expectation",
        "prereg.json S5 (mixed starts are outside the law)", pattern["coupled_final_fraction_above"], "S5_pattern_persistence", "fraction")
    for item in reference["measured_voltage_ranges"]:
        val = item["value"]
        lo, hi = (val if isinstance(val, list) else (val, val))
        for state, level in (("V_low", p["v_low_mv"]), ("V_high", p["v_high_mv"])):
            inside = lo <= level <= hi
            add(f"PARAMETER (not model output): {state} = {level:g} mV against {item['name']}", f"{lo} to {hi}" if lo != hi else lo,
                item["kind"], item["claim"], f"{level:g} ({'inside' if inside else 'outside'})", "not a criterion", "mV")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "unit", "reference_value", "reference_kind", "reference_source", "simulated_value", "residual", "criterion", "criterion_outcome"])
        writer.writerows(rows)


def make_figure(path: Path, tissue, volt, pattern, wm, spatial, reference, p) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(21, 10))
    ink, hyper_c, depol_c, null_c = "#222222", "#2b6cb0", "#c0392b", "#6b7280"

    ax = axes[0, 0]
    pos, inner = tissue["pos"], tissue["inner"]
    slab = np.abs(pos[:, 2] - pos[:, 2].mean()) <= 1.5 * tissue["cell_radius_um"]
    ax.scatter(pos[slab & inner, 0], pos[slab & inner, 1], s=70, c=depol_c, alpha=0.8, label="inner half (core)")
    ax.scatter(pos[slab & ~inner, 0], pos[slab & ~inner, 1], s=70, c=hyper_c, alpha=0.8, label="outer half (rim)")
    for i, j in tissue["pairs"]:
        if slab[i] and slab[j]:
            ax.plot(pos[[i, j], 0], pos[[i, j], 1], color="#999999", lw=0.4, zorder=0)
    ax.set_aspect("equal")
    ax.set_title(f"Generated spheroid, central slab\n{tissue['n']} cells, {len(tissue['pairs'])} contacts, mean degree {tissue['degree'].mean():.2f}, diameter {tissue['diameter']} edges", fontsize=10)
    ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)"); ax.legend(fontsize=8, loc="upper right")

    ax = axes[0, 1]
    t = volt["times"]
    rate = p["g_leak_s"] / p["c_farad"]
    ref = p["e_leak_mv"] + (volt["full"][0].mean() - p["e_leak_mv"]) * np.exp(-rate * t)
    ax.plot(t, ref, color=ink, lw=4, alpha=0.35, label="RC2 theorem: exp(-(g_leak/C) t)")
    ax.plot(t, volt["full"].mean(axis=1), color=hyper_c, lw=1.5, label="simulated, full graph")
    ax.plot(t, volt["off"].mean(axis=1), color=depol_c, lw=1.2, ls="--", label="simulated, coupling off")
    ax.set_title(f"Passive RC: tissue mean (RC2 residual {volt['V2']['max_residual_mv']:.1e} mV;\nRC1 exit {volt['V1']['max_exit_mv']:.1e} mV; RC3 departure {volt['V3']['max_departure_mv']:.1e} mV)", fontsize=10)
    ax.set_xlabel("time (s)"); ax.set_ylabel("mean voltage (mV)"); ax.legend(fontsize=8)

    ax = axes[0, 2]
    bt, hist = volt["bistable_times"], volt["bistable_below"]
    ax.plot(bt, hist.max(axis=1), color=depol_c, label="highest cell, start wholly below threshold")
    ax.axhline(p["v_thr_mv"], color="#e67e22", lw=1.2, label="threshold (law: not crossed)")
    ax.set_ylim(p["v_low_mv"] - 2, p["v_high_mv"] + 2)
    ax.set_xlabel("time (s)"); ax.set_ylabel("voltage (mV)"); ax.legend(fontsize=8, loc="lower right")
    ins = ax.inset_axes([0.42, 0.52, 0.55, 0.42])
    ins.plot(pattern["times"], pattern["fraction_above"], color=ink, lw=1.5)
    ins.set_ylim(-0.05, 1.05); ins.set_xlabel("time (s)", fontsize=7); ins.set_ylabel("fraction above\nthreshold", fontsize=7)
    ins.set_title(f"core/rim pattern, kappa = {p['kappa']:g}: ends {pattern['coupled_final_side']}", fontsize=7)
    ins.tick_params(labelsize=7)
    ax.set_title(f"Bistable model: a start wholly below threshold stays below\n(smallest margin {volt['V5']['min_margin_mv']:.2f} mV); inset: a two-basin pattern under coupling", fontsize=10)

    ax = axes[0, 3]
    y = 0
    labels = []
    for item in reference["measured_voltage_ranges"]:
        val = item["value"]
        lo, hi = (val if isinstance(val, list) else (val, val))
        colour = "#444444" if item["kind"] == "measured" else "#9aa0a6"
        if lo == hi:
            ax.plot([lo], [y], "o", color=colour)
        else:
            ax.plot([lo, hi], [y, y], lw=6, color=colour, solid_capstyle="butt")
        labels.append(item["name"].split(",")[0][:44] + (" [measured]" if item["kind"] == "measured" else " [review]"))
        y += 1
    ax.axvline(p["v_low_mv"], color=hyper_c, lw=2, label=f"model V_low {p['v_low_mv']:g} mV [library, illustrative]")
    ax.axvline(p["v_high_mv"], color=depol_c, lw=2, label=f"model V_high {p['v_high_mv']:g} mV [library, illustrative]")
    ax.axvline(p["v_thr_mv"], color="#e67e22", lw=1, ls="--", label="model threshold")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("resting potential (mV)")
    ax.set_ylim(-1.6, len(labels) - 0.5)
    ax.set_title("Reported resting potentials (parameter context only;\nno specimen joins voltage and producers)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[1, 0]
    names = list(wm["states"])
    colours = [hyper_c, null_c, depol_c]
    for k, (name, colour) in enumerate(zip(names, colours)):
        item = wm["states"][name]
        ax.bar(k - 0.2, item["law"]["x_stable"], width=0.38, color="white", edgecolor=colour, hatch="//", label="ratio law (Lean): root of gain = r" if k == 0 else None)
        ax.bar(k + 0.2, item["share"], width=0.38, color=colour, yerr=item["se"], label="simulated, well mixed" if k == 0 else None)
        ax.text(k, max(item["share"], item["law"]["x_stable"]) + 0.03, f"r = {item['ratio']:g}", ha="center", fontsize=8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 1.3); ax.set_yticks(np.linspace(0, 1, 6)); ax.set_ylabel("stable producer share")
    ax.set_title(f"Well mixed (n = {wm['group']}, N = {wm['population']}): law against simulation\nH-cost is ASSUMED (fold {p['hcost_fold']:g}, sigma {p['hcost_sigma']:+d})", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1, 1]
    sm = spatial["summary"]
    keys = [("hcost:uniform_hyper", "H-cost\nuniform hyper", hyper_c), ("null", "null", null_c), ("hcost:uniform_depol", "H-cost\nuniform depol", depol_c),
            ("hcost:core_depol", "H-cost\ncore depol", "#8e44ad"), ("hcost:rim_depol", "H-cost\nrim depol", "#16a085")]
    for k, (key, label, colour) in enumerate(keys):
        ax.bar(k - 0.27, sm[key]["share_inner"], width=0.26, color=colour, alpha=0.45, label="core half" if k == 0 else None)
        ax.bar(k, sm[key]["share"], width=0.26, color=colour, yerr=sm[key]["se"], label="whole spheroid" if k == 0 else None)
        ax.bar(k + 0.27, sm[key]["share_outer"], width=0.26, color=colour, alpha=0.75, hatch="..", label="rim half" if k == 0 else None)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([k[1] for k in keys], fontsize=8)
    ax.set_ylim(0, 1.3); ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("producer share (final %d generations, %d runs)" % (p["window"], p["runs"]), fontsize=8)
    ax.set_title(f"3D spheroid, sigmoid game, d = {p['d_null']}: simulated only\n(no theorem on the graph, no specimen)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", ncol=3)

    ax = axes[1, 2]
    hr = spatial["hrange"]
    ds = sorted({int(k.split("=")[1]) for k in sm if k.startswith("volunteer:d=")})
    shares = [sm[f"volunteer:d={d}"]["share"] for d in ds]
    ses = [sm[f"volunteer:d={d}"]["se"] for d in ds]
    groups = [sm[f"volunteer:d={d}"]["mean_group"] for d in ds]
    ax.errorbar(ds, shares, yerr=ses, marker="o", color=ink, label="simulated on the spheroid (volunteer game)")
    law = [1.0 if g < 1.5 else volunteer_share_law(p["c_volunteer"], g) for g in groups]
    ax.plot(ds, law, marker="s", ls="--", color="#e67e22", label="well-mixed law 1 - c^(1/(n-1)) at the mean group size\n(context, not a prediction for the graph)")
    for item in hr:
        ax.annotate(f"kappa={item['kappa']:g}", (item["d"], sm[f"volunteer:d={item['d']}"]["share"]), textcoords="offset points",
                    xytext=(6, 6 + 9 * hr.index(item) % 30), fontsize=7, color="#8e44ad")
    ax.set_xlabel("sharing range d (edges); purple: the d that H-range gives each coupling factor", fontsize=8)
    ax.set_ylabel("producer share"); ax.set_ylim(-0.04, 1.3); ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_title("Producer share against sharing range, volunteer game\n(H-range, ASSUMED, maps coupling to d)", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1, 3]
    gens = np.linspace(0, p["generations"], len(spatial["trajectories"]["null"]))
    for key, label, colour in keys:
        ax.plot(gens, spatial["trajectories"][key], color=colour, lw=1.2, label=label.replace("\n", " "))
    ax.axvspan(p["generations"] - p["window"], p["generations"], color="#dddddd", alpha=0.6, label="averaging window")
    ax.set_xlabel("generation"); ax.set_ylabel("producer share (first run of each scenario)")
    ax.set_title("Trajectories on the spheroid", fontsize=10); ax.legend(fontsize=7)

    fig.suptitle("spheroid-voltage-public-goods: H-cost and H-range are ASSUMPTIONS; filled bars and lines are simulated; references are theorems, limits and parameter ranges, not a specimen",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def full_run(p: dict[str, Any], out_dir: Path, figure_path: Path) -> int:
    started = time.time()
    reference = load_reference()
    tissue = build_tissue(p)
    print(f"[geometry] {tissue['n']} cells of radius {tissue['cell_radius_um']:.3f} um in a ball of {p['radius_um']:g} um; "
          f"{len(tissue['pairs'])} contacts, mean degree {tissue['degree'].mean():.3f}, min degree {tissue['degree'].min()}, "
          f"graph diameter {tissue['diameter']} edges, residual overlap {100 * tissue['max_overlap_fraction']:.2f} % of a diameter")
    volt = voltage_checks(tissue, p)
    pattern = pattern_persistence(tissue, p)
    print(f"[voltage] checks done ({time.time() - started:.0f} s)")
    wm = well_mixed_block(p)
    print(f"[well-mixed] done ({time.time() - started:.0f} s)")
    identity = whole_graph_identity(tissue, p)
    spatial = spatial_block(tissue, p)
    print(f"[spatial] done ({time.time() - started:.0f} s)")
    criteria = evaluate(tissue, volt, pattern, wm, identity, spatial, p)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(out_dir / "metrics.csv", tissue, volt, pattern, wm, identity, spatial, criteria, reference, p)
    make_figure(figure_path, tissue, volt, pattern, wm, spatial, reference, p)
    keep_volt = {k: v for k, v in volt.items() if k.startswith("V")}
    keep_volt["seeded_cells"] = volt["seeded_cells"]
    record = dict(
        model=SLUG, script=Path(__file__).name, command=" ".join(sys.argv), parameters=p,
        reference_sha256=REFERENCE_SHA256, library=LIBRARY,
        geometry=dict(cells=tissue["n"], cell_radius_um=tissue["cell_radius_um"], contacts=len(tissue["pairs"]),
                      mean_degree=float(tissue["degree"].mean()), min_degree=int(tissue["degree"].min()),
                      max_degree=int(tissue["degree"].max()), diameter_edges=tissue["diameter"],
                      residual_overlap_fraction=tissue["max_overlap_fraction"],
                      positions_sha256=hashlib.sha256(np.round(tissue["pos"], 9).tobytes()).hexdigest()),
        voltage=keep_volt,
        pattern={k: v for k, v in pattern.items() if k not in ("times", "fraction_above", "mean_mv")},
        well_mixed=wm, whole_graph_identity=identity,
        spatial=dict(summary=spatial["summary"], hrange=spatial["hrange"], cost_levels=spatial["cost_levels"], switches=spatial["switches"]),
        criteria=criteria, seconds=round(time.time() - started, 1),
        statement="H-cost and H-range are assumptions. Every number here is simulated or is a law prediction computed by this script; none is measured.",
    )
    (out_dir / "run_output.json").write_text(json.dumps(jsonable(record), indent=1) + "\n", encoding="utf-8")
    print()
    for c in criteria:
        print(f"  {c['outcome'].upper():4s}  {c['id']}: {c['detail']}")
    passed = sum(c["outcome"] == "pass" for c in criteria)
    print(f"\n[criteria] {passed} of {len(criteria)} pre-registered criteria passed "
          f"(model against theorems and limits; no specimen: the biological status is inconclusive whatever this count)")
    print(f"[written] {out_dir / 'metrics.csv'}, {out_dir / 'run_output.json'}, {figure_path} ({time.time() - started:.0f} s)")
    return 0


# ----------------------------------------------------------------------------------------------
# Self-test: deterministic assertions
# ----------------------------------------------------------------------------------------------
def self_test() -> None:
    checks: list[str] = []

    def ok(name: str, condition: bool) -> None:
        if not condition:
            raise AssertionError(f"[self-test] FAILED: {name}")
        checks.append(name)
        print(f"  ok  {name}")

    p = dict(DEFAULTS, n_cells=260, radius_um=60.0, seed=7, jobs=1)

    # 1. reference file
    ref = load_reference()
    ok("reference.json matches its pinned SHA-256 and says no specimen was found", ref["specimens"] == "none found")
    try:
        load_reference(expected="0" * 64)
        refused = False
    except RuntimeError:
        refused = True
    ok("BROKEN variant: a changed reference hash is refused", refused)

    # 2. geometry and contact rule
    tissue = build_tissue(p)
    again = build_tissue(p)
    ok("geometry is deterministic for a seed", np.array_equal(tissue["pos"], again["pos"]) and np.array_equal(tissue["pairs"], again["pairs"]))
    pos, radii, n = tissue["pos"], tissue["radii"], tissue["n"]
    gap = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    brute = np.argwhere(np.triu(gap <= p["contact_factor"] * (radii[:, None] + radii[None, :]), k=1))
    ok("contact rule: KD-tree edges equal the brute-force rule |x_i - x_j| <= 1.06 (a_i + a_j)", np.array_equal(brute, tissue["pairs"]))
    ok("all centres lie inside the ball and the graph is connected",
       bool(np.all(np.linalg.norm(pos, axis=1) <= p["radius_um"] - radii + 1e-9)) and tissue["diameter"] > 0)

    # 3-5. passive RC: two-cell closed form, RC1-RC3, broken variant
    ok("two coupled cells reproduce the closed form within 1e-6 mV", two_cell_error(p) <= 1e-6)
    volt = voltage_checks(tissue, p)
    ok("RC1: no cell leaves the voltage envelope", volt["V1"]["ok"])
    ok("RC2: tissue mean decays as exp(-(g_leak/C) t) on full, half-edge and uncoupled graphs", volt["V2"]["ok"])
    ok("RC3: uncoupled cells at rest stay at rest", volt["V3"]["ok"])
    ok("BROKEN variant: asymmetric coupling violates RC2 and the check reports it", volt["V7"]["asymmetric_flagged"])

    # 6. bistable model
    for level in (p["v_low_mv"], p["v_thr_mv"], p["v_high_mv"]):
        assert abs(float(cubic_drift(np.array([level]), p)[0])) < 1e-12
    eps = 1e-3
    slope = lambda v: float((cubic_drift(np.array([v + eps]), p) - cubic_drift(np.array([v - eps]), p))[0] / (2 * eps))  # noqa: E731
    ok("cubic: three equilibria, the outer two stable and the threshold unstable; g = 2/1035",
       slope(p["v_low_mv"]) < 0 < slope(p["v_thr_mv"]) and slope(p["v_high_mv"]) < 0 and abs(cubic_rate(p) - 2 / 1035) < 1e-15)
    ok("bistable law: starts wholly below (above) the threshold stay below (above), coupled and uncoupled", volt["V5"]["ok"])
    ok("bistable law: both uniform memory states have zero drift on the full and on a cut graph", volt["V6"]["ok"])
    ok("BROKEN variant: an injected current (outside the law) crosses the threshold and the check reports it", volt["V7"]["injected_flagged"])
    v_mixed = voltage_field("core_depol", tissue["inner"], p["v_low_mv"], p["v_high_mv"])
    ok("a mixed start is reported as outside the law, not as a pass", check_same_side(v_mixed[None, :], p["v_thr_mv"])["ok"] is None)

    # 7. benefit function
    row = benefit_row(30, 0.5, 20.0)
    ok("benefit: b(0) = 0, b(n) = 1, strictly increasing", row[0] == 0.0 and row[-1] == 1.0 and bool(np.all(np.diff(row) > 0)))
    raw = 1.0 / (1.0 + np.exp(-20.0 * (np.arange(31) / 30 - 0.5)))
    ok("benefit equals the normalized logistic [V(j) - V(0)]/[V(n) - V(0)]", np.allclose(row, (raw - raw[0]) / (raw[-1] - raw[0]), atol=0, rtol=1e-14))

    # 8. well-mixed identities pinned in Lean
    m, c = 29, 0.02
    x = 0.37
    w = binom.pmf(np.arange(m + 1), m, x)
    fit_p, fit_n = w @ row[1:] - c, w @ row[:-1]
    ok("Lean fit_diff: fitP - fitN = gain - c", abs((fit_p - fit_n) - (gain_binomial(x, 30, row) - c)) < 1e-14)
    vrow = benefit_row(30, 0.5, 20.0, "volunteer")
    ok("Lean gain_volunteer: the volunteer gain is (1 - x)^m", abs(gain_binomial(x, 30, vrow) - (1 - x) ** 29) < 1e-14)
    xv = volunteer_share_law(0.25, 30)
    ok("volunteer equilibrium 1 - c^(1/(n-1)) is the root of gain = c and falls with n (sharing-range law)",
       abs(gain_binomial(xv, 30, vrow) - 0.25) < 1e-12 and volunteer_share_law(0.25, 3) == 0.5 and volunteer_share_law(0.25, 2) == 0.75
       and volunteer_share_law(0.25, 30) < volunteer_share_law(0.25, 5))

    # 9. ratio law on the deterministic prediction
    ratios = [0.005, 0.01, 0.02, 0.04, 0.08]
    roots = [stable_share_law(r, 30, row) for r in ratios]
    ok("ratio law part 4: the stable share falls strictly as the ratio rises, and stays above the peak frequency",
       all(a["x_stable"] > b["x_stable"] for a, b in zip(roots, roots[1:])) and all(r["x_stable"] > r["x_peak"] for r in roots))
    ok("ratio law part 2: a ratio above the peak gain leaves no producers", stable_share_law(roots[0]["gain_peak"] * 1.01, 30, row)["x_stable"] == 0.0)
    a_scale, k_cost = 3.0, 0.06
    grid = np.linspace(0.01, 0.99, 99)
    adv_scaled = np.array([a_scale * gain_binomial(g, 30, row) - k_cost for g in grid])
    adv_ratio = np.array([gain_binomial(g, 30, row) - k_cost / a_scale for g in grid])
    ok("ratio law part 1: scaling the benefit by a and setting the cost k has the sign of gain - k/a", np.array_equal(np.sign(adv_scaled), np.sign(adv_ratio)))
    fin = stable_share_finite(0.02, 30, row, 859)
    ok("finite-population (hypergeometric) root lies within 0.01 of the binomial root", fin is not None and abs(fin - roots[2]["x_stable"]) < 0.01)

    # 10. the Lean instance of VoltagePublicGoods.premises_satisfiable
    step = np.array([0.0, 0.0, 1.0, 1.0])
    ok("Lean stepGame: gain = 2x(1-x); equilibria 4/5 at r = 0.32 (-65 mV) and 7/10 at r = 0.42 (-20 mV)",
       abs(gain_binomial(0.3, 3, step) - 0.42) < 1e-14 and abs(gain_binomial(0.8, 3, step) - 0.32) < 1e-14
       and abs(gain_binomial(0.7, 3, step) - 0.42) < 1e-14 and abs((8 / 25 + (-20 + 65) / 450) - 0.42) < 1e-15)
    hyper = h_cost_ratio(np.array([p["v_low_mv"]]), 0.02, 4.0, +1, p["v_low_mv"], p["v_high_mv"])[0]
    depol = h_cost_ratio(np.array([p["v_high_mv"]]), 0.02, 4.0, +1, p["v_low_mv"], p["v_high_mv"])[0]
    ok("VoltagePublicGoods: with the ratio rising in voltage the depolarized stable share is strictly below the hyperpolarized one",
       hyper < depol and stable_share_law(depol, 30, row)["x_stable"] < stable_share_law(hyper, 30, row)["x_stable"])
    hyper_a = h_cost_ratio(np.array([p["v_low_mv"]]), 0.02, 4.0, -1, p["v_low_mv"], p["v_high_mv"])[0]
    depol_a = h_cost_ratio(np.array([p["v_high_mv"]]), 0.02, 4.0, -1, p["v_low_mv"], p["v_high_mv"])[0]
    ok("VoltagePublicGoods (anti): with the ratio falling in voltage the order reverses",
       stable_share_law(depol_a, 30, row)["x_stable"] > stable_share_law(hyper_a, 30, row)["x_stable"])

    # 11. whole-graph identity and its broken variant
    ident = whole_graph_identity(tissue, p, configs=30)
    ok("whole-graph groups: producer payoff - non-producer payoff = -c exactly", ident["all_groups_are_everyone"] and ident["max_abs_deviation"] <= 1e-12)
    near = group_structures(tissue["dist"], 1, p["h"], p["s"], "sigmoid")
    s = (np.random.default_rng(3).random(n) < 0.5).astype(np.int8)
    pay = payoffs(s, near, np.full(n, p["c0"]))
    spread = float(np.max(np.abs(pay[s == 1][:, None] - pay[s == 0][None, :] + p["c0"])))
    ok("BROKEN variant: with neighbour-sized groups the identity must not hold", spread > 1e-3)

    # 12. H-cost
    volts = np.linspace(-80.0, 0.0, 41)
    inc = h_cost_ratio(volts, 0.02, 4.0, +1, -65.0, -20.0)
    dec = h_cost_ratio(volts, 0.02, 4.0, -1, -65.0, -20.0)
    ok("H-cost: strictly monotone in voltage in the chosen direction; c0 F and c0 / F at the two memory states",
       bool(np.all(np.diff(inc) > 0)) and bool(np.all(np.diff(dec) < 0)) and abs(depol - 0.08) < 1e-15 and abs(hyper - 0.005) < 1e-15)
    core = voltage_field("core_depol", tissue["inner"], -65.0, -20.0)
    rim = voltage_field("rim_depol", tissue["inner"], -65.0, -20.0)
    ok("H-cost: (sigma = -1, core depolarized) is exactly (sigma = +1, rim depolarized)",
       np.array_equal(h_cost_ratio(core, 0.02, 4.0, -1, -65.0, -20.0), h_cost_ratio(rim, 0.02, 4.0, +1, -65.0, -20.0)))
    ok("null: the cost ignores the voltage field", np.array_equal(null_cost(core, 0.02), null_cost(rim, 0.02)))

    # 13. H-range
    hr = [h_range_distance(k, n, tissue["pairs"], tissue["dist"], p["hrange_lambda"], p["hrange_theta"]) for k in (0.0, 0.001, 0.01, 0.1, 1.0, 10.0)]
    dvals = [item["d"] for item in hr]
    ok("H-range: d(0) = 0 and d is non-decreasing in the coupling factor; the null range ignores coupling",
       dvals[0] == 0 and all(a <= b for a, b in zip(dvals, dvals[1:])) and dvals[-1] > 0 and null_range(0.0, 2) == null_range(10.0, 2) == 2)
    solo = group_structures(tissue["dist"], 0, p["h"], p["s"], "volunteer")
    ok("zero range: the group is the cell itself, so production is a private good (producer 1 - c, non-producer 0)",
       bool((solo["sizes"] == 1).all()) and np.allclose(payoffs(s, solo, np.full(n, 0.25)), np.where(s == 1, 0.75, 0.0)))

    # 14-15. death-birth bookkeeping, determinism, absorbing states
    groups = group_structures(tissue["dist"], 2, p["h"], p["s"], "sigmoid")
    nbrs = neighbour_lists(n, tissue["pairs"])
    cost = h_cost_ratio(core, p["c0"], 4.0, +1, -65.0, -20.0)
    run_a = run_death_birth(nbrs, groups, cost, s, 12, 0.0, np.random.default_rng(11), tissue["inner"], check_every=1)
    run_b = run_death_birth(nbrs, groups, cost, s, 12, 0.0, np.random.default_rng(11), tissue["inner"], check_every=1)
    ok("death-birth: incremental payoffs equal a full recomputation after every generation (conservation)", True)
    ok("death-birth: the same seed gives the identical trajectory", np.array_equal(run_a["share"], run_b["share"]) and np.array_equal(run_a["final"], run_b["final"]))
    ok("death-birth: shares stay in [0, 1] and the two halves average to the whole",
       bool(np.all((run_a["share"] >= 0) & (run_a["share"] <= 1))) and
       np.allclose(run_a["share"], (run_a["share_inner"] * tissue["inner"].sum() + run_a["share_outer"] * (~tissue["inner"]).sum()) / n))
    full = run_death_birth(nbrs, groups, cost, np.ones(n, dtype=np.int8), 5, 0.0, np.random.default_rng(1), tissue["inner"])
    none = run_death_birth(nbrs, groups, cost, np.zeros(n, dtype=np.int8), 5, 0.0, np.random.default_rng(1), tissue["inner"])
    ok("death-birth without mutation: all producers and no producers are absorbing", full["absorbed_at"] == 0 and none["absorbed_at"] == 0
       and full["share"][-1] == 1.0 and none["share"][-1] == 0.0)
    private = run_death_birth(nbrs, solo, np.full(n, 0.25), s, 80, 0.0, np.random.default_rng(5), tissue["inner"])
    ok("limit with a known answer: at zero range production is private and producers take over (share 1)", private["share"][-1] == 1.0)
    everyone = group_structures(tissue["dist"], tissue["diameter"], p["h"], p["s"], "sigmoid")
    lost = run_death_birth(nbrs, everyone, np.full(n, p["c0"]), s, 400, 0.0, np.random.default_rng(5), tissue["inner"])
    ok("limit with a known answer: with whole-graph groups producers are lost", lost["share"][-1] == 0.0)

    # 16. well-mixed simulation against the laws (fixed seed, so deterministic)
    res = run_well_mixed(600, 5, benefit_row(5, 0.5, 20.0, "volunteer"), 0.25, 0.5, 600, 0.0, np.random.default_rng(21))
    ok("well mixed, volunteer n = 5: the simulated share sits within 0.03 of 1 - c^(1/4)", abs(res["share"][-300:].mean() - volunteer_share_law(0.25, 5)) <= 0.03)
    lo_r = run_well_mixed(600, 30, row, 0.02, 0.5, 1200, 0.0, np.random.default_rng(22))["share"][-600:].mean()
    hi_r = run_well_mixed(600, 30, row, float(depol), 0.5, 1200, 0.0, np.random.default_rng(23))["share"][-600:].mean()
    ok("well mixed, sigmoid: raising the ratio from c0 to the depolarized value lowers the simulated share, each within 0.05 of the law",
       hi_r < lo_r and abs(lo_r - stable_share_law(0.02, 30, row)["x_stable"]) <= 0.05 and abs(hi_r - stable_share_law(depol, 30, row)["x_stable"]) <= 0.05)

    print(f"[self-test] All {len(checks)} checks passed (voltage laws RC1-RC3 and bistable invariance on a generated "
          f"{n}-cell spheroid, the public-goods ratio and sharing-range laws, the proposed voltage-memory rule, "
          f"5 broken variants rejected).")


# ----------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = DEFAULTS
    ap.add_argument("--self-test", action="store_true", help="run the deterministic checks and exit")
    ap.add_argument("--seed", type=int, default=d["seed"], help="seed of the geometry; run r of a scenario uses seed + 1 + r")
    ap.add_argument("--n-cells", type=int, default=d["n_cells"], help="[library count] number of cells")
    ap.add_argument("--radius-um", type=float, default=d["radius_um"], help="[library] spheroid radius")
    ap.add_argument("--packing", type=float, default=d["packing"], help="[assumed] packing fraction that sets the cell radius")
    ap.add_argument("--relax-sweeps", type=int, default=d["relax_sweeps"], help="[assumed] overlap-relaxation sweeps")
    ap.add_argument("--relax-factor", type=float, default=d["relax_factor"], help="[assumed] fraction of each overlap removed per sweep")
    ap.add_argument("--contact-factor", type=float, default=d["contact_factor"], help="[library] contact iff distance <= factor * sum of radii")
    ap.add_argument("--c-farad", type=float, default=d["c_farad"], help="[library] membrane capacitance (F)")
    ap.add_argument("--g-leak-s", type=float, default=d["g_leak_s"], help="[library] leak conductance (S)")
    ap.add_argument("--g-gap-s", type=float, default=d["g_gap_s"], help="[library] junction conductance (S)")
    ap.add_argument("--e-leak-mv", type=float, default=d["e_leak_mv"], help="[library] leak reversal (mV)")
    ap.add_argument("--v-seed-mv", type=float, default=d["v_seed_mv"], help="[library] voltage of the seeded patch (mV)")
    ap.add_argument("--seed-patch-fraction", type=float, default=d["seed_patch_fraction"], help="[library] patch: x <= fraction * x_min")
    ap.add_argument("--passive-duration-s", type=float, default=d["passive_duration_s"], help="[library] voltage window (s)")
    ap.add_argument("--passive-sample-s", type=float, default=d["passive_sample_s"], help="[library] passive sampling step (s)")
    ap.add_argument("--v-low-mv", type=float, default=d["v_low_mv"], help="[library] hyperpolarized memory state (mV)")
    ap.add_argument("--v-thr-mv", type=float, default=d["v_thr_mv"], help="[library] threshold (mV)")
    ap.add_argument("--v-high-mv", type=float, default=d["v_high_mv"], help="[library] depolarized memory state (mV)")
    ap.add_argument("--bistable-sample-s", type=float, default=d["bistable_sample_s"], help="[library] bistable sampling step (s)")
    ap.add_argument("--below-start-mv", type=float, default=d["below_start_mv"], help="[library] patch voltage of the below-threshold start")
    ap.add_argument("--above-start-mv", type=float, default=d["above_start_mv"], help="[assumed] patch voltage of the above-threshold start")
    ap.add_argument("--kappa", type=float, default=d["kappa"], help="[assumed] coupling factor of the voltage runs, in units of the library's G")
    ap.add_argument("--pattern-duration-s", type=float, default=d["pattern_duration_s"], help="[assumed] window of the pattern-persistence run")
    ap.add_argument("--h", type=float, default=d["h"], help="[paper] inflection point of the benefit")
    ap.add_argument("--s", type=float, default=d["s"], help="[paper] steepness of the benefit")
    ap.add_argument("--c0", type=float, default=d["c0"], help="[paper] cost of production in the null")
    ap.add_argument("--c-volunteer", type=float, default=d["c_volunteer"], help="[assumed] cost in the volunteer game")
    ap.add_argument("--d-null", type=int, default=d["d_null"], help="[assumed] sharing range of the null (edges)")
    ap.add_argument("--f0", type=float, default=d["f0"], help="[assumed] baseline fitness added to the payoff")
    ap.add_argument("--x0", type=float, default=d["x0"], help="[assumed] initial producer probability")
    ap.add_argument("--generations", type=int, default=d["generations"], help="[paper] generations per spatial run")
    ap.add_argument("--window", type=int, default=d["window"], help="[paper] final generations averaged")
    ap.add_argument("--runs", type=int, default=d["runs"], help="[assumed] runs per spatial scenario")
    ap.add_argument("--wm-group", type=int, default=d["wm_group"], help="[paper] well-mixed group size n")
    ap.add_argument("--wm-group-small", type=int, default=d["wm_group_small"], help="[assumed] second group size of the volunteer check")
    ap.add_argument("--wm-generations", type=int, default=d["wm_generations"], help="[assumed] generations per well-mixed run")
    ap.add_argument("--wm-window", type=int, default=d["wm_window"], help="[assumed] final generations averaged, well mixed")
    ap.add_argument("--wm-runs", type=int, default=d["wm_runs"], help="[paper] runs per well-mixed scenario")
    ap.add_argument("--range-values", type=int, nargs="+", default=list(d["range_values"]), help="[assumed] sharing ranges compared in the volunteer game")
    ap.add_argument("--hcost-fold", type=float, default=d["hcost_fold"], help="[assumed] H-cost fold change F")
    ap.add_argument("--hcost-sigma", type=int, choices=(-1, 1), default=d["hcost_sigma"], help="[assumed] H-cost direction")
    ap.add_argument("--hrange-lambda", type=float, default=d["hrange_lambda"], help="[assumed] H-range junction-to-loss ratio at kappa = 1")
    ap.add_argument("--hrange-theta", type=float, default=d["hrange_theta"], help="[assumed] H-range threshold")
    ap.add_argument("--kappa-values", type=float, nargs="+", default=list(d["kappa_values"]), help="[assumed] coupling sweep of H-range")
    ap.add_argument("--jobs", type=int, default=d["jobs"], help="worker processes for the spatial runs")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR, help="where metrics.csv and run_output.json are written")
    ap.add_argument("--figure", type=Path, default=MEDIA_DIR / f"{SLUG}_comparison.png", help="comparison figure")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    p = {k: getattr(args, k) for k in DEFAULTS}
    p["range_values"], p["kappa_values"] = tuple(p["range_values"]), tuple(p["kappa_values"])
    return full_run(p, args.out_dir, args.figure)


if __name__ == "__main__":
    sys.exit(main())
