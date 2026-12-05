#!/usr/bin/env python3
"""
2015-archetti-igf2-public-goods.py
==================================
The nonlinear public goods game of IGF-II production in pancreatic neuroendocrine tumour cells,
(1) in a well-mixed population and (2) on a Voronoi neighbour graph with a diffusion range.

Source
------
Archetti M, Ferraro DA, Christofori G (2015) Heterogeneity for IGF-II production maintained by
public goods dynamics in neuroendocrine pancreatic cancer. PNAS 112(6):1833-1838,
doi:10.1073/pnas.1414653112, PMC4330744. Delphi claims cancer-game-2015-igf2-public-goods-01..04
(claim-sources/cancer-cell-cooperation/extraction/game.json). The paper has NO reuse licence: it
was read on PubMed Central and is restated here; none of its text or figures is in this
repository. Model document and pre-registration (committed before any figure was read):
delphisci claim-sources/cancer-cell-cooperation/models/archetti-igf2-public-goods/{model.md,prereg.json}.

Two readings are kept apart (model.md):
  A  "the game has these equilibria": a consequence of the definitions; pinned by Lean laws.
  B  "these cells play this game": empirical; compared with values READ OFF the paper's figures
     (no raw data are deposited: datasets/archetti-igf2-public-goods/SOURCES.json).
  C  the spatial simulation: a simulation that runs shows what this program does, nothing more.

What is implemented, and where each piece comes from
----------------------------------------------------
[EQ1] V(j) = 1 / (1 + exp(-s (j/n - h)))                 paper, Materials and Methods "Public Goods Game"
[EQ2] b(j) = (V(j) - V(0)) / (V(n) - V(0))               same; also Archetti (2013) Evol. Appl.
      (CC BY), delphisci inputs/text/game-2013-monolayer-voronoi.txt line 39
[EQ3] W+(x) = sum_j C(n-1,j) x^j (1-x)^(n-1-j) b(j+1) - c ;  W-(x) = sum_j C(n-1,j) x^j (1-x)^(n-1-j) b(j)
      SI "Fitness in Well-Mixed Populations" (binomial sampling of the other n-1 group members)
[EQ4] gain g(x) = sum_j C(n-1,j) x^j (1-x)^(n-1-j) (b(j+1) - b(j));  W+ - W- = g - c
      Archetti (2013) Br. J. Cancer, claims cancer-game-2013-growth-factor-game-02, -03
[EQ5] dx/dt = k x (1-x) (g(x) - c)      MODELLING STATEMENT made here: the 2015 paper does not print
      a dynamical equation; this is the standard two-type replicator form, consistent with the
      rest-point conditions the 2013 paper states in words
[EQ6] finite population of Z cells, i producers: hypergeometric sampling and gradient of selection
      G(i) = (i/Z)((Z-i)/Z) tanh(beta (W+ - W-)/2)       SI, same section
[EQ7] mean fitness  Wbar(x) = x W+(x) + (1-x) W-(x)       drawn in the paper's Fig. 4A, B
[NET] N random points uniform on a unit sphere (longitude uniform, colatitude 2 asin sqrt(u));
      neighbours = Delaunay triangulation = convex hull (scipy.spatial.ConvexHull); the adjacency
      graph of the Voronoi cells                          SI "Network Topology"
[GRP] group of a node = all nodes within d edges, itself included   SI "Diffusion and Group Size"
[UPD] a random node x; a node y among x's neighbours; x takes y's strategy with probability
      (P_y - P_x)/M if P_y > P_x ('stochastic', the pre-registered primary rule), or always if
      P_y > P_x ('imitation')                             SI "Evolution in Spatially Structured Populations"
      'death-birth': x dies, a neighbour reproduces into the site with probability proportional
      to its fitness                                      main text, "Evolutionary Dynamics on Networks"
[LEN] 1,000,000 update rounds, mean over the final 200,000, 10 runs   SI, same section

Lean laws the script tests on its own output (delphisci claim-sources/cancer-cell-cooperation/lean/)
  public-goods-invasion-conditions     PublicGoodsInvasion.lean      invasion_conditions
  public-goods-threshold-coexistence   PublicGoodsCoexistence.lean   threshold_and_coexistence
  public-goods-cost-benefit-ratio      PublicGoodsRatio.lean         ratio_controls_outcome
  public-goods-sharing-range           PublicGoodsSharingRange.lean  sharing_range_lowers_producer_share
  public-goods-growth-peak (NEW, candidate, dry run only)  PublicGoodsGrowthPeak.lean  growth_peaks_at_mixed_frequency

Parameters: label, default, source
----------------------------------
[paper]   h, s, n, c    figure legends only (Fig. 3: h=0.2, s=10, n=30; Fig. 4A: h=0.2, s=30, c=0.2,
                        n=10; Fig. 4B: h=0.1..0.5, s=20, c=0.4, n=10; Fig. 5B: d=3, c=0.02, h=0.5,
                        s=20). NONE was measured; the paper calls no value an estimate.
[paper]   N = 1000, rounds = 1e6, window = 2e5, runs = 10, d in {1,2,3}; Z = 1000, beta = 1 (Fig. S2)
[assumed] k (time scale of EQ5): fitted in the calibration B7, otherwise 1
[assumed] initial non-producer fraction 0.10 (the paper: "a number of nonproducers"; not stated)
[assumed] y is uniform among x's neighbours
[assumed] M = 1 + c (the largest possible payoff difference, payoffs lying in [-c, 1])
[assumed] each node's benefit is normalised with its own group size n_i
[assumed] death-birth fitness = payoff + c (to be non-negative)
[assumed] one "generation" = one update round; a new random graph per run
[assumed] cost grid c in {0.01, 0.02, 0.05, 0.1} for reading C and {0.01,...,0.3} for Fig. 3
          (pre-registered); seeds
Nothing in this file is [measured]. Measured values exist only as figure readings in
datasets/archetti-igf2-public-goods/reference.json (kind "read off figure", with reading errors).

Usage
-----
  python models/2015-archetti-igf2-public-goods.py --self-test
  python models/2015-archetti-igf2-public-goods.py --mode wellmixed --h 0.2 --s 30 --c 0.2 --n 10
  python models/2015-archetti-igf2-public-goods.py --mode spatial --d 3 --c 0.02 --h 0.5 --s 20
  python models/2015-archetti-igf2-public-goods.py --mode compare --result <path/to/result.json>
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial import ConvexHull
from scipy.special import expit
from scipy.stats import hypergeom

SLUG = 'archetti-igf2-public-goods'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'datasets', SLUG)
MEDIA = os.path.join(ROOT, 'docs', 'media')
DEFAULT_SEED = 20151833          # fixed; [assumed]

LAWS = {
    'public-goods-invasion-conditions': 'PublicGoodsInvasion.lean : invasion_conditions',
    'public-goods-threshold-coexistence': 'PublicGoodsCoexistence.lean : threshold_and_coexistence',
    'public-goods-cost-benefit-ratio': 'PublicGoodsRatio.lean : ratio_controls_outcome',
    'public-goods-sharing-range': 'PublicGoodsSharingRange.lean : sharing_range_lowers_producer_share',
    'public-goods-growth-peak': 'PublicGoodsGrowthPeak.lean : growth_peaks_at_mixed_frequency (new, candidate)',
}
REUSED = list(LAWS)[:4]


# =============================================================================================
# 1. The game in a well-mixed population
# =============================================================================================
def benefit(n, h, s, normalised=True):
    """[EQ1], [EQ2]: benefit of j = 0..n producers in a group of n. h is a fraction of n."""
    j = np.arange(n + 1)
    V = expit(s * (j / n - h))                 # = 1 / (1 + exp(-s (j/n - h))), without overflow at large s
    return (V - V[0]) / (V[n] - V[0]) if normalised else V


def volunteer_benefit(n):
    """One producer is enough: b(0) = 0, b(j) = 1 for j >= 1 (the game of law public-goods-sharing-range)."""
    b = np.ones(n + 1)
    b[0] = 0.0
    return b


def weights(m, x):
    """Binomial probabilities that j = 0..m of the m other group members are producers ([EQ3])."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    j = np.arange(m + 1)
    comb = np.array([math.comb(m, int(k)) for k in j], dtype=float)
    return comb * x[:, None] ** j * (1.0 - x[:, None]) ** (m - j)


class Game:
    """A public goods game: benefit table b[0..n], cost c. Group size n = len(b) - 1, m = n - 1 others."""

    def __init__(self, b, c):
        self.b = np.asarray(b, dtype=float)
        self.c = float(c)
        self.n = len(self.b) - 1
        self.m = self.n - 1

    def fitP(self, x):                       # [EQ3] producer: its group holds j others and itself
        return weights(self.m, x) @ self.b[1:] - self.c

    def fitN(self, x):                       # [EQ3] non-producer
        return weights(self.m, x) @ self.b[:-1]

    def gain(self, x):                       # [EQ4]
        return weights(self.m, x) @ np.diff(self.b)

    def adv(self, x):                        # W+ - W-, computed from the two sums (not from gain - c)
        return self.fitP(x) - self.fitN(x)

    def mean(self, x):                       # [EQ7]
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return x * self.fitP(x) + (1.0 - x) * self.fitN(x)


class BrokenGame(Game):
    """A deliberately wrong game used by --self-test: the producer's own contribution is forgotten
    (its benefit is b(j), not b(j+1)). The law tests must reject it."""

    def fitP(self, x):
        return weights(self.m, x) @ self.b[:-1] - self.c


def solve(game, grid=20001):
    """Rest points of [EQ5] and their stability, for any benefit table and cost.

    Interior rest points are the roots of W+(x) = W-(x) in (0, 1): sign changes on a grid, refined by
    Brent's method. A root where the advantage goes from + to - is stable, from - to + unstable.
    x = 0 is stable when the advantage is negative just above 0, x = 1 when it is positive just below 1.
    A root where the advantage touches zero without changing sign is not found (measure-zero case).
    """
    xs = np.linspace(0.0, 1.0, grid)
    a = game.adv(xs)
    f = lambda x: float(game.adv(x)[0])
    interior = []
    for i in range(grid - 1):
        if a[i] * a[i + 1] < 0:
            r = brentq(f, xs[i], xs[i + 1], xtol=1e-14, rtol=1e-14)
            interior.append({'x': float(r), 'kind': 'stable' if a[i] > 0 else 'unstable'})
        elif a[i] == 0 and 0 < i:
            interior.append({'x': float(xs[i]), 'kind': 'degenerate'})
    eps = 1e-7
    g = game.gain(xs)
    k = int(np.argmax(g))
    return {'interior': interior, 'x0_stable': bool(f(eps) < 0), 'x1_stable': bool(f(1 - eps) > 0),
            'max_gain': float(g[k]), 'x_peak_gain': float(xs[k]), 'gain_at_0': float(g[0]), 'gain_at_1': float(g[-1]),
            'grid': xs, 'adv': a}


def describe(game, sol):
    parts = ['x=0 %s' % ('stable' if sol['x0_stable'] else 'unstable')]
    parts += ['x=%.4f %s' % (r['x'], r['kind']) for r in sol['interior']]
    parts.append('x=1 %s' % ('stable' if sol['x1_stable'] else 'unstable'))
    return '; '.join(parts)


def mean_fitness_peak(game, grid=20001):
    xs = np.linspace(0.0, 1.0, grid)
    w = game.mean(xs)
    k = int(np.argmax(w))
    return float(xs[k]), float(w[k]), float(w[0]), float(w[-1])


def replicator(gain_table, x0, cost, k, T, steps=2000):
    """[EQ5] integrated by RK4 from x0 over time T. gain_table = (grid, gain on grid); cost may be an
    array (one cost per starting point). Linear interpolation of the gain on a 4001-point grid."""
    gx, gg = gain_table
    x = np.array(x0, dtype=float)
    dt = T / steps
    f = lambda y: k * y * (1.0 - y) * (np.interp(y, gx, gg) - cost)
    for _ in range(steps):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = np.clip(x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0, 0.0, 1.0)
    return x


def gain_table(b, pts=4001):
    xs = np.linspace(0.0, 1.0, pts)
    return xs, Game(b, 0.0).gain(xs)


def gradient_finite(b, c, Z, beta):
    """[EQ6] gradient of selection G(i), i = 0..Z producers among Z cells (hypergeometric sampling)."""
    b = np.asarray(b, dtype=float)
    m = len(b) - 2
    j = np.arange(m + 1)
    G = np.zeros(Z + 1)
    for i in range(1, Z):
        wp = hypergeom.pmf(j, Z - 1, i - 1, m)      # a producer sees i-1 producers among the Z-1 others
        wn = hypergeom.pmf(j, Z - 1, i, m)          # a non-producer sees i
        d = wp @ b[1:] - c - wn @ b[:-1]
        G[i] = (i / Z) * ((Z - i) / Z) * math.tanh(beta * d / 2.0)
    return G


# =============================================================================================
# 2. Tests of the Lean-pinned rules on the solver's own output
# =============================================================================================
def law_tests_one(b, c, make=Game):
    """Tests of invasion, threshold-coexistence, ratio (single-game parts) and growth-peak on one game.
    Returns a list of (law_id, test name, passed). A test whose hypothesis does not hold is not listed."""
    G = make(b, c)
    sol = solve(G)
    xs, a = sol['grid'], sol['adv']
    db = np.diff(G.b)
    out = []
    # --- public-goods-invasion-conditions -------------------------------------------------------
    L = 'public-goods-invasion-conditions'
    d0, d1 = db[0] - c, db[-1] - c
    out.append((L, 'advantage at x=0 equals b(1)-b(0)-c', abs(float(G.adv(0.0)[0]) - d0) < 1e-12))
    out.append((L, 'advantage at x=1 equals b(n)-b(n-1)-c', abs(float(G.adv(1.0)[0]) - d1) < 1e-12))
    out.append((L, 'x=0 is stable in the solver iff b(1)-b(0) < c', sol['x0_stable'] == bool(d0 < 0)))
    out.append((L, 'x=1 is stable in the solver iff b(n)-b(n-1) > c', sol['x1_stable'] == bool(d1 > 0)))
    if np.all(db < c):
        out.append((L, 'every increment below c: non-producers fitter at every x, no interior rest point',
                    bool(np.all(a < 0)) and not sol['interior']))
    if np.all(db > c):
        out.append((L, 'every increment above c: producers fitter at every x, no interior rest point',
                    bool(np.all(a > 0)) and not sol['interior']))
    # --- public-goods-threshold-coexistence -----------------------------------------------------
    L = 'public-goods-threshold-coexistence'
    if d0 < 0 and d1 < 0 and sol['max_gain'] > c:           # the named hypothesis ThresholdGood
        it = sol['interior']
        ok_two = len(it) >= 2 and it[0]['kind'] == 'unstable' and it[-1]['kind'] == 'stable'
        out.append((L, 'a threshold x_u and a mixed rest point x_s exist with 0 < x_u < x_s < 1', bool(ok_two and 0 < it[0]['x'] < it[-1]['x'] < 1)))
        if ok_two:
            xu, xs_ = it[0]['x'], it[-1]['x']
            out.append((L, 'equal fitness at x_u and at x_s', abs(float(G.adv(xu)[0])) < 1e-9 and abs(float(G.adv(xs_)[0])) < 1e-9))
            out.append((L, 'non-producers fitter at every grid point below x_u', bool(np.all(a[xs < xu - 1e-9] < 0))))
            out.append((L, 'non-producers fitter at every grid point above x_s', bool(np.all(a[xs > xs_ + 1e-9] < 0))))
            out.append((L, 'producers fitter somewhere between x_u and x_s', bool(np.any(a[(xs > xu) & (xs < xs_)] > 0))))
    # --- public-goods-cost-benefit-ratio (parts about one game) ---------------------------------
    L = 'public-goods-cost-benefit-ratio'
    ok = True
    for scale in (0.5, 2.0, 7.3):                            # benefit scaled by a, cost set to a*c: ratio unchanged
        G2 = make(scale * G.b, scale * c)
        s2 = solve(G2)
        ok &= bool(np.max(np.abs(s2['adv'] - scale * (G.gain(xs) - c))) < 1e-10 * max(1.0, scale))
        ok &= len(s2['interior']) == len(sol['interior']) and all(
            abs(p['x'] - q['x']) < 1e-8 and p['kind'] == q['kind'] for p, q in zip(s2['interior'], sol['interior']))
    out.append((L, 'advantage = a (gain - k/a): scaling benefit and cost together leaves every rest point where it was', ok))
    if c > sol['max_gain']:
        out.append((L, 'ratio above the largest gain: non-producers fitter everywhere', bool(np.all(a < 0)) and not sol['interior']))
    if db[-1] < c < sol['max_gain']:
        st = [r for r in sol['interior'] if r['kind'] == 'stable' and r['x'] > sol['x_peak_gain']]
        out.append((L, 'ratio between the last increment and the largest gain: a rest point above the peak of the gain, non-producers fitter beyond it',
                    bool(st) and bool(np.all(a[xs > st[-1]['x'] + 1e-9] < 0))))
    # --- public-goods-growth-peak (new) ---------------------------------------------------------
    L = 'public-goods-growth-peak'
    n = G.n
    out.append((L, 'mean fitness at x=1 is b(n)-c and at x=0 is b(0)', abs(float(G.mean(1.0)[0]) - (G.b[-1] - c)) < 1e-12 and abs(float(G.mean(0.0)[0]) - G.b[0]) < 1e-12))
    if n * db[-1] < c < G.b[-1] - G.b[0]:                    # the named hypothesis CostlySaturatingGood
        w = G.mean(xs)
        k = int(np.argmax(w))
        out.append((L, 'mean fitness is highest at a frequency strictly between 0 and 1 and exceeds both pure populations',
                    bool(0 < k < len(xs) - 1 and w[k] > w[0] and w[k] > w[-1])))
    return out, sol


def law_tests_ratio_pairs(b, costs, make=Game):
    """public-goods-cost-benefit-ratio, last clause: at a higher ratio every interior rest point lies
    strictly inside the band where producers could win at a lower ratio."""
    L = 'public-goods-cost-benefit-ratio'
    sols = {c: solve(make(b, c)) for c in costs}
    out = []
    for lo in costs:
        for hi in costs:
            if not lo < hi or not sols[hi]['interior']:
                continue
            s = sols[lo]
            xu = s['interior'][0]['x'] if s['x0_stable'] and s['interior'] and s['interior'][0]['kind'] == 'unstable' else None
            xs_ = s['interior'][-1]['x'] if (not s['x1_stable']) and s['interior'] and s['interior'][-1]['kind'] == 'stable' else None
            if xu is None and xs_ is None:
                continue
            ok = all((xu is None or r['x'] > xu) and (xs_ is None or r['x'] < xs_) for r in sols[hi]['interior'])
            out.append((L, 'rest points at c=%g lie strictly inside the band at c=%g' % (hi, lo), bool(ok)))
    return out


def law_tests_sharing(costs, sizes, make=Game):
    """public-goods-sharing-range: in the one-producer-suffices game the mixed rest point is
    1 - c^(1/m) and falls as the group grows."""
    L = 'public-goods-sharing-range'
    out, table = [], {}
    for c in costs:
        prev = None
        for n in sizes:
            sol = solve(make(volunteer_benefit(n), c))
            st = [r['x'] for r in sol['interior'] if r['kind'] == 'stable']
            x = st[0] if len(st) == 1 else float('nan')
            table[(c, n)] = x
            out.append((L, 'c=%g, n=%d: mixed rest point equals 1 - c^(1/(n-1))' % (c, n), bool(abs(x - (1 - c ** (1.0 / (n - 1)))) < 1e-9)))
            if prev is not None:
                out.append((L, 'c=%g: the rest point at n=%d is below that at n=%d' % (c, n, prev[0]), bool(x < prev[1])))
            prev = (n, x)
    return out, table


def tally(tests):
    t = {}
    for law, name, ok in tests:
        d = t.setdefault(law, {'passed': 0, 'tests': 0, 'failed': []})
        d['tests'] += 1
        d['passed'] += int(bool(ok))
        if not ok:
            d['failed'].append(name)
    return t


# =============================================================================================
# 3. The game on a Voronoi neighbour graph
# =============================================================================================
def sphere_graph(N, rng):
    """[NET] N points uniform on the unit sphere; neighbours from the convex hull (= spherical
    Delaunay triangulation, the adjacency of the Voronoi cells). Mean degree is 6 - 12/N exactly."""
    theta = rng.uniform(0.0, 2.0 * np.pi, N)
    phi = 2.0 * np.arcsin(np.sqrt(rng.uniform(0.0, 1.0, N)))
    pts = np.c_[np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    nb = [set() for _ in range(N)]
    for a, b, c in ConvexHull(pts).simplices:
        nb[a].update((int(b), int(c)))
        nb[b].update((int(a), int(c)))
        nb[c].update((int(a), int(b)))
    return pts, [sorted(s) for s in nb]


def groups_within(nbrs, d):
    """[GRP] for each node, the nodes within d edges, the node itself included."""
    out = []
    for i in range(len(nbrs)):
        seen = {i}
        frontier = [i]
        for _ in range(d):
            nxt = []
            for u in frontier:
                for v in nbrs[u]:
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        out.append(sorted(seen))
    return out


def simulate(task):
    """One run of the spatial game. task: dict(h, s, c, d, rule, N, rounds, window, init_nonproducers, seed, M).

    Returns the mean producer fraction over the final `window` update rounds, the time series sampled
    once per N rounds (one "division per cell"), and bookkeeping checks. [UPD], [LEN].
    """
    h, s, c, d, rule = task['h'], task['s'], task['c'], task['d'], task['rule']
    N, rounds, window = task['N'], task['rounds'], task['window']
    assert rounds % N == 0 and window % N == 0 and window <= rounds, 'rounds and window must be multiples of N'
    rng = np.random.default_rng(task['seed'])
    _, nbrs = sphere_graph(N, rng)
    grp = groups_within(nbrs, d)
    sizes = [len(g) for g in grp]
    tables = {n: benefit(n, h, s).tolist() for n in set(sizes)}     # [assumed] each node uses its own group size
    B = [tables[n] for n in sizes]
    S = [1] * N                                                      # 1 = producer (+/+), 0 = non-producer (-/-)
    k0 = int(round(task['init_nonproducers'] * N))
    for i in rng.choice(N, size=k0, replace=False).tolist():
        S[i] = 0
    tot = [sum(S[k] for k in g) for g in grp]                       # producers in each node's group, itself included
    nprod = N - k0
    M = (1.0 + c) if task.get('M') is None else task['M']           # [assumed] largest possible payoff difference
    gens, wstart = rounds // N, (rounds - window) // N
    series = [nprod / N]
    acc = 0
    for g in range(gens):
        xs = rng.integers(0, N, size=N).tolist()
        un = rng.random(N).tolist()
        ua = rng.random(N).tolist()
        inwin = g >= wstart
        if rule in ('stochastic', 'imitation'):
            imit = rule == 'imitation'
            for q in range(N):
                x = xs[q]
                nb = nbrs[x]
                y = nb[int(un[q] * len(nb))]                        # [assumed] uniform among the neighbours
                sx = S[x]
                sy = S[y]
                if sx != sy:
                    px = B[x][tot[x]] - (c if sx else 0.0)          # payoff: b(j+1) - c or b(j); tot counts the node itself
                    py = B[y][tot[y]] - (c if sy else 0.0)
                    if py > px and (imit or ua[q] * M < py - px):
                        S[x] = sy
                        dl = sy - sx
                        nprod += dl
                        for k in grp[x]:
                            tot[k] += dl
                if inwin:
                    acc += nprod
        elif rule == 'death-birth':
            for q in range(N):
                x = xs[q]
                nb = nbrs[x]
                w = [B[y][tot[y]] - (c if S[y] else 0.0) + c for y in nb]   # [assumed] fitness = payoff + c >= 0
                r = un[q] * sum(w)
                run = 0.0
                y = nb[-1]
                for yy, wy in zip(nb, w):
                    run += wy
                    if r < run:
                        y = yy
                        break
                sx = S[x]
                sy = S[y]
                if sx != sy:
                    S[x] = sy
                    dl = sy - sx
                    nprod += dl
                    for k in grp[x]:
                        tot[k] += dl
                if inwin:
                    acc += nprod
        else:
            raise ValueError('unknown rule ' + rule)
        series.append(nprod / N)
    consistent = (nprod == sum(S)) and all(tot[i] == sum(S[k] for k in grp[i]) for i in range(N))
    return {'task': {k: task[k] for k in ('h', 's', 'c', 'd', 'rule', 'N', 'rounds', 'window', 'init_nonproducers', 'seed')},
            'mean_window': acc / (window * N), 'final': nprod / N, 'series': series[::max(1, gens // 200)],
            'series_every_rounds': N * max(1, gens // 200),
            'n_edges': sum(len(v) for v in nbrs) // 2, 'mean_degree': sum(len(v) for v in nbrs) / N,
            'mean_group_size': sum(sizes) / N, 'bookkeeping_consistent': bool(consistent)}


def run_tasks(tasks, jobs):
    if jobs <= 1 or len(tasks) < 2:
        return [simulate(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(jobs) as pool:
        return pool.map(simulate, tasks, chunksize=1)


# =============================================================================================
# 4. Reference data (figure readings), with a checksum
# =============================================================================================
def sha256(path):
    hh = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            hh.update(chunk)
    return hh.hexdigest()


class ChangedFile(Exception):
    pass


def verify(path, want):
    got = sha256(path)
    if got != want:
        raise ChangedFile('REFUSED: %s has SHA-256 %s; SOURCES.json records %s' % (path, got, want))
    return got


def load_reference():
    with open(os.path.join(DATA, 'SOURCES.json')) as f:
        src = json.load(f)
    want = [b for b in src['built_files'] if b['name'] == 'reference.json'][0]['sha256']
    path = os.path.join(DATA, 'reference.json')
    verify(path, want)
    with open(path) as f:
        return json.load(f), want


# =============================================================================================
# 5. Comparison with the paper (pre-registered criteria A1-A3, B1-B7, C1-C4)
# =============================================================================================
FIG3_COSTS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]         # [assumed] grid, pre-registered
C_COSTS = [0.01, 0.02, 0.05, 0.1]                            # [assumed] grid, pre-registered
C_RANGES = [1, 2, 3]


def analysis_A(ref, rows):
    R = ref['readings']
    out = {}
    tests = []
    sets = [('Fig. 3 legend', 0.2, 10, 30, c) for c in FIG3_COSTS] + [('Fig. 4A legend', 0.2, 30, 10, 0.2)] + \
           [('Fig. 4B legend', hh, 20, 10, 0.4) for hh in (0.1, 0.2, 0.3, 0.4, 0.5)]
    table = []
    for label, h, s, n, c in sets:
        t, sol = law_tests_one(benefit(n, h, s), c)
        tests += t
        G = Game(benefit(n, h, s), c)
        xm, wm, w0, w1 = mean_fitness_peak(G)
        table.append({'set': label, 'h': h, 's': s, 'n': n, 'c': c, 'rest_points': describe(G, sol),
                      'interior': sol['interior'], 'x0_stable': sol['x0_stable'], 'x1_stable': sol['x1_stable'],
                      'gain_at_0': sol['gain_at_0'], 'gain_at_1': sol['gain_at_1'], 'max_gain': sol['max_gain'], 'x_peak_gain': sol['x_peak_gain'],
                      'mean_fitness_peak_x': xm, 'mean_fitness_peak': wm, 'mean_fitness_at_0': w0, 'mean_fitness_at_1': w1,
                      'n_last_increment': n * float(np.diff(G.b)[-1])})
    tests += law_tests_ratio_pairs(benefit(30, 0.2, 10), FIG3_COSTS)
    # sharing range: the paper's group sizes (10, 30) and the mean group sizes of the graph for d = 1, 2, 3 (7, 19, 37)
    sh, sh_table = law_tests_sharing([0.01, 0.02, 0.05, 0.1, 0.2, 0.4], [7, 10, 19, 30, 37])
    tests += sh
    tl = tally(tests)
    reused_ok = all(tl[L]['passed'] == tl[L]['tests'] for L in REUSED)
    out['A1'] = {'outcome': 'pass' if reused_ok else 'fail',
                 'law_tests': {L: '%d/%d' % (tl[L]['passed'], tl[L]['tests']) for L in LAWS if L in tl},
                 'failed': {L: tl[L]['failed'] for L in tl if tl[L]['failed']},
                 'note': 'tests whose named hypothesis does not hold at a parameter set are not counted; the new law public-goods-growth-peak is reported and does not enter A1'}
    for L in REUSED:
        rows.append(['A1', 'law tests passed: ' + L, tl[L]['tests'], tl[L]['passed'], tl[L]['passed'] - tl[L]['tests'], 'tests', 'computed', LAWS[L]])
    # the logistic game's rest point against group size at fixed h, s, c (reported; not a law, not a criterion)
    logistic = {}
    for c in (0.01, 0.02, 0.05):
        for n in (7, 10, 19, 30, 37):
            st = [r['x'] for r in solve(Game(benefit(n, 0.5, 20), c))['interior'] if r['kind'] == 'stable']
            logistic['c=%g,n=%d' % (c, n)] = st[-1] if st else None
    out['sharing_range_reported'] = {'volunteer_rest_points': {'c=%g,n=%d' % k: v for k, v in sh_table.items()},
                                     'logistic_h0.5_s20_stable_rest_point': logistic,
                                     'note': 'the logistic rows are reported only: the law is proved for the one-producer-suffices game'}
    # A2: rest points at the Fig. 4A legend against the positions read off Fig. 4A
    f4 = [t for t in table if t['set'] == 'Fig. 4A legend'][0]
    read = R['fig_4a']['rest_points']
    it = f4['interior']
    kinds_ok = len(it) == 2 and it[0]['kind'] == 'unstable' and it[1]['kind'] == 'stable'
    res = [it[k]['x'] - read[k]['x'] for k in range(2)] if kinds_ok else [None, None]
    out['A2'] = {'outcome': 'pass' if kinds_ok and all(abs(r) <= 0.03 for r in res) else 'fail',
                 'computed': it, 'read': [{'kind': r['kind'], 'x': r['x']} for r in read], 'residuals': res, 'tolerance': 0.03,
                 'reading_error_x': R['fig_4a']['reading_error_x']}
    if kinds_ok:
        rows.append(['A2', 'unstable rest point at h=0.2, s=30, c=0.2, n=10', read[0]['x'], it[0]['x'], res[0], 'fraction', 'model drawing, read off Fig. 4A', 'tolerance 0.03'])
        rows.append(['A2', 'stable rest point at h=0.2, s=30, c=0.2, n=10', read[1]['x'], it[1]['x'], res[1], 'fraction', 'model drawing, read off Fig. 4A', 'tolerance 0.03'])
    # A3: mean-fitness peak
    pk = R['fig_4a']['mean_fitness_peak']
    xm = f4['mean_fitness_peak_x']
    interior = 0 < xm < 1
    r3 = xm - pk['x_plateau_centre']
    out['A3'] = {'outcome': 'pass' if interior and abs(r3) <= 0.05 else 'fail', 'computed_peak_x': xm, 'read_peak_x': pk['x_plateau_centre'],
                 'residual': r3, 'tolerance': 0.05, 'read_plateau': pk['plateau_x_range_within_1px_of_top'], 'read_highest_pixel_x': pk['x_highest_pixel'],
                 'residual_against_highest_pixel': xm - pk['x_highest_pixel'],
                 'note': 'the drawn curve is flat at its top (within 1 px over the plateau); the read peak is the plateau centre, fixed before the model peak was computed'}
    rows.append(['A3', 'frequency of the mean-fitness peak at h=0.2, s=30, c=0.2, n=10', pk['x_plateau_centre'], xm, r3, 'fraction', 'model drawing, read off Fig. 4A', 'tolerance 0.05; plateau half-width %.3f' % pk['half_width']])
    # not pre-registered: Fig. 3B curve against the legend's parameters
    cur = R['fig_3b']['curve']
    xr = np.array([p['x'] for p in cur])
    yr = np.array([p['gain'] for p in cur])
    rm = lambda n, s: float(np.sqrt(np.mean((Game(benefit(n, 0.2, s), 0).gain(xr) - yr) ** 2)))
    best = min(((rm(n, s), n, s) for n in range(3, 41) for s in range(4, 61)), key=lambda t: t[0])
    circ = {}
    for c in (0.05, 0.2, 0.4):
        circ['c=%g' % c] = {'legend h=0.2,s=10,n=30': describe(None, solve(Game(benefit(30, 0.2, 10), c))),
                            'h=0.2,s=30,n=10': describe(None, solve(Game(benefit(10, 0.2, 30), c)))}
    out['fig3_legend_check'] = {
        'pre_registered': False,
        'rmse_curve_legend_s10_n30': rm(30, 10), 'rmse_curve_s30_n10': rm(10, 30),
        'best_on_grid': {'rmse': best[0], 'n': best[1], 's': best[2], 'grid': 'n = 3..40, s = 4..60, h = 0.2'},
        'reading_error_gain': R['fig_3b']['reading_error_gain'], 'curve_points': len(cur),
        'max_gain_legend': float(solve(Game(benefit(30, 0.2, 10), 0))['max_gain']), 'max_gain_read': float(yr.max()),
        'circles_read': R['fig_3b']['circles'], 'rest_points_computed': circ,
        'finding': "The gain curve drawn in Fig. 3B is not the curve of the parameters in the Fig. 3 legend (h = 0.2, s = 10, n = 30): the legend's curve peaks at %.3f, the drawn one at %.3f. The drawn curve is close to the curve for s = 30, n = 10 (the values of the Fig. 4A legend), as if s and n were exchanged in the Fig. 3 legend. This is a reading of a drawing, not a statement about the authors' code." % (float(solve(Game(benefit(30, 0.2, 10), 0))['max_gain']), float(yr.max()))}
    rows.append(['extra (not pre-registered)', 'RMSE of the gain curve of Fig. 3B against h=0.2, s=10, n=30 (legend)', 0, rm(30, 10), rm(30, 10), 'benefit units', 'model drawing, read off Fig. 3B', 'reading error %.3f' % R['fig_3b']['reading_error_gain']])
    rows.append(['extra (not pre-registered)', 'RMSE of the gain curve of Fig. 3B against h=0.2, s=30, n=10', 0, rm(10, 30), rm(10, 30), 'benefit units', 'model drawing, read off Fig. 3B', ''])
    out['parameter_sets'] = table
    out['new_law'] = {'law': 'public-goods-growth-peak', 'tests': '%d/%d' % (tl['public-goods-growth-peak']['passed'], tl['public-goods-growth-peak']['tests']),
                      'hypothesis_holds_at': [t['set'] + ' c=%g h=%g' % (t['c'], t['h']) for t in table if t['n_last_increment'] < t['c'] < 1.0]}
    return out, tl


def sign_table(ref):
    c3 = ref['readings']['fig_3c']
    e = c3['reading_error']
    tab = {}
    for cnd in c3['conditions']:
        lo, hi = cnd['q25'] - cnd['initial'] - e, cnd['q75'] - cnd['initial'] + e
        sign = '+' if lo > 0 else ('-' if hi < 0 else '0')
        tab.setdefault(cnd['medium_pct_fbs'], []).append({'initial': cnd['initial'], 'change': cnd['final'] - cnd['initial'], 'lo': lo, 'hi': hi, 'sign': sign})
    for m in tab:
        tab[m].sort(key=lambda r: r['initial'])
    return tab, e


def hill(C, G0, Gmax, logK, k):
    return G0 + Gmax * C ** k / ((10.0 ** logK) ** k + C ** k)


def fit_hill(C, y, sig, starts):
    best = None
    for st in starts:
        try:
            r = least_squares(lambda p: (hill(C, *p) - y) / sig, st, bounds=([0, 0, -4, 0.05], [40, 80, 4, 20]))
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def analysis_B(ref, rows, seed, n_boot=2000):
    R = ref['readings']
    out = {}
    tab, e3 = sign_table(ref)
    sera = [str(k) for k in range(1, 11)]
    # ---- B1 ----
    b1 = {}
    bad = []
    for m in sera:
        seq = [r['sign'] for r in tab[m] if r['sign'] != '0']
        comp = [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]
        changes = len(comp) - 1
        b1[m] = {'signs_by_increasing_initial_frequency': ''.join(r['sign'] for r in tab[m]), 'clearly_signed': len(seq), 'sign_changes': changes}
        if changes > 2 or comp[:3] == ['+', '-', '+']:
            bad.append(m)
    enough = [m for m in sera if b1[m]['clearly_signed'] >= 3]
    out['B1'] = {'outcome': 'fail' if bad else ('pass' if enough else 'inconclusive'), 'by_serum_pct_fbs': b1, 'violating_serum_levels': bad,
                 'serum_levels_with_3_or_more_clear_signs': len(enough), 'serum_levels': len(sera), 'reading_error': e3,
                 'serum_levels_with_both_a_clear_rise_and_a_clear_fall': sum(1 for m in sera if b1[m]['sign_changes'] >= 1),
                 'note': 'the criterion as registered rules out +,-,+ and more than two changes; it does not require the -,+,- pattern of the game to be seen. '
                         'The count above says at how many serum levels a clear rise and a clear fall are both read.',
                 'with_added_igf2_100_ng_per_ml_at_5pct': ''.join(r['sign'] for r in tab['5+IGF-II'])}
    rows.append(['B1', 'serum levels with a +,-,+ pattern or more than two sign changes (Fig. 3C)', 0, len(bad), len(bad), 'serum levels of %d' % len(sera), 'read off figure', 'model: at most two changes, pattern -,+,-'])
    # ---- B2 ----
    viol, supp = [], []
    spread = max(max(tab[m][i]['initial'] for m in sera) - min(tab[m][i]['initial'] for m in sera) for i in range(11))
    for i in range(11):
        for a in range(10):
            for b in range(a + 1, 10):
                lo_s, hi_s = tab[sera[a]][i]['sign'], tab[sera[b]][i]['sign']
                if hi_s == '+' and lo_s == '-':
                    viol.append({'initial': tab[sera[a]][i]['initial'], 'lower_serum': sera[a], 'higher_serum': sera[b]})
                if lo_s == '+' and hi_s == '-':
                    supp.append((i, sera[a], sera[b]))
    out['B2'] = {'outcome': 'fail' if viol else ('pass' if supp else 'inconclusive'), 'violations': viol, 'n_violating_pairs': len(viol),
                 'n_supporting_pairs': len(supp), 'pairs_examined': 11 * 45, 'initial_frequencies_with_support': sorted({tab['1'][i]['initial'] for i, _, _ in supp}),
                 'largest_spread_of_matched_initial_frequencies': spread,
                 'positive_band_by_serum': {m: [r['initial'] for r in tab[m] if r['sign'] == '+'] for m in sera}}
    rows.append(['B2', 'pairs (frequency, lower serum, higher serum) clearly + at the higher and clearly - at the lower serum', 0, len(viol), len(viol), 'pairs of %d' % (11 * 45), 'read off figure', 'supporting pairs: %d' % len(supp)])
    for m in sera:
        band = [r['initial'] for r in tab[m] if r['sign'] == '+']
        rows.append(['B2', 'initial frequencies at which +/+ clearly increases, %s %% FBS' % m, '', len(band), '', 'of 11', 'read off figure', ('%.3f to %.3f' % (band[0], band[-1])) if band else 'none'])
    # ---- B3 ----
    f2 = R['fig_2']
    e2 = f2['reading_error']
    b3 = {}
    for p in f2['panels']:
        runs_ = p['end_runs_at_col'][str(p['primary_end_col'])]
        surv = [r for r in runs_ if r['value'] >= 0.05]
        low = [r for r in runs_ if r['value'] < 0.05]
        starts = {s['seeding_group']: s['value'] for s in p['starts']}
        if len(surv) < 2:
            b3[p['pct_fbs']] = {'evaluable': False, 'reason': 'fewer than two runs end at or above 0.05', 'ends': [r['value'] for r in runs_]}
            continue
        emax, emin = max(r['value'] for r in surv), min(r['value'] for r in surv)
        low_groups = {r['seeding_group_by_hue'] for r in low}
        # a line that started at the highest seeding ratio and did not end below 0.05 ended at or below the highest run
        top_survives = 'green' not in low_groups
        lower = top_survives and (starts['green'] - emax > e2)
        # a run whose colour assigns it to a seeding ratio and that lies above that ratio's start
        risers = [{'group': r['seeding_group_by_hue'], 'start': starts[r['seeding_group_by_hue']], 'end': r['value']} for r in surv
                  if r['seeding_group_by_hue'] and r['value'] - starts[r['seeding_group_by_hue']] > e2]
        fallers = [{'group': r['seeding_group_by_hue'], 'start': starts[r['seeding_group_by_hue']], 'end': r['value']} for r in surv
                   if r['seeding_group_by_hue'] and starts[r['seeding_group_by_hue']] - r['value'] > e2]
        higher = bool(risers)
        surv_groups = {r['seeding_group_by_hue'] for r in surv if r['seeding_group_by_hue']} | ({'green'} if top_survives else set())
        s_vals = [starts[g] for g in surv_groups]
        irange = max(s_vals) - min(s_vals) if len(s_vals) >= 2 else float('nan')
        frange = emax - emin
        ratio = frange / irange if irange > 0 else float('nan')
        ok = lower and higher and ratio <= 0.5 and emax < 0.95
        b3[p['pct_fbs']] = {'evaluable': True, 'starts': starts, 'surviving_end_max': emax, 'surviving_end_min': emin,
                            'runs_ending_below_0.05': [{'value': r['value'], 'group_by_hue': r['seeding_group_by_hue']} for r in low],
                            'some_end_lower_than_started': bool(lower), 'some_end_higher_than_started': higher,
                            'risers_by_hue': risers, 'fallers_by_hue': fallers,
                            'initial_range': irange, 'final_range': frange, 'ratio': ratio,
                            'ratio_interval_from_reading_error': [max(0.0, (frange - 2 * e2)) / (irange + 2 * e2), (frange + 2 * e2) / (irange - 2 * e2)] if irange > 2 * e2 else None,
                            'all_finals_between_0.05_and_0.95': bool(emax < 0.95), 'meets_all': bool(ok),
                            'end_runs_resolved': len(runs_), 'end_runs_assigned_to_a_seeding_ratio_by_hue': sum(1 for r in runs_ if r['seeding_group_by_hue'])}
    evaluable = [k for k in b3 if b3[k]['evaluable']]
    passing = [k for k in evaluable if b3[k]['meets_all']]
    on_runs = 'pass' if passing else ('fail' if evaluable else 'inconclusive')
    n_runs = sum(b3[k]['end_runs_resolved'] for k in evaluable)
    n_assigned = sum(b3[k]['end_runs_assigned_to_a_seeding_ratio_by_hue'] for k in evaluable)
    told_apart = bool(evaluable) and n_assigned == n_runs      # every resolved end belongs to a known seeding ratio
    out['B3'] = {'outcome': on_runs if told_apart else 'inconclusive', 'evaluated_on_end_runs_only': on_runs,
                 'individual_trajectories_told_apart': told_apart, 'end_runs_resolved': n_runs, 'end_runs_assigned_to_a_seeding_ratio_by_hue': n_assigned,
                 'by_serum_pct_fbs': b3, 'serum_levels_meeting_all': passing, 'reading_error': e2,
                 'note': "prereg.json inconclusive_if B3: 'Individual trajectories cannot be told apart in the figure'. That clause is met: lines that touch at the right-hand edge are one run of pixels, "
                         "and only some runs have a colour saturated enough to assign them to a seeding ratio. The outcome is therefore inconclusive. 'evaluated_on_end_runs_only' is what the three "
                         'conditions give on the quantities that can be read (highest and lowest surviving end, hue of a run); where it says pass, the ratio of ranges at that serum level should be '
                         'read with its interval from the reading error.'}
    for k in evaluable:
        rows.append(['B3', 'final range / initial range of surviving trajectories, %s %% FBS (Fig. 2)' % k, 0.5, b3[k]['ratio'], b3[k]['ratio'] - 0.5, 'ratio (threshold: at most 0.5)', 'read off figure',
                     'ends %.3f to %.3f; lower: %s; higher: %s' % (b3[k]['surviving_end_min'], b3[k]['surviving_end_max'], b3[k]['some_end_lower_than_started'], b3[k]['some_end_higher_than_started'])])
    # ---- B4 ----
    s1 = R['fig_s1']
    C = np.array([p['igf2_ng_per_ml'] for p in s1['points']])
    y = np.array([p['growth_rate'] for p in s1['points']])
    sd = np.array([(p['sd_upper'] + p['sd_lower']) / 2 for p in s1['points']])
    sig = np.sqrt(sd ** 2 + s1['reading_error'] ** 2)
    starts = [[y.min(), y.max() - y.min(), lk, k] for lk in (-1.0, 0.0, 1.0) for k in (0.3, 0.6, 1.0, 2.0, 4.0)]
    best = fit_hill(C, y, sig, starts)
    rng = np.random.default_rng(seed + 4)
    ks = []
    for _ in range(n_boot):
        yb = y + rng.normal(0.0, sig)
        r = fit_hill(C, yb, sig, [best.x, [yb.min(), max(yb.max() - yb.min(), 1e-3), 0.0, 2.0], [yb.min(), max(yb.max() - yb.min(), 1e-3), 1.0, 0.5]])
        ks.append(r.x[3])
    ks = np.array(ks)
    lo, med, hi = [float(v) for v in np.percentile(ks, [2.5, 50, 97.5])]
    kbest = float(best.x[3])
    if len(C) < 5:
        o4 = 'inconclusive'
    elif lo > 1:
        o4 = 'pass'
    elif hi <= 1 or kbest <= 1:
        o4 = 'fail'
    else:
        o4 = 'inconclusive'
    out['B4'] = {'outcome': o4, 'hill_exponent_best_fit': kbest, 'bootstrap_percentiles_2.5_50_97.5': [lo, med, hi], 'n_bootstrap': n_boot,
                 'fraction_of_resamples_with_k_above_1': float(np.mean(ks > 1)),
                 'fail_clause_met': bool(len(C) >= 5 and (hi <= 1 or kbest <= 1)), 'inconclusive_clause_met': bool(len(C) < 5 or (lo <= 1 < hi)),
                 'clauses_note': "prereg.json has two clauses that can hold together: fail if 'the best-fit k is at or below 1', inconclusive if 'the bootstrap interval of k contains 1'. "
                                 'It does not say which wins. Where both hold the script reports fail, the less favourable to the hypothesis; the status of reading B under the other choice is in status_sensitivity.',
                 'fit': {'G0': float(best.x[0]), 'Gmax': float(best.x[1]), 'K_ng_per_ml': float(10 ** best.x[2]), 'k': kbest,
                         'weighted_rss': float(2 * best.cost), 'points': len(C), 'parameters': 4},
                 'concentrations_ng_per_ml': C.tolist(), 'growth_read': y.tolist(), 'sigma_used': sig.tolist(),
                 'note': 'the paper plots these points against a logarithmic concentration axis; any Hill curve is S-shaped there. The criterion asks whether growth is sigmoid in the concentration itself (k > 1), which is what a sigmoid benefit of the number of producers needs if concentration is proportional to the producer fraction. The drawn SD is used as the uncertainty of each mean because n is not stated.'}
    rows.append(['B4', 'Hill exponent of -/- growth against IGF-II concentration (Fig. S1)', 1.0, kbest, kbest - 1.0, 'dimensionless (threshold: above 1)', 'fit to values read off figure',
                 'bootstrap 2.5-97.5 %%: %.2f to %.2f' % (lo, hi)])
    # ---- B5 ----
    f1 = R['fig_1a']
    e1 = f1['reading_error']
    val = lambda conc, ct: [p for p in f1['points'] if p['igf2_ng_per_ml'] == conc and p['cell_type'] == ct][0]
    cen = lambda p: p['median_line'] if p['median_line'] is not None else p['dot']
    d0 = cen(val(0, '+/+')) - cen(val(0, '-/-'))
    d50 = cen(val(50, '-/-')) - cen(val(50, '+/+'))
    if d0 > e1 and d50 > e1:
        o5 = 'pass'
    elif d0 < -e1 or d50 < -e1:
        o5 = 'fail'
    else:
        o5 = 'inconclusive'
    out['B5'] = {'outcome': o5, 'pp_minus_mm_at_0_igf2': d0, 'mm_minus_pp_at_50_ng_per_ml': d50, 'reading_error': e1,
                 'medians': {'%s at %d ng/mL' % (p['cell_type'], p['igf2_ng_per_ml']): cen(p) for p in f1['points']},
                 'quartiles': {'%s at %d ng/mL' % (p['cell_type'], p['igf2_ng_per_ml']): [p['q25'], p['q75']] for p in f1['points']}}
    rows.append(['B5', '+/+ minus -/- growth rate without exogenous IGF-II (Fig. 1A, medians)', '> %.2f' % e1, d0, '', 'growth-rate units', 'read off figure', 'model: positive (free-riders need the factor)'])
    rows.append(['B5', '-/- minus +/+ growth rate at 50 ng/mL IGF-II (Fig. 1A, medians)', '> %.2f' % e1, d50, '', 'growth-rate units', 'read off figure', 'model: positive (production has a cost)'])
    # ---- B6 ----
    f4 = R['fig_4c']
    e4 = f4['reading_error']
    pts = sorted(f4['points'], key=lambda p: p['fraction_pp'])
    g = [p['growth_rate_mean'] for p in pts]
    k = int(np.argmax(g))
    if len(pts) < 3:
        o6 = 'inconclusive'
    elif 0 < k < len(pts) - 1 and g[k] - g[0] > e4 and g[k] - g[-1] > e4:
        o6 = 'pass'
    elif (k == 0 and g[0] - max(g[1:]) > e4) or (k == len(pts) - 1 and g[-1] - max(g[:-1]) > e4):
        o6 = 'fail'
    else:
        o6 = 'inconclusive'
    out['B6'] = {'outcome': o6, 'fraction_at_highest_mean': pts[k]['fraction_pp'], 'highest_mean': g[k], 'mean_at_lowest_fraction': [pts[0]['fraction_pp'], g[0]],
                 'mean_at_highest_fraction': [pts[-1]['fraction_pp'], g[-1]], 'reading_error': e4, 'fractions_plotted': len(pts)}
    rows.append(['B6', 'fraction of +/+ at the highest mean growth rate (Fig. 4C)', 'strictly inside (%.2f, %.2f)' % (pts[0]['fraction_pp'], pts[-1]['fraction_pp']), pts[k]['fraction_pp'], '', 'fraction', 'read off figure',
                 'highest mean %.2f; ends %.2f and %.2f; reading error %.2f' % (g[k], g[0], g[-1], e4)])
    # ---- B7 (calibration) ----
    x0 = np.array([r['initial'] for m in sera for r in tab[m]])
    dx = np.array([r['change'] for m in sera for r in tab[m]])
    idx = np.array([i for i, m in enumerate(sera) for _ in tab[m]])

    def calibrate(b, label):
        gt = gain_table(b)

        def resid(p):
            cost = p[:10][idx]
            return replicator(gt, x0, cost, 10.0 ** p[10], 5.0, steps=600) - x0 - dx

        bestr = None
        for lk in (0.5, 1.0, 1.5, 2.0):
            st = np.r_[np.linspace(0.2, 0.8, 10) * float(gt[1].max()), lk]
            r = least_squares(resid, st, bounds=(np.r_[np.zeros(10), -1.0], np.r_[np.ones(10), 3.5]))
            if bestr is None or r.cost < bestr.cost:
                bestr = r
        costs = bestr.x[:10]
        rmse = float(np.sqrt(np.mean(bestr.fun ** 2)))
        d = np.diff(costs)
        return {'label': label, 'costs_by_serum_1_to_10_pct': [float(v) for v in costs], 'time_scale_k_per_day': float(10 ** bestr.x[10]), 'rmse': rmse,
                'strictly_increasing': bool(np.all(d > 1e-9)), 'non_decreasing': bool(np.all(d >= -1e-9)),
                'costs_at_lower_bound': int(np.sum(costs < 1e-6)), 'points': len(dx), 'fitted_parameters': 11, 'max_gain': float(gt[1].max())}

    cal = calibrate(benefit(30, 0.2, 10), 'h=0.2, s=10, n=30 (Fig. 3 legend; pre-registered)')
    if cal['strictly_increasing'] and cal['rmse'] <= 2 * e3:
        o7 = 'pass'
    elif not cal['non_decreasing']:
        o7 = 'fail'
    else:
        o7 = 'inconclusive'
    out['B7'] = {'outcome': o7, 'label': 'ordered, poor fit' if (o7 == 'inconclusive' and cal['rmse'] > 2 * e3) else None, 'calibration': cal, 'rmse_threshold': 2 * e3,
                 'counts_towards_status': False,
                 'note': 'a calibration, not a prediction: ten costs and one time scale are fitted to 110 readings. Costs are bounded to [0, 1] (the paper: 0 < c < 1). The integration time is 5 d as pre-registered (the readings are day 1 and day 5; the fitted time scale absorbs the difference).'}
    rows.append(['B7', 'RMSE of the calibrated 5-day change in +/+ frequency (Fig. 3C; h=0.2, s=10, n=30)', '<= %.3f' % (2 * e3), cal['rmse'], cal['rmse'] - 2 * e3, 'fraction', 'fit to values read off figure',
                 'costs strictly increasing with serum: %s; costs at the lower bound: %d of 10' % (cal['strictly_increasing'], cal['costs_at_lower_bound'])])
    # exploratory, not pre-registered: other benefit shapes
    alt = calibrate(benefit(10, 0.2, 30), 'h=0.2, s=30, n=10 (Fig. 4A legend; exploratory)')
    out['B7']['exploratory_not_pre_registered'] = [alt]
    rows.append(['extra (not pre-registered)', 'RMSE of the calibrated 5-day change (Fig. 3C; h=0.2, s=30, n=10)', '', alt['rmse'], '', 'fraction', 'fit to values read off figure', 'costs strictly increasing: %s' % alt['strictly_increasing']])
    out['_tab'] = tab
    out['_hill'] = best.x.tolist()
    return out


def spatial_tasks(args):
    base = dict(h=0.5, s=20.0, N=args.N, rounds=args.rounds, window=args.window, M=None)
    tasks = []
    for di, d in enumerate(C_RANGES):
        for ci, c in enumerate(C_COSTS):
            for r in range(args.runs):
                tasks.append(dict(base, d=d, c=c, rule='stochastic', init_nonproducers=0.10, seed=args.seed + 10000 * di + 1000 * ci + r, tag='primary'))
    sens = [('imitation', 0.10, 'rule=imitation'), ('death-birth', 0.10, 'rule=death-birth'), ('stochastic', 0.01, 'init=0.01'),
            ('stochastic', 0.50, 'init=0.50'), ('stochastic', 0.80, 'init=0.80 (not pre-registered)')]
    for si, (rule, init, tag) in enumerate(sens):
        for r in range(args.runs):
            tasks.append(dict(base, d=3, c=0.02, rule=rule, init_nonproducers=init, seed=args.seed + 500000 + 1000 * si + r, tag=tag))
    return tasks


def analysis_C(ref, rows, results, runs):
    R = ref['readings']
    out = {}
    grid = {}
    for res in results:
        if res['tag'] == 'primary':
            grid.setdefault((res['task']['d'], res['task']['c']), []).append(res['mean_window'])
    stat = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)), 'se': float(np.std(v, ddof=1) / math.sqrt(len(v))), 'runs': len(v),
                'per_run': [float(x) for x in v]} for k, v in grid.items()}
    sed = lambda a, b: math.sqrt(stat[a]['se'] ** 2 + stat[b]['se'] ** 2)
    # C1
    v = grid[(3, 0.02)]
    inside = int(sum(0.02 < x < 0.98 for x in v))
    out['C1'] = {'outcome': 'pass' if inside >= 8 else 'fail', 'runs_with_both_types': inside, 'runs': len(v), 'per_run_mean_fraction': [float(x) for x in v], 'mean': stat[(3, 0.02)]['mean']}
    rows.append(['C1', 'runs with a mean producer fraction in (0.02, 0.98) at d=3, c=0.02, h=0.5, s=20', '>= 8 of %d' % len(v), inside, '', 'runs', 'simulated', 'stochastic rule, 10 % non-producers at the start'])
    # C2
    rev, det = [], {}
    for c in C_COSTS:
        for a, b in ((1, 2), (2, 3)):
            diff = stat[(a, c)]['mean'] - stat[(b, c)]['mean']
            se = sed((a, c), (b, c))
            det['c=%g: d=%d minus d=%d' % (c, a, b)] = {'difference': diff, 'two_se': 2 * se}
            if diff < -2 * se:
                rev.append('c=%g: d=%d below d=%d' % (c, a, b))
    d13 = stat[(1, 0.02)]['mean'] - stat[(3, 0.02)]['mean']
    se13 = sed((1, 0.02), (3, 0.02))
    out['C2'] = {'outcome': 'pass' if not rev and d13 > 2 * se13 else 'fail', 'reversals': rev, 'differences': det, 'd1_minus_d3_at_c0.02': d13, 'two_se': 2 * se13}
    # C3
    rise, det3 = [], {}
    for d in C_RANGES:
        for a, b in zip(C_COSTS[:-1], C_COSTS[1:]):
            diff = stat[(d, b)]['mean'] - stat[(d, a)]['mean']
            se = sed((d, a), (d, b))
            det3['d=%d: c=%g minus c=%g' % (d, b, a)] = {'difference': diff, 'two_se': 2 * se}
            if diff > 2 * se:
                rise.append('d=%d: c=%g above c=%g' % (d, b, a))
    out['C3'] = {'outcome': 'pass' if not rise else 'fail', 'rises': rise, 'differences': det3}
    for d in C_RANGES:
        for c in C_COSTS:
            rows.append(['C2/C3', 'mean producer fraction over the final window, d=%d, c=%g (h=0.5, s=20)' % (d, c), '', stat[(d, c)]['mean'], '', 'fraction', 'simulated', 'SE %.4f over %d runs' % (stat[(d, c)]['se'], stat[(d, c)]['runs'])])
    # C4
    comps = []
    p5 = R['fig_5c']['plateau']['value']
    comps.append({'figure': 'Fig. 5C plateau', 'd': 3, 'c': 0.02, 'read': p5, 'simulated': stat[(3, 0.02)]['mean'], 'parameters_stated_for_panel': False,
                  'note': 'the caption gives no parameters for panel C; those of panel B (d=3, c=0.02, h=0.5, s=20) are assumed'})
    colmap = {0.01: (0, 'column 1 (c = 0.01 on both readings of the axis)'), 0.02: (1, 'column 2 (c = 0.02 or 0.021)'), 0.05: (4, 'column 5 (c = 0.05 or 0.055)'),
              0.1: (8, 'column 9 (c = 0.1 only if the nine columns run from 0.01 to 0.1 in equal steps; 0.09 otherwise)')}
    for mp in R['fig_5d']['maps']:
        for c in C_COSTS:
            j, note = colmap[c]
            comps.append({'figure': 'Fig. 5D, d=%d, h=0.5' % mp['d'], 'd': mp['d'], 'c': c, 'read': mp['fraction_pp'][4][j], 'simulated': stat[(mp['d'], c)]['mean'],
                          'parameters_stated_for_panel': False, 'note': note + '; the caption does not give s (20 assumed)'})
    for cm in comps:
        cm['residual'] = cm['simulated'] - cm['read']
        cm['within_0.10'] = bool(abs(cm['residual']) <= 0.10)
        rows.append(['C4', 'producer fraction, %s, c=%g' % (cm['figure'], cm['c']), cm['read'], cm['simulated'], cm['residual'], 'fraction', "the paper's simulation, read off figure", cm['note']])
    within = sum(cm['within_0.10'] for cm in comps)
    out['C4'] = {'outcome': 'pass' if within == len(comps) else 'fail', 'within_0.10': within, 'comparisons': len(comps), 'detail': comps,
                 'reading_error_fig5d': R['fig_5d']['reading_error'], 'reading_error_fig5c': R['fig_5c']['reading_error'],
                 'note': 'a simulation-to-simulation check against the colour of a 5-pixel cell; the paper states parameters only for panel B, so every comparison rests on an assumed identity of parameters'}
    # sensitivity (reported, not criteria)
    sens = {}
    for res in results:
        if res['tag'] != 'primary':
            sens.setdefault(res['tag'], []).append(res['mean_window'])
    out['sensitivity_d3_c0.02'] = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)), 'runs_with_both_types': int(sum(0.02 < x < 0.98 for x in v)),
                                       'runs': len(v), 'per_run': [float(x) for x in v]} for k, v in sens.items()}
    out['sensitivity_d3_c0.02']['primary (stochastic, init=0.10)'] = {'mean': stat[(3, 0.02)]['mean'], 'sd': stat[(3, 0.02)]['sd'], 'runs_with_both_types': inside, 'runs': len(v)}
    for k, vv in out['sensitivity_d3_c0.02'].items():
        rows.append(['sensitivity (not a criterion)', 'mean producer fraction, d=3, c=0.02, ' + k, R['fig_5c']['plateau']['value'], vv['mean'], vv['mean'] - R['fig_5c']['plateau']['value'], 'fraction', 'simulated; reference = Fig. 5C plateau', 'both types in %d of %d runs' % (vv['runs_with_both_types'], vv['runs'])])
    out['grid'] = {'d=%d,c=%g' % k: v for k, v in stat.items()}
    out['graph'] = {'mean_degree': float(np.mean([r['mean_degree'] for r in results])),
                    'mean_group_size_by_d': {str(d): float(np.mean([r['mean_group_size'] for r in results if r['task']['d'] == d])) for d in C_RANGES},
                    'bookkeeping_consistent_in_all_runs': bool(all(r['bookkeeping_consistent'] for r in results)), 'runs': len(results)}
    return out


def status_of(crit, kind):
    o = {k: v['outcome'] for k, v in crit.items()}
    fails = [k for k, v in o.items() if v == 'fail']
    passes = [k for k, v in o.items() if v == 'pass']
    inc = [k for k, v in o.items() if v == 'inconclusive']
    if kind == 'A':
        refuted = 'A1' in fails
    elif kind == 'B':
        refuted = ('B1' in fails or 'B2' in fails) and 'B3' in fails
    else:
        refuted = 'C1' in fails or ('C2' in fails and 'C3' in fails)
    if refuted:
        st = 'refuted'
    elif fails:
        st = 'mixed'
    elif len(inc) <= 1:
        st = 'supported'
    else:
        st = 'inconclusive'
    return st, {'pass': passes, 'fail': fails, 'inconclusive': inc}


# =============================================================================================
# 6. Figure
# =============================================================================================
def make_figure(path, ref, A, B, C, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R = ref['readings']
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    xs = np.linspace(0, 1, 801)
    # (a) gain curves and rest points
    a = ax[0, 0]
    a.plot(xs, Game(benefit(30, 0.2, 10), 0).gain(xs), color='0.55', lw=1.5, label='computed: h=0.2, s=10, n=30 (Fig. 3 legend)')
    a.plot(xs, Game(benefit(10, 0.2, 30), 0).gain(xs), color='k', lw=1.8, label='computed: h=0.2, s=30, n=10 (Fig. 4A legend)')
    cur = R['fig_3b']['curve']
    a.plot([p['x'] for p in cur], [p['gain'] for p in cur], 'o', ms=4, mfc='none', color='tab:red', label="read off the paper's Fig. 3B (model drawing)")
    for r in R['fig_4a']['rest_points']:
        a.plot(r['x'], 0.2, 's', color='tab:blue', ms=7, mfc='tab:blue' if 'stable (' in r['kind'] and not r['kind'].startswith('un') else 'none')
    for r in [t for t in A['parameter_sets'] if t['set'] == 'Fig. 4A legend'][0]['interior']:
        a.plot(r['x'], 0.2, 'x', color='k', ms=9, mew=2)
    a.axhline(0.2, color='0.8', lw=0.8)
    a.text(0.45, 0.207, 'c = 0.2:  x computed,  squares read off Fig. 4A', fontsize=8)
    a.set_xlabel('fraction of producers x')
    a.set_ylabel('gain from switching g(x)')
    a.set_title('(a) Reading A: gain curve and rest points', fontsize=10)
    a.legend(fontsize=7.5, loc='upper right')
    # (b) Fig. 3C readings with sign classes
    a = ax[0, 1]
    tab = B['_tab']
    cmap = plt.get_cmap('viridis')
    for i, m in enumerate([str(k) for k in range(1, 11)]):
        x = [r['initial'] for r in tab[m]]
        y = [r['change'] for r in tab[m]]
        a.plot(x, y, '-', color=cmap(i / 9.0), lw=1, alpha=0.8)
        for r in tab[m]:
            a.plot(r['initial'], r['change'], 'o', ms=4.5, color=cmap(i / 9.0), mfc=cmap(i / 9.0) if r['sign'] != '0' else 'white')
    a.axhline(0, color='k', lw=0.8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, 10))
    cb = fig.colorbar(sm, ax=a, pad=0.01)
    cb.set_label('serum, % FBS', fontsize=8)
    a.set_xlabel('initial fraction of +/+ (read off Fig. 3C)')
    a.set_ylabel('change in fraction over 5 days (read)')
    a.set_title('(b) Reading B1, B2: filled = clearly signed (quartiles + reading error)', fontsize=10)
    # (c) Fig. S1 and Hill fit
    a = ax[0, 2]
    s1 = R['fig_s1']['points']
    Cc = np.array([p['igf2_ng_per_ml'] for p in s1])
    a.errorbar(Cc, [p['growth_rate'] for p in s1], yerr=[[p['sd_lower'] for p in s1], [p['sd_upper'] for p in s1]], fmt='o', color='k', capsize=3, label='read off Fig. S1 (mean, SD as drawn)')
    cc = np.logspace(-3.3, 3.3, 300)
    a.plot(cc, hill(cc, *B['_hill']), color='tab:red', label='Hill fit, exponent k = %.2f (95 %%: %.2f to %.2f)' % (B['B4']['hill_exponent_best_fit'], B['B4']['bootstrap_percentiles_2.5_50_97.5'][0], B['B4']['bootstrap_percentiles_2.5_50_97.5'][2]))
    a.set_xscale('log')
    a.set_xlabel('exogenous IGF-II, ng/mL')
    a.set_ylabel('growth rate of -/- cells')
    a.set_title('(c) Reading B4: Hill fit to the -/- growth rates\n(S-shaped on a log axis; k > 1 is needed on a linear one)', fontsize=10)
    a.legend(fontsize=7.5, loc='upper left')
    # (d) Fig. 2 starts and ends
    a = ax[1, 0]
    col = {'green': '#7fb48f', 'yellow': '#d9c36a', 'pink': '#d27f9b', 'purple': '#9b8fc0', 'blue': '#5fa9d8', None: '0.5'}
    for i, p in enumerate(R['fig_2']['panels']):
        for sgrp in p['starts']:
            a.plot(i - 0.18, sgrp['value'], 'o', color=col[sgrp['seeding_group']], ms=8)
        for r in p['end_runs_at_col'][str(p['primary_end_col'])]:
            a.plot([i + 0.18, i + 0.18], [r['bottom'], r['top']], '-', color=col[r['seeding_group_by_hue']], lw=5, solid_capstyle='butt')
    a.set_xticks([0, 1, 2])
    a.set_xticklabels(['10 % FBS', '5 % FBS', '1 % FBS'])
    a.set_ylim(-0.02, 1.02)
    a.set_ylabel('fraction of +/+ (read off Fig. 2)')
    a.set_title('(d) Reading B3: starts (dots, day 0) and ends (bars, day ~41);\ngrey = colour too pale to assign', fontsize=10)
    # (e) Fig. 4C and the model's mean fitness
    a = ax[1, 1]
    pts = sorted(R['fig_4c']['points'], key=lambda p: p['fraction_pp'])
    a.errorbar([p['fraction_pp'] for p in pts], [p['growth_rate_mean'] for p in pts],
               yerr=[[max(0.0, p['growth_rate_mean'] - p['q25']) for p in pts], [max(0.0, p['q75'] - p['growth_rate_mean']) for p in pts]],
               fmt='o', color='k', capsize=3, label='read off Fig. 4C (mean, quartiles)')
    a.set_xlabel('fraction of +/+')
    a.set_ylabel('growth rate of mixed cultures (read)')
    a2 = a.twinx()
    G4 = Game(benefit(10, 0.2, 30), 0.2)
    a2.plot(xs, G4.mean(xs), color='tab:red', lw=1.5)
    a2.axvline(A['A3']['computed_peak_x'], color='tab:red', lw=0.8, ls=':')
    a2.axvspan(*R['fig_4a']['mean_fitness_peak']['plateau_x_range_within_1px_of_top'], color='tab:blue', alpha=0.12)
    a2.set_ylabel('computed mean fitness, h=0.2, s=30, c=0.2, n=10 (red)', fontsize=8)
    a.set_title("(e) B6: measured growth peaks at a mixed fraction; A3: computed peak (dotted)\nagainst the plateau of the paper's Fig. 4A curve (blue band)", fontsize=10)
    a.legend(fontsize=7.5, loc='lower center')
    # (f) spatial
    a = ax[1, 2]
    mk = {1: 'o', 2: 's', 3: '^'}
    cl = {1: 'tab:blue', 2: 'tab:green', 3: 'tab:red'}
    for d in C_RANGES:
        m = [C['grid']['d=%d,c=%g' % (d, c)]['mean'] for c in C_COSTS]
        se = [C['grid']['d=%d,c=%g' % (d, c)]['se'] for c in C_COSTS]
        a.errorbar(C_COSTS, m, yerr=[2 * v for v in se], fmt=mk[d] + '-', color=cl[d], capsize=3, label='simulated, d = %d (mean of 10 runs, 2 SE)' % d)
        rd = [cm['read'] for cm in C['C4']['detail'] if cm['figure'].startswith('Fig. 5D') and cm['d'] == d]
        a.plot(C_COSTS, rd, mk[d], color=cl[d], mfc='none', ms=10, ls='none')
    a.plot(0.02, R['fig_5c']['plateau']['value'], '*', color='k', ms=12, label="paper's Fig. 5C plateau (read)")
    a.plot([], [], 'o', color='0.3', mfc='none', ms=10, ls='none', label="paper's Fig. 5D cells at h = 0.5 (read, open)")
    a.set_xscale('log')
    a.set_xlabel('cost c')
    a.set_ylabel('producer fraction, final 200,000 rounds')
    a.set_title('(f) Reading C: Voronoi graph, h=0.5, s=20, stochastic rule', fontsize=10)
    a.legend(fontsize=7.5)
    fig.suptitle('archetti-igf2-public-goods: computed game and re-run simulation against values read off Archetti, Ferraro & Christofori (2015) PNAS figures\n'
                 '(no raw data are deposited; every reference value is a figure reading with an assumed error; nothing here is a new measurement)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =============================================================================================
# 7. Self-test
# =============================================================================================
def self_test():
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))
        print(('  ok   ' if cond else '  FAIL ') + name)

    xs = np.linspace(0, 1, 101)
    # conservation / normalisation
    check('binomial weights sum to 1 for m = 0, 1, 9, 29, 60', all(np.allclose(weights(m, xs).sum(1), 1.0, atol=1e-12) for m in (0, 1, 9, 29, 60)))
    b = benefit(10, 0.2, 30)
    check('normalised benefit: b(0) = 0, b(n) = 1, increasing', b[0] == 0 and abs(b[-1] - 1) < 1e-15 and np.all(np.diff(b) > 0))
    G = Game(b, 0.2)
    check('W+ - W- equals gain - c on a grid (Lean lemma fit_diff)', np.allclose(G.adv(xs), G.gain(xs) - 0.2, atol=1e-13))
    # limits with known answers
    ok = True
    for c in (0.01, 0.1, 0.5):
        for n in (3, 10, 30):
            st = [r['x'] for r in solve(Game(volunteer_benefit(n), c))['interior']]
            ok &= len(st) == 1 and abs(st[0] - (1 - c ** (1.0 / (n - 1)))) < 1e-10
    check("volunteer's dilemma limit: single mixed rest point at 1 - c^(1/(n-1))", ok)
    lin = benefit(10, 0.2, 1e-7)
    sl = solve(Game(lin, 0.03))
    check('s -> 0: benefit is linear, gain is 1/n everywhere, no interior rest point', np.allclose(np.diff(lin), 0.1, atol=1e-7) and not sl['interior'] and np.allclose(Game(lin, 0).gain(xs), 0.1, atol=1e-7))
    step = benefit(10, 0.25, 1e4)
    check('s -> infinity: threshold of 3 producers; gain = C(9,2) x^2 (1-x)^7', np.allclose(step, (np.arange(11) >= 3).astype(float), atol=1e-9)
          and np.allclose(Game(step, 0).gain(xs), 36 * xs ** 2 * (1 - xs) ** 7, atol=1e-9))
    s4 = solve(G)
    check('h=0.2, s=30, c=0.2, n=10: x=0 stable, one unstable then one stable interior rest point, x=1 unstable',
          s4['x0_stable'] and not s4['x1_stable'] and [r['kind'] for r in s4['interior']] == ['unstable', 'stable'] and s4['interior'][0]['x'] < s4['interior'][1]['x'])
    xT = replicator(gain_table(b), [0.03, 0.08, 0.9], 0.2, 1.0, 400.0, steps=8000)
    check('replicator: a start below the threshold goes to 0; starts above it reach the stable mix from both sides',
          xT[0] < 1e-6 and abs(xT[1] - s4['interior'][1]['x']) < 1e-4 and abs(xT[2] - s4['interior'][1]['x']) < 1e-4)
    Gf = gradient_finite(b, 0.2, 2000, 1.0)
    ii = np.arange(1, 2000)
    far = np.abs(G.adv(ii / 2000.0)) > 0.01
    check('finite population (Z = 2000): the gradient of selection has the sign of the infinite-population advantage away from the rest points',
          np.all(np.sign(Gf[1:2000][far]) == np.sign(G.adv(ii / 2000.0)[far])))
    # Lean-pinned rules on the solver's output
    tests = []
    for (h, s, n, c) in [(0.2, 30, 10, 0.2), (0.2, 10, 30, 0.05), (0.5, 20, 10, 0.02), (0.5, 20, 37, 0.02), (0.3, 20, 10, 0.4), (0.2, 1e-7, 10, 0.03), (0.2, 1e-7, 10, 0.2)]:
        t, _ = law_tests_one(benefit(n, h, s), c)
        tests += t
    tests += law_tests_ratio_pairs(benefit(10, 0.2, 30), [0.05, 0.1, 0.2, 0.25, 0.29])
    tests += law_tests_sharing([0.02, 0.2], [7, 10, 30])[0]
    tl = tally(tests)
    for L in LAWS:
        check('law %s: %d/%d tests on the solver output' % (L, tl[L]['passed'], tl[L]['tests']), tl[L]['tests'] > 0 and tl[L]['passed'] == tl[L]['tests'])
    hyp = [1 for (law, name, okk) in tests if law == 'public-goods-threshold-coexistence']
    check('the threshold-coexistence hypothesis holds for at least one tested game (the test is not vacuous)', len(hyp) >= 5)
    # Lean lemma meanFit_factor: Wbar(x) - Wbar(1) = (1 - x) * slope(x), slope(1) = c - n (b(n) - b(n-1))
    x_ = np.array([0.999999])
    slope = (G.mean(x_) - G.mean(1.0)) / (1 - x_)
    check('mean fitness near x = 1: (Wbar(x) - Wbar(1))/(1 - x) tends to c - n (b(n) - b(n-1)) (Lean lemma slope_one)', abs(slope[0] - (0.2 - 10 * (b[-1] - b[-2]))) < 1e-4)
    # a broken variant must fail
    bt, _ = law_tests_one(b, 0.2, make=BrokenGame)
    btl = tally(bt)
    check('BROKEN VARIANT (producer does not count itself) is rejected by the invasion and coexistence tests',
          btl['public-goods-invasion-conditions']['passed'] < btl['public-goods-invasion-conditions']['tests']
          and btl['public-goods-threshold-coexistence']['passed'] < btl['public-goods-threshold-coexistence']['tests'])
    bs = law_tests_sharing([0.2], [7, 10], make=BrokenGame)[0]
    check('BROKEN VARIANT is rejected by the sharing-range test', not all(okk for _, _, okk in bs))
    # graph
    rng = np.random.default_rng(1)
    pts, nb = sphere_graph(400, rng)
    deg = sum(len(v) for v in nb)
    check('graph: points on the unit sphere; symmetric adjacency; mean degree exactly 6 - 12/N', np.allclose((pts ** 2).sum(1), 1.0) and all(i in nb[j] for i in range(400) for j in nb[i]) and deg == 6 * 400 - 12)
    g1 = groups_within(nb, 1)
    g2 = groups_within(nb, 2)
    check('groups: d = 1 group is the node and its neighbours (mean size 7 - 12/N); d = 2 contains d = 1; membership is symmetric',
          all(len(g1[i]) == len(nb[i]) + 1 for i in range(400)) and all(set(g1[i]) <= set(g2[i]) for i in range(400)) and all(i in g2[j] for i in range(400) for j in g2[i]))
    # simulation: conservation, determinism, absorbing state, a limit with a known direction
    base = dict(h=0.5, s=20.0, N=200, rounds=20000, window=4000, M=None)
    r1 = simulate(dict(base, c=0.02, d=2, rule='stochastic', init_nonproducers=0.1, seed=7))
    r2 = simulate(dict(base, c=0.02, d=2, rule='stochastic', init_nonproducers=0.1, seed=7))
    check('simulation: producer counts per group stay consistent with a recount; same seed gives the same run', r1['bookkeeping_consistent'] and r1['series'] == r2['series'] and r1['mean_window'] == r2['mean_window'])
    r3 = simulate(dict(base, c=0.02, d=2, rule='stochastic', init_nonproducers=0.0, seed=8))
    check('simulation: a population of producers only stays so (absorbing state)', r3['final'] == 1.0 and r3['mean_window'] == 1.0)
    ok = True
    for rule in ('stochastic', 'imitation', 'death-birth'):
        r4 = simulate(dict(base, c=0.9, d=1, rule=rule, init_nonproducers=0.5, seed=9, rounds=60000, window=4000))
        ok &= r4['bookkeeping_consistent'] and r4['final'] < 0.05
    check('simulation: with a cost above every possible benefit increment (c = 0.9) producers are lost under all three rules', ok)
    # checksum guard
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'f.json')
        with open(p, 'w') as f:
            f.write('{"a": 1}')
        want = sha256(p)
        verify(p, want)
        with open(p, 'a') as f:
            f.write(' ')
        try:
            verify(p, want)
            refused = False
        except ChangedFile:
            refused = True
    check('a changed reference file is refused (SHA-256 check)', refused)
    try:
        load_reference()
        check('datasets/%s/reference.json matches the SHA-256 in SOURCES.json' % SLUG, True)
    except Exception as ex:        # noqa
        check('datasets/%s/reference.json matches the SHA-256 in SOURCES.json (%s)' % (SLUG, ex), False)
    npass = sum(okk for _, okk in checks)
    print('SELF-TEST %s: %d/%d checks passed' % ('PASSED' if npass == len(checks) else 'FAILED', npass, len(checks)))
    return npass == len(checks)


# =============================================================================================
# 8. Command line
# =============================================================================================
def git_head(path):
    try:
        return subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def strip_private(o):
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not str(k).startswith('_') and k not in ('grid', 'adv')}
    if isinstance(o, list):
        return [strip_private(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


DEVIATIONS = [
    {'what': "prereg.json analysis A says 'Fig. 3 gives no c'. Fig. 3B does draw three cost levels (c = 0.05, 0.2, 0.4) with rest points.",
     'why': 'the figure had not been opened when the pre-registration was written',
     'effect': 'none on A1-A3 (their parameter sets are as pre-registered). The three drawn levels are used only in the additional, not pre-registered, check fig3_legend_check.'},
    {'what': 'Added analysis, not pre-registered: the gain curve read off Fig. 3B is compared with the curve of the Fig. 3 legend parameters and with a grid of (n, s).',
     'why': "the pre-registered A1 parameter set 'h = 0.2, s = 10, n = 30' turned out not to be the curve the figure draws",
     'effect': 'reported as a finding; it does not enter any criterion or status'},
    {'what': 'A3: the read position of the mean-fitness peak is the centre of the plateau of the drawn curve (columns within 1 px of its highest row), with the plateau half-width as its reading error, larger than the 2 % rule.',
     'why': 'the drawn curve is flat at its top, so a single highest pixel is not a stable reading',
     'effect': 'the choice was fixed before the model peak was computed; the residual against the single highest pixel is reported beside it'},
    {'what': 'B3 is evaluated on runs of line pixels at the right-hand edge of Fig. 2 (highest and lowest surviving end, and the hue of a run), not on single trajectories.',
     'why': 'about twenty lines per panel overlap in a 676 x 236 bitmap; single trajectories cannot all be separated',
     'effect': "the pre-registered inconclusive clause ('individual trajectories cannot be told apart in the figure') applies, so B3 is inconclusive; what the three conditions give on those quantities is reported beside it as evaluated_on_end_runs_only, with the interval of the ratio of ranges implied by the reading error"},
    {'what': 'B4: the pre-registered fail clause (best-fit k at or below 1) and inconclusive clause (bootstrap interval of k contains 1) can both hold, and prereg.json does not say which wins. The script reports fail when both hold.',
     'why': 'a defect of the pre-registration, found when the result was computed; the criteria were not edited',
     'effect': 'reading B is mixed with B4 as fail and would be inconclusive with B4 as inconclusive; both are stated in status_sensitivity'},
    {'what': 'B1, B2, B7 use the dot drawn at day 5 as the central value and the box as the quartiles; the reading error is applied once on each side of the box.',
     'why': "the caption says 'error bars indicate the 25% and 75% quartiles' and does not say whether the dot is a mean or a median",
     'effect': 'none on the sign classes, which use the box'},
    {'what': 'B4: the drawn SD is used as the uncertainty of each mean in the weights and in the parametric bootstrap.',
     'why': 'the number of replicates behind each point of Fig. S1 is not stated, so a standard error cannot be formed',
     'effect': 'the interval of the Hill exponent is wider than it would be with standard errors'},
    {'what': 'B5 uses the pale median lines of the boxes of Fig. 1A where they could be read (all six), as pre-registered; the black dots are recorded beside them.', 'why': 'both are drawn', 'effect': 'none'},
    {'what': 'C4: the parameters of Fig. 5C and 5D are not stated in the caption (only those of panel B). The comparison assumes panel C uses panel B\'s parameters and panel D uses s = 20; the c axis of panel D has nine columns between the labels 0.01 and 0.1, so the columns compared with c = 0.02, 0.05 and 0.1 are approximate. The assumed reading error of a colour cell is 0.05, not the 2 % rule.',
     'why': 'not known before the figure was opened', 'effect': 'C4 is a comparison under assumed parameter identity; each comparison is listed with its column'},
    {'what': 'Sensitivity run added: 80 % non-producers at the start (d = 3, c = 0.02).', 'why': 'Fig. 5C shows a fourth starting fraction near 0.2 that goes to 0', 'effect': 'reported, not a criterion'},
    {'what': 'B7: an additional calibration with the Fig. 4A benefit shape (h = 0.2, s = 30, n = 10) is reported.', 'why': 'see the second deviation', 'effect': 'exploratory; B7 itself is evaluated at the pre-registered values'},
    {'what': "The search log is searches/model-archetti-igf-public-goods.jsonl, not searches/model-archetti-igf2-public-goods.jsonl.", 'why': "build/q.py accepts slice names without digits only", 'effect': 'none'},
    {'what': 'model.md: the line numbers cited for inputs/text/game-2013-monolayer-voronoi.txt were corrected from 40 and 44 to 39 and 43.', 'why': 'the text was re-fetched after the pre-registration commit and its lines moved', 'effect': 'none; prereg.json is unchanged'},
    {'what': 'The scratch directory holding the first downloads and the first digitising scripts was lost in a machine restart after the pre-registration commit. The figures were downloaded again (identical SHA-256) and the digitiser was rewritten as datasets/archetti-igf2-public-goods/digitise.py.',
     'why': 'machine restart', 'effect': 'the readings were reproduced from the same files; the pre-registered criteria were not touched'},
]

NOT_ESTABLISHED = [
    'That IGF-II producers and non-producers coexist in a tumour in an animal or a patient: the measurements are two cell lines in a dish in one laboratory.',
    'The values of c, h, s and n for these cells: none was measured; every parameter value here is from a figure legend or assumed.',
    'That serum changes only the cost-to-benefit ratio and nothing else about the game.',
    'That any ordering criterion passed on figure readings would survive a re-analysis of the raw data, which are not deposited; no second reader checked the readings.',
    "That the spatial simulation reproduces the authors' implementation: the starting number of non-producers, the choice of neighbour, the constant M and the normalisation of b on groups of unequal size are assumed, and the main text and the SI describe different update rules.",
    'Convergence of any dynamics: the Lean laws are about the sign of the fitness difference and the level of mean fitness, and the replicator equation is a modelling statement.',
    'Anything about therapy or relapse (claim cancer-game-2015-igf2-public-goods-04 is not tested).',
    "That the new Lean statement says what its English says: no assessor from another provider has read it (role A9), and it is a candidate, not an accepted law.",
]

ASSUMED = [
    'replicator form of the dynamics, dx/dt = k x (1 - x) (g(x) - c) (the 2015 paper prints no dynamical equation)',
    'binomial sampling of the other n - 1 group members in a well-mixed population (the SI prints the sums)',
    'time scale k of the replicator equation (fitted in B7; 1 elsewhere)',
    'cost grids: c in {0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3} for Fig. 3 and c in {0.01, 0.02, 0.05, 0.1} for the spatial runs',
    'initial non-producer fraction 0.10 in the spatial runs (0.01, 0.50, 0.80 in sensitivity runs)',
    'neighbour y uniform among the neighbours of x',
    'M = 1 + c in the stochastic rule',
    'each node normalises the benefit with its own group size',
    'death-birth fitness = payoff + c',
    'one generation = one update round; 1,000,000 rounds; a new random graph for every run',
    'seeds (base 20151833)',
    'frame edges of Fig. 2 and Fig. 4C taken as the axis limits (0 and 1; 0 and 8)',
    'reading errors: 2 % of the axis span or 2 px; 0.05 for a colour cell of Fig. 5D; the plateau half-width for the peak of Fig. 4A',
    'the SD drawn in Fig. S1 used as the uncertainty of each mean',
    'Fig. 5C uses the parameters of Fig. 5B; Fig. 5D uses s = 20; columns 2, 5 and 9 of Fig. 5D stand for c = 0.02, 0.05 and 0.1',
]


def main():
    ap = argparse.ArgumentParser(description='Public goods game of IGF-II production (Archetti, Ferraro & Christofori 2015): well-mixed rest points, spatial simulation, comparison with figure readings.',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--self-test', action='store_true', help='deterministic assertions; exit status 0 only if all pass')
    ap.add_argument('--mode', choices=['wellmixed', 'spatial', 'compare'], default='compare')
    ap.add_argument('--h', type=float, default=0.2, help='inflection point of the benefit, fraction of n [paper, Fig. 4A legend]')
    ap.add_argument('--s', type=float, default=30.0, help='steepness of the benefit [paper, Fig. 4A legend]')
    ap.add_argument('--c', type=float, default=0.2, help='cost of production [paper, Fig. 4A legend]')
    ap.add_argument('--n', type=int, default=10, help='group size, well-mixed [paper, Fig. 4A legend]')
    ap.add_argument('--volunteer', action='store_true', help="well-mixed: use the one-producer-suffices benefit instead of the logistic")
    ap.add_argument('--Z', type=int, default=1000, help='finite population size for the gradient of selection [paper, Fig. S2]')
    ap.add_argument('--beta', type=float, default=1.0, help='intensity of selection [paper, Fig. S2]')
    ap.add_argument('--N', type=int, default=1000, help='nodes of the graph [paper, SI]')
    ap.add_argument('--d', type=int, default=3, help='diffusion range in edges, mode spatial [paper, Fig. 5B]')
    ap.add_argument('--rule', choices=['stochastic', 'imitation', 'death-birth'], default='stochastic', help='update rule, mode spatial [paper, SI / main text]')
    ap.add_argument('--rounds', type=int, default=1000000, help='update rounds [paper, SI]')
    ap.add_argument('--window', type=int, default=200000, help='final rounds averaged [paper, SI]')
    ap.add_argument('--runs', type=int, default=10, help='runs per parameter set [paper, SI]')
    ap.add_argument('--init-nonproducers', type=float, default=0.10, help='initial fraction of non-producers [assumed]')
    ap.add_argument('--M', type=float, default=None, help='normalising constant of the stochastic rule; default 1 + c [assumed]')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED, help='base seed [assumed]')
    ap.add_argument('--bootstrap', type=int, default=2000, help='parametric bootstrap resamples for B4 [pre-registered]')
    ap.add_argument('--jobs', type=int, default=4, help='worker processes for the spatial runs')
    ap.add_argument('--reuse-spatial', action='store_true', help='mode compare: reuse datasets/<slug>/spatial_runs.json if its settings match')
    ap.add_argument('--result', default=None, help='mode compare: write result.json here')
    ap.add_argument('--no-figure', action='store_true')
    args = ap.parse_args()

    if args.self_test:
        sys.exit(0 if self_test() else 1)

    if args.mode == 'wellmixed':
        b = volunteer_benefit(args.n) if args.volunteer else benefit(args.n, args.h, args.s)
        G = Game(b, args.c)
        sol = solve(G)
        xm, wm, w0, w1 = mean_fitness_peak(G)
        Gr = gradient_finite(b, args.c, args.Z, args.beta)
        sg = np.sign(Gr[1:-1])
        fin = [int(i + 1) for i in np.where(sg[:-1] * sg[1:] < 0)[0]]
        print(json.dumps({'parameters': {'h': args.h, 's': args.s, 'c': args.c, 'n': args.n, 'benefit': 'volunteer' if args.volunteer else 'normalised logistic'},
                          'rest_points': describe(G, sol), 'interior': sol['interior'], 'x0_stable': sol['x0_stable'], 'x1_stable': sol['x1_stable'],
                          'gain_at_0': sol['gain_at_0'], 'gain_at_1': sol['gain_at_1'], 'max_gain': sol['max_gain'], 'x_at_max_gain': sol['x_peak_gain'],
                          'mean_fitness': {'peak_x': xm, 'peak': wm, 'at_0': w0, 'at_1': w1},
                          'finite_population': {'Z': args.Z, 'beta': args.beta, 'gradient_changes_sign_between_i_and_i_plus_1': fin},
                          'kind': 'computed from the definitions; a statement about the game, not about cells'}, indent=1))
        return

    if args.mode == 'spatial':
        tasks = [dict(h=args.h, s=args.s, c=args.c, d=args.d, rule=args.rule, N=args.N, rounds=args.rounds, window=args.window,
                      init_nonproducers=args.init_nonproducers, seed=args.seed + r, M=args.M) for r in range(args.runs)]
        res = run_tasks(tasks, args.jobs)
        v = [r['mean_window'] for r in res]
        print(json.dumps({'parameters': {k: tasks[0][k] for k in ('h', 's', 'c', 'd', 'rule', 'N', 'rounds', 'window', 'init_nonproducers')}, 'seeds': [t['seed'] for t in tasks],
                          'mean_producer_fraction_final_window': {'per_run': v, 'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else None},
                          'mean_degree': res[0]['mean_degree'], 'mean_group_size': float(np.mean([r['mean_group_size'] for r in res])),
                          'bookkeeping_consistent': all(r['bookkeeping_consistent'] for r in res), 'kind': 'simulated'}, indent=1))
        return

    # ---- mode compare -----------------------------------------------------------------------
    t0 = time.time()
    timing = {}
    ref, ref_sha = load_reference()
    rows = []
    A, tl = analysis_A(ref, rows)
    timing['well_mixed_and_law_tests_s'] = round(time.time() - t0, 1)
    t1 = time.time()
    B = analysis_B(ref, rows, args.seed, args.bootstrap)
    timing['comparison_with_figure_readings_s'] = round(time.time() - t1, 1)
    t2 = time.time()
    tasks = spatial_tasks(args)
    settings = {'N': args.N, 'rounds': args.rounds, 'window': args.window, 'runs': args.runs, 'seed': args.seed, 'script_sha256': sha256(os.path.abspath(__file__))}
    sp_path = os.path.join(DATA, 'spatial_runs.json')
    results = None
    if args.reuse_spatial and os.path.exists(sp_path):
        with open(sp_path) as f:
            old = json.load(f)
        if {k: old['settings'][k] for k in ('N', 'rounds', 'window', 'runs', 'seed')} == {k: settings[k] for k in ('N', 'rounds', 'window', 'runs', 'seed')}:
            results = old['runs']
            settings = old['settings']
            timing['spatial_runs_s'] = old.get('wall_clock_s')
            timing['spatial_runs_reused'] = True
    if results is None:
        results = run_tasks(tasks, args.jobs)
        for r, t in zip(results, tasks):
            r['tag'] = t['tag']
        timing['spatial_runs_s'] = round(time.time() - t2, 1)
        with open(sp_path, 'w') as f:
            json.dump({'kind': 'simulated', 'what': 'every spatial run of mode compare: mean producer fraction over the final window and a thinned time series',
                       'settings': settings, 'wall_clock_s': timing['spatial_runs_s'], 'jobs': args.jobs, 'runs': results}, f)
    C = analysis_C(ref, rows, results, args.runs)
    critA = {k: A[k] for k in ('A1', 'A2', 'A3')}
    critB = {k: B[k] for k in ('B1', 'B2', 'B3', 'B4', 'B5', 'B6')}
    critC = {k: C[k] for k in ('C1', 'C2', 'C3', 'C4')}
    stA, sumA = status_of(critA, 'A')
    stB, sumB = status_of(critB, 'B')
    stC, sumC = status_of(critC, 'C')
    overall = stA if stA == stB == stC else 'mixed'
    sens = {}
    if B['B4'].get('fail_clause_met') and B['B4'].get('inconclusive_clause_met'):
        alt = dict(critB, B4=dict(B['B4'], outcome='inconclusive'))
        s_alt = status_of(alt, 'B')[0]
        sens['B4 read as inconclusive instead of fail'] = {'reading_B': s_alt, 'overall': stA if stA == s_alt == stC else 'mixed'}
    if B['B3']['outcome'] != B['B3']['evaluated_on_end_runs_only']:
        alt = dict(critB, B3=dict(B['B3'], outcome=B['B3']['evaluated_on_end_runs_only']))
        s_alt = status_of(alt, 'B')[0]
        sens['B3 taken from the end runs (%s) instead of inconclusive' % B['B3']['evaluated_on_end_runs_only']] = {'reading_B': s_alt, 'overall': stA if stA == s_alt == stC else 'mixed'}
    with open(os.path.join(DATA, 'metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['criterion', 'quantity', 'reference', 'model_or_simulated', 'residual', 'unit', 'kind_of_reference', 'note'])
        for r in rows:
            w.writerow([('%.6g' % v) if isinstance(v, (float, np.floating)) else v for v in r])
    fig_path = os.path.join(MEDIA, SLUG + '_comparison.png')
    if not args.no_figure:
        make_figure(fig_path, ref, A, B, C, results)
    timing['total_s'] = round(time.time() - t0, 1)
    print('reading A (the game has these equilibria):', stA, sumA)
    print('reading B (these cells play this game):   ', stB, sumB, '| B7 (calibration):', B['B7']['outcome'])
    print('reading C (spatial simulation):           ', stC, sumC)
    print('overall:', overall, '| sensitivity:', json.dumps(sens))
    for L in LAWS:
        print('  law %-38s %d/%d' % (L, tl[L]['passed'], tl[L]['tests']))
    if args.result:
        lean = [{'law': L, 'lean': LAWS[L], 'reused': L in REUSED, 'tests_passed': tl[L]['passed'], 'tests': tl[L]['tests'],
                 'outcome': 'pass' if tl[L]['passed'] == tl[L]['tests'] else 'fail', 'failed_tests': tl[L]['failed']} for L in LAWS]
        result = {
            'model': SLUG,
            'status': overall,
            'status_rule': 'prereg.json status_rule, applied by the script; B7 does not count',
            'status_sensitivity': sens,
            'per_interpretation': [
                {'id': 'A-game-equilibria', 'status': stA, 'summary': sumA, 'criteria': critA, 'kind': 'computed from the definitions and compared with the paper\'s own model drawings; the sign structure is proved in Lean for any benefit function'},
                {'id': 'B-cells-play-the-game', 'status': stB, 'summary': sumB, 'criteria': dict(critB, B7=B['B7']), 'kind': 'empirical; every reference value is read off a published figure'},
                {'id': 'C-spatial-simulation', 'status': stC, 'summary': sumC, 'criteria': critC, 'kind': 'simulated; C4 compares one simulation with another'},
            ],
            'numbers': {'A': {k: A[k] for k in ('parameter_sets', 'sharing_range_reported', 'fig3_legend_check', 'new_law')},
                        'C': {k: C[k] for k in ('grid', 'sensitivity_d3_c0.02', 'graph')},
                        'metrics_csv': 'morpholib datasets/%s/metrics.csv' % SLUG, 'figure': 'morpholib docs/media/%s_comparison.png' % SLUG,
                        'spatial_runs': 'morpholib datasets/%s/spatial_runs.json' % SLUG},
            'deviations': DEVIATIONS,
            'provenance': {'script': 'morpholib models/2015-archetti-igf2-public-goods.py', 'script_sha256': sha256(os.path.abspath(__file__)),
                           'spatial_runs_script_sha256': settings.get('script_sha256'),
                           'morpholib_commit': git_head(ROOT), 'morpholib_note': 'the script and datasets/%s/ are untracked files on top of this commit (the builder may not commit)' % SLUG,
                           'command_line': ' '.join([os.path.basename(sys.executable)] + sys.argv), 'seed': args.seed,
                           'reference_json_sha256': ref_sha, 'python': sys.version.split()[0], 'numpy': np.__version__,
                           'scipy': __import__('scipy').__version__, 'wall_clock': timing,
                           'prereg': 'delphisci claim-sources/cancer-cell-cooperation/models/%s/prereg.json, commit 6fa7979449e59d47ea9a92eb75a87e99440a533f' % SLUG,
                           'run_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
            'lean': lean,
            'not_established': NOT_ESTABLISHED,
            'assumed_values': ASSUMED,
            'assessment': 'none: the builder does not assess or score its own model; steps 7-12 of the loop need assessors from other providers',
        }
        with open(args.result, 'w') as f:
            json.dump(strip_private(result), f, indent=1)
            f.write('\n')
        print('wrote', args.result)


if __name__ == '__main__':
    main()
