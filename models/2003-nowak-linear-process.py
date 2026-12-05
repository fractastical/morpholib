#!/usr/bin/env python3
"""
2003 — Nowak, Michor & Iwasa: the linear process of somatic evolution
=====================================================================

Source of the model
    Nowak MA, Michor F, Iwasa Y (2003) "The linear process of somatic evolution",
    PNAS 100(25):14966-14969, doi:10.1073/pnas.2535419100, PMC299861.
    The paper has no reuse licence. It was read on the free PubMed Central page and is
    restated here; no text or figure of it is copied. Equation numbers below are the paper's
    (its four numbered equations are in the Appendix); "text" means the main text.

What this program does
    1. Exact values: fixation probability and mean time to fixation in the well-mixed Moran
       process and in the linear process; the paper's Eq. 1 to 4; its Tables 1 to 3.
    2. Simulation of the same processes, cell by cell, and comparison with the exact values
       (pre-registered criteria A1 to A10).
    3. Recomputation of the paper's printed tables (B1 to B3).
    4. Comparison of what a single line with one stem cell requires of a tissue with measured
       numbers from datasets/nowak-linear-process/reference.json (E1 to E4).
    5. Tests, on its own output, of the two rules pinned in Lean
       (moran-fixation-probability, linear-process-cancels-selection).

Four words kept apart
    PROVED     the two Lean laws (finite recurrences; see the Lean files named in LEAN_LAWS).
    SIMULATED  everything drawn from the random generator here.
    MEASURED   numbers in reference.json with kind "measured" (from the papers named there).
    ASSUMED    values chosen by the builder; each is marked "assumed" where it is defined.

Pre-registration
    delphisci-cancer, claim-sources/cancer-cell-cooperation/models/nowak-linear-process/
    prereg.json, commit ad0b1e39909a208f6e3bb1070f0359a4f7b9e3bf. The defaults below are the
    registered values; any override on the command line is reported in the output as a
    departure from the registration.

Usage
    python models/2003-nowak-linear-process.py              # full registered run
    python models/2003-nowak-linear-process.py --self-test  # deterministic assertions
    python models/2003-nowak-linear-process.py --help       # every parameter has a flag

No import from any other model. Needs numpy, scipy and matplotlib.
"""

import argparse
import csv
import hashlib
import html as html_lib
import itertools
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent
SLUG = "nowak-linear-process"
DATASET_DIR = ROOT / "datasets" / SLUG
MEDIA_DIR = ROOT / "docs" / "media"

# SHA-256 of every file this program loads. A vendored file with another hash is refused.
EXPECTED_SHA256 = {
    # written by the builder; the numbers compared with
    "reference.json": "83a56e1b75ec161a64f2558d9fcd6e7e59968d0325ed5f7042b2eca7bfa0b6c6",
    # CC BY 4.0, Nicholson et al. 2018, PMC5989058 (PMC open-access XML)
    "sources/nicholson2018_pmc5989058.xml": "21837f9a01d1fdc908a73d8edb0a48122bccc986605577ee2b84b29825f577d8",
    # CC BY 3.0, Snippert et al. 2014, PMC3983678 (PMC open-access XML)
    "sources/snippert2014_pmc3983678.xml": "ea37cce66457197c4d24f7106a22c9e1373967fb73690b577635f52c3328deeb",
}
# Files without a redistribution licence: not committed; looked for in the cache directory at
# run time (URLs in SOURCES.json). If absent, the phrases that locate numbers in them are
# reported as "not checked", and the numbers of reference.json are used as recorded.
CACHE_SHA256 = {
    "cache/baker2014_pmc4471679.xml": "7eb4504d9084a2f9396a1c4376387dad9d8ae1d5c75d53418d1bb219ff95ce69",
    "cache/ritsma2014_pmc3964820.xml": "ef2af9bbbea7d1890c6d6125663bf3aa04e9878e7977f933a7ba6907cdbbf1bb",
    "cache/nowak2003_pmc299861.html": "a8d9b4f7e6cab4c1ea5d311db5866059a7b417f8df1eea2855318bca91da83d0",
}

LEAN_LAWS = {
    "moran-fixation-probability":
        "delphisci-cancer: claim-sources/cancer-cell-cooperation/lean/MoranFixation.lean, "
        "theorem Delphi.LeanBio.Cancer.MoranFixation.moran_fixation",
    "linear-process-cancels-selection":
        "delphisci-cancer: claim-sources/cancer-cell-cooperation/lean/LinearProcess.lean, "
        "theorem Delphi.LeanBio.Cancer.LinearProcess.linear_process_cancels_selection",
}


# ════════════════════════════════════════════════════════════════════════════
# Files
# ════════════════════════════════════════════════════════════════════════════

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


class ChangedFile(Exception):
    pass


def verify_bytes(name, data, expected):
    """Refuse data whose SHA-256 is not the recorded one."""
    got = sha256_bytes(data)
    if got != expected:
        raise ChangedFile(f"{name}: SHA-256 {got} is not the recorded {expected}; refusing to use it")
    return data


def load_verified(dataset_dir, rel):
    path = Path(dataset_dir) / rel
    return verify_bytes(rel, path.read_bytes(), EXPECTED_SHA256[rel])


def plain_text(data):
    """Markup removed, entities decoded, white space collapsed: for locating a phrase."""
    t = data.decode("utf8", "replace")
    t = re.sub(r"<[^>]+>", "", t)
    t = html_lib.unescape(t)
    return re.sub(r"\s+", " ", t)


def load_sources(dataset_dir):
    """Vendored files (must match their hash) and cached files (used only if they match)."""
    texts, report = {}, []
    for rel in EXPECTED_SHA256:
        if rel == "reference.json":
            continue
        texts[rel] = plain_text(load_verified(dataset_dir, rel))
        report.append({"file": rel, "status": "vendored, SHA-256 verified"})
    for rel, expected in CACHE_SHA256.items():
        path = Path(dataset_dir) / rel
        if not path.exists():
            report.append({"file": rel, "status": "not in cache (not redistributable; URL in SOURCES.json)"})
            continue
        data = path.read_bytes()
        if sha256_bytes(data) != expected:
            report.append({"file": rel, "status": "in cache but SHA-256 differs from the recorded one: not used"})
            continue
        texts[rel] = plain_text(data)
        report.append({"file": rel, "status": "cached, SHA-256 verified"})
    return texts, report


# ════════════════════════════════════════════════════════════════════════════
# Exact values
# ════════════════════════════════════════════════════════════════════════════

def moran_p_up(r, N, i):
    # Moran step, text before Fig. 1a (written out in model.md section 2): a cell divides with
    # probability proportional to its reproductive rate, a uniformly random cell is removed.
    return (r * i / (r * i + N - i)) * ((N - i) / N)


def moran_p_down(r, N, i):
    return ((N - i) / (r * i + N - i)) * (i / N)


def moran_fix_sum_form(r, N, i=1):
    # Lean law moran-fixation-probability, `closedForm`: x_i = sum_{k<i} r^-k / sum_{k<N} r^-k.
    q = 1.0 / r
    return math.fsum(q ** k for k in range(i)) / math.fsum(q ** k for k in range(N))


def moran_rho(r, N, i=1):
    # Paper, paragraph after Fig. 1: rho = (1 - 1/s)/(1 - 1/s^N); 1/N for a neutral mutant.
    if r == 1:
        return i / N
    return (1.0 - r ** (-i)) / (1.0 - r ** (-N))


def moran_solve_recurrence(r, N):
    """The fixation probabilities x_0..x_N obtained by solving the first-step equations as a
    linear system, without using the closed form (numerical counterpart of uniqueness)."""
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    A[0, 0] = 1.0
    A[N, N] = 1.0
    b[N] = 1.0
    for i in range(1, N):
        pu, pd = moran_p_up(r, N, i), moran_p_down(r, N, i)
        A[i, i] = pu + pd
        A[i, i + 1] = -pu
        A[i, i - 1] = -pd
    return np.linalg.solve(A, b)


def moran_recurrence_residual(x, r, N):
    """Largest violation of x_0 = 0, x_N = 1 and the interior first-step equation."""
    res = [abs(x[0]), abs(x[N] - 1.0)]
    for i in range(1, N):
        pu, pd = moran_p_up(r, N, i), moran_p_down(r, N, i)
        res.append(abs((pu + pd) * x[i] - pu * x[i + 1] - pd * x[i - 1]))
    return max(res)


def moran_times(r, N):
    """Mean number of steps from one mutant: to absorption, and to fixation given fixation.
    Not in the paper; first-step analysis on the same chain (model.md, I1).
    Conditional time: g_i = x_i E[T | fixation, start i] solves
    (pu+pd) g_i = x_i + pu g_{i+1} + pd g_{i-1}, g_0 = g_N = 0."""
    if N == 1:
        return 0.0, 0.0
    x = np.array([moran_rho(r, N, i) for i in range(N + 1)])
    n = N - 1
    A = np.zeros((n, n))
    for i in range(1, N):
        pu, pd = moran_p_up(r, N, i), moran_p_down(r, N, i)
        A[i - 1, i - 1] = pu + pd
        if i + 1 < N:
            A[i - 1, i] = -pu
        if i - 1 > 0:
            A[i - 1, i - 2] = -pd
    t = np.linalg.solve(A, np.ones(n))
    g = np.linalg.solve(A, x[1:N])
    return float(t[0]), float(g[0] / x[1])


def linear_fix_steps(r, N):
    # Linear process, mutant in the stem position: the mutants occupy the first i positions and
    # i grows by one each time a mutant divides (probability r i/(r i + N - i)); model.md, I2.
    return math.fsum((r * i + N - i) / (r * i) for i in range(1, N))


def harmonic(n):
    return math.fsum(1.0 / i for i in range(1, n + 1))


def eq1_rho(r1, r2, a2, N):
    # Eq. 1: rho = 1/[1 + sum_{k=1}^{N-1} s^-k prod_{i=1}^{k} (1 - i/N)], s = r2/(r1 a2 N).
    # Limit a2 -> 0: rho = 1 (the stem mutant always fixes).
    if a2 == 0:
        return 1.0
    s = r2 / (r1 * a2 * N)
    total, prod = 1.0, 1.0
    for k in range(1, N):
        prod *= (1.0 - k / N) / s
        total += prod
    return 1.0 / total


def eq2_chain_rho(r1, r2, a2, N):
    # Eq. 2: P(i -> i+1) = b_i p_i, P(i -> i-1) = (1 - b_i)(1 - p_i),
    # b_i = r2 i/[r1 (N - i) + r2 i], p_i = 1/(1 + a2 i). Solved as a linear system.
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    A[0, 0] = A[N, N] = 1.0
    b[N] = 1.0
    for i in range(1, N):
        bi = r2 * i / (r1 * (N - i) + r2 * i)
        pi = 1.0 / (1.0 + a2 * i)
        up, down = bi * pi, (1 - bi) * (1 - pi)
        A[i, i] = up + down
        A[i, i + 1] = -up
        A[i, i - 1] = -down
        if up + down == 0:
            A[i, i] = 1.0
    return float(np.linalg.solve(A, b)[1])


def moran_death_s(r1, r2, a1, a2, N):
    # Text after the definition of apoptosis, and Table 2 legend:
    # s = [r2/(1 + a2 N)]/[r1/(1 + a1 N)].
    return (r2 / (1 + a2 * N)) / (r1 / (1 + a1 * N))


def eq3_first_branch(N, u1, u2, rho, t, tau=1.0):
    # Eq. 3, N < 1/sqrt(u2): P = 1 - [N u2 rho e^{-u1 t/tau} - u1 e^{-N u2 rho t/tau}]/(N u2 rho - u1),
    # written with expm1 so that small values are not lost to cancellation.
    a = N * u2 * rho
    return (-a * math.expm1(-u1 * t / tau) + u1 * math.expm1(-a * t / tau)) / (a - u1)


def eq3_second_branch(N, u1, u2, rho, t, tau=1.0):
    # Eq. 3, N > 1/sqrt(u2): P = 1 - exp(-N u1 sqrt(u2 rho) t/tau).
    return -math.expm1(-N * u1 * math.sqrt(u2 * rho) * t / tau)


def eq4(u1, u2, t, tau0=1.0):
    # Eq. 4: P = 1 - [u2 e^{-u1 t/(2 tau0)} - u1 e^{-u2 t/(2 tau0)}]/(u2 - u1), via expm1.
    x = t / (2.0 * tau0)
    return (-u2 * math.expm1(-u1 * x) + u1 * math.expm1(-u2 * x)) / (u2 - u1)


def stem_pool_rho(r, N, Ns, origin):
    # Builder's variant (assumed; model.md I5): the pool is a Moran process on Ns cells.
    return moran_rho(r, Ns) if origin == "pool" else 0.0


def r_star(N):
    # Derived here (model.md I3): fitness at which N rho(r, N) = 1/2, the linear factor.
    return optimize.brentq(lambda r: N * moran_rho(r, N) - 0.5, 1e-6, 1.0 - 1e-9)


def matches_printed(value, printed):
    """True if value, rounded to the number of decimals of the printed string, is that string."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return f"{value:.{decimals}f}" == printed


# ════════════════════════════════════════════════════════════════════════════
# One step of each process (used by the simulations AND by the exact enumeration
# of the self-test, so the enumeration checks the code that is simulated)
# ════════════════════════════════════════════════════════════════════════════

def linear_step(c, k):
    """Linear process (text before Fig. 1b). Row j of c is a compartment, column 0 the stem
    position. The cell in column k[j] divides: columns <= k keep their content, each later
    column takes the former content of the column before it, the last content is lost."""
    N = c.shape[1]
    cols = np.arange(N)[None, :]
    return np.take_along_axis(c, cols - (cols > k[:, None]), axis=1)


def linear_step_with_death(c, k, last_dies, d):
    """Linear process with premature cell death (text on apoptosis; Appendix, Eq. 2).
    The cell in column k divides. If last_dies, the last cell is lost (the plain linear step).
    Otherwise the cell in column d of the configuration BEFORE the step dies and the cells
    after it close the gap. ASSUMED (the paper does not fix it): parent and dying cell are
    drawn from the same configuration; if they are the same cell, nothing changes."""
    N = c.shape[1]
    cols = np.arange(N)[None, :]
    # after the division the row has N + 1 cells: L[m] = c[m - (m > k)]; delete one of them
    delete = np.where(last_dies, N, np.where(d <= k, d, d + 1))
    m = cols + (cols >= delete[:, None])
    return np.take_along_axis(c, m - (m > k[:, None]), axis=1)


def stem_pool_step(c, k, d, Ns):
    """Builder's stem-pool variant (ASSUMED, not in the paper; model.md section 2). Columns
    < Ns are a pool without order, the rest a line. A dividing line cell (k >= Ns) makes the
    linear step. A dividing pool cell keeps one daughter in its place; the other takes the
    place of pool cell d (uniform over the pool); the displaced cell (the daughter itself if
    d == k) enters the first line position and pushes the line along."""
    N = c.shape[1]
    rows = np.arange(c.shape[0])
    in_pool = k < Ns
    new_line = linear_step(c, k)
    new_pool = c.copy()
    if Ns < N:
        new_pool[:, Ns + 1:] = c[:, Ns:N - 1]
        new_pool[:, Ns] = c[rows, d]
    new_pool[rows, d] = c[rows, k]
    return np.where(in_pool[:, None], new_pool, new_line)


def well_mixed_step(c, k, d):
    """BROKEN VARIANT of the linear step, for the self-test only: the second daughter replaces
    the cell in a uniformly random column d, the stem position included. This is a well-mixed
    compartment written on a row; the linear law must FAIL on it."""
    new = c.copy()
    rows = np.arange(c.shape[0])
    new[rows, d] = c[rows, k]
    return new


def choose_weighted(w, rng):
    """One column index per row, with probability proportional to the row's weights."""
    cw = np.cumsum(w, axis=1)
    u = rng.random(w.shape[0]) * cw[:, -1]
    return np.minimum((cw <= u[:, None]).sum(axis=1), w.shape[1] - 1)


# ════════════════════════════════════════════════════════════════════════════
# Simulations
# ════════════════════════════════════════════════════════════════════════════

def sim_moran(r, N, n, rng, i0=1):
    """n independent Moran chains from i0 mutants, run to absorption.
    Returns (fixed, steps). The number of cells is N at every step by construction; the number
    of mutants is checked to stay within 0..N."""
    i = np.full(n, i0, dtype=np.int64)
    steps = np.zeros(n, dtype=np.int64)
    active = np.flatnonzero((i > 0) & (i < N))
    while active.size:
        ia = i[active]
        w = r * ia + (N - ia)
        pu = (r * ia / w) * ((N - ia) / N)
        pd = ((N - ia) / w) * (ia / N)
        u = rng.random(active.size)
        ia = ia + (u < pu) - ((u >= pu) & (u < pu + pd))
        i[active] = ia
        steps[active] += 1
        active = active[(ia > 0) & (ia < N)]
    assert i.min() >= 0 and i.max() <= N
    return i == N, steps


def sim_line(c0, fitness, rng, death=None, pool=None):
    """Configuration-level simulation of rows of cells to absorption (all cells of one type).
    c0: (n, N) array of cell types (0 wild type, 1 mutant). fitness[type] = reproductive rate.
    death: None, or death rates per type (a1, a2) for the process with premature death.
    pool: None, or the number of stem cells of the stem-pool variant.
    Returns dict: mutant (final type), steps, stem_divisions, stem_changed (plain process)."""
    n, N = c0.shape
    fitness = np.asarray(fitness, dtype=float)
    out_type = np.zeros(n, dtype=np.uint8)
    steps = np.zeros(n, dtype=np.int64)
    stem_div = np.zeros(n, dtype=np.int64)
    stem_changed = np.zeros(n, dtype=bool)
    c = c0.astype(np.uint8).copy()
    idx = np.arange(n)
    s = c.sum(axis=1)
    done = (s == 0) | (s == N)
    out_type[idx[done]] = c[done, 0]
    c, idx = c[~done], idx[~done]
    while idx.size:
        k = choose_weighted(fitness[c], rng)
        if pool is not None:
            new = stem_pool_step(c, k, rng.integers(0, pool, size=idx.size), pool)
        elif death is not None:
            a = np.asarray(death, dtype=float)[c]
            # probability that the last cell is the one lost: p = 1/(1 + a1 N1 + a2 N2)
            last = rng.random(idx.size) < 1.0 / (1.0 + a.sum(axis=1))
            new = linear_step_with_death(c, k, last, choose_weighted(a, rng))
        else:
            new = linear_step(c, k)
            stem_changed[idx] |= new[:, 0] != c[:, 0]
            stem_div[idx] += k == 0
        assert new.shape[1] == N  # conservation: N cells in every compartment
        c = new
        steps[idx] += 1
        s = c.sum(axis=1)
        done = (s == 0) | (s == N)
        if done.any():
            out_type[idx[done]] = c[done, 0]
            c, idx = c[~done], idx[~done]
    return {"mutant": out_type == 1, "steps": steps, "stem_divisions": stem_div, "stem_changed": stem_changed}


def sim_line_mutation(N, n_comp, n_steps, fitness, mut_per_daughter, rng):
    """Linear process with mutation, n_comp compartments, a fixed number of steps.
    Types 0, 1, ...; each daughter of a cell of type t is of type t + 1 with probability
    mut_per_daughter[t] (the paper: each daughter mutated with probability u/2, text before
    'linear array process'). Returns the mask of compartments whose cells are all of the top type."""
    fitness = np.asarray(fitness, dtype=float)
    mut = np.asarray(mut_per_daughter, dtype=float)
    top = len(fitness) - 1
    c = np.zeros((n_comp, N), dtype=np.uint8)
    rows = np.arange(n_comp)
    for _ in range(n_steps):
        k = choose_weighted(fitness[c], rng)
        parent = c[rows, k]
        new = linear_step(c, k)
        p = mut[parent]
        new[rows, k] = parent + (rng.random(n_comp) < p)
        ok = k + 1 < N
        second = parent + (rng.random(n_comp) < p)
        new[rows[ok], k[ok] + 1] = second[ok]
        c = new
    assert c.shape == (n_comp, N) and c.max() <= top
    return (c == top).all(axis=1)


def sim_moran_mutation(N, n_comp, n_steps, fitness, mut_per_division, rng):
    """Moran process with mutation, as counts per type. One step: a parent is drawn in
    proportion to reproductive rate; its offspring is of the next type with probability
    mut_per_division[type] (the paper: mutants are produced at rate N u per generation); a
    uniformly random cell is replaced by the offspring. Returns the mask of compartments whose
    cells are all of the top type."""
    fitness = np.asarray(fitness, dtype=float)
    mut = np.asarray(mut_per_division, dtype=float)
    K = len(fitness)
    cnt = np.zeros((n_comp, K), dtype=np.int64)
    cnt[:, 0] = N
    rows = np.arange(n_comp)
    for _ in range(n_steps):
        parent = choose_weighted(cnt * fitness[None, :], rng)
        child = parent + (rng.random(n_comp) < mut[parent])
        dead = choose_weighted(cnt.astype(float), rng)
        cnt[rows, child] += 1
        cnt[rows, dead] -= 1
    assert (cnt.sum(axis=1) == N).all() and cnt.min() >= 0  # conservation
    return cnt[:, K - 1] == N


# ════════════════════════════════════════════════════════════════════════════
# Exact enumeration of small compartments (self-test and Lean-rule tests)
# ════════════════════════════════════════════════════════════════════════════

def _row(cfg):
    return np.array([cfg], dtype=np.uint8)


def transitions(cfg, fitness, kind, death=None, pool=None):
    """All (probability, next configuration) pairs of one step from cfg, built with the SAME
    step functions the simulations use."""
    N = len(cfg)
    w = np.array([fitness[t] for t in cfg], dtype=float)
    W = w.sum()
    out = []
    for k in range(N):
        pk = w[k] / W
        ka = np.array([k])
        if kind == "linear":
            out.append((pk, tuple(linear_step(_row(cfg), ka)[0])))
        elif kind == "death":
            a = np.array([death[t] for t in cfg], dtype=float)
            p_last = 1.0 / (1.0 + a.sum())
            out.append((pk * p_last, tuple(linear_step_with_death(_row(cfg), ka, np.array([True]), np.array([0]))[0])))
            for d in range(N):
                if a[d] > 0:
                    out.append((pk * (1 - p_last) * a[d] / a.sum(),
                                tuple(linear_step_with_death(_row(cfg), ka, np.array([False]), np.array([d]))[0])))
        elif kind == "pool":
            for d in range(pool):
                out.append((pk / pool, tuple(stem_pool_step(_row(cfg), ka, np.array([d]), pool)[0])))
        elif kind == "well-mixed":
            for d in range(N):
                out.append((pk / N, tuple(well_mixed_step(_row(cfg), ka, np.array([d]))[0])))
        else:
            raise ValueError(kind)
    return out


def exact_chain(N, fitness, kind, death=None, pool=None):
    """Fixation probability h and mean absorption time t for every configuration of N cells of
    two types, by solving the first-step equations of the enumerated chain."""
    states = list(itertools.product((0, 1), repeat=N))
    index = {s: j for j, s in enumerate(states)}
    all0, all1 = (0,) * N, (1,) * N
    n = len(states)
    A = np.eye(n)
    bh = np.zeros(n)
    bt = np.zeros(n)
    bh[index[all1]] = 1.0
    for s in states:
        if s in (all0, all1):
            continue
        j = index[s]
        bt[j] = 1.0
        total = 0.0
        for p, s2 in transitions(s, fitness, kind, death, pool):
            A[j, index[s2]] -= p
            total += p
        assert abs(total - 1.0) < 1e-12  # the probabilities of one step sum to one
    h = np.linalg.solve(A, bh)
    t = np.linalg.solve(A, bt)
    return {s: float(h[index[s]]) for s in states}, {s: float(t[index[s]]) for s in states}


def single(N, j):
    return tuple(1 if i == j else 0 for i in range(N))


def linear_law_holds(h, N, r, tol=1e-9):
    """The statements of Lean law linear-process-cancels-selection, tested on a table h of
    fixation probabilities of all configurations: parts (2) to (6) of the theorem."""
    part23 = all(abs(v - (1.0 if cfg[0] == 1 else 0.0)) <= tol for cfg, v in h.items())
    random_mutant = math.fsum(h[single(N, j)] for j in range(N)) / N
    part45 = abs(random_mutant - 1.0 / N) <= tol and random_mutant <= 1.0 / N + tol
    part6 = (random_mutant < moran_rho(r, N)) if (r > 1 and N >= 2) else True
    return part23 and part45 and part6


def washout_holds(N, length):
    """Lean `washout`, exhaustively for N cells: for every configuration and every sequence of
    dividing positions of the given length, the stem position never changes, and whenever the
    stem cell has divided N - 1 times the compartment has the stem's type."""
    for cfg in itertools.product((0, 1), repeat=N):
        for ks in itertools.product(range(N), repeat=length):
            c = _row(cfg)
            for k in ks:
                c = linear_step(c, np.array([k]))
                if c[0, 0] != cfg[0]:
                    return False
            if ks.count(0) >= N - 1 and not (c[0] == cfg[0]).all():
                return False
    return True


# ════════════════════════════════════════════════════════════════════════════
# Criteria
# ════════════════════════════════════════════════════════════════════════════

def binom_p(k, n, p):
    """Two-sided exact binomial p-value of k successes in n trials under probability p."""
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return float(stats.binomtest(int(k), int(n), p).pvalue)


def se_mean(x):
    return float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


class Run:
    """Collects criteria, metric rows and timings."""

    def __init__(self, args):
        self.a = args
        self.criteria = {}
        self.rows = []
        self.timing = {}
        self.data = {}

    def row(self, criterion, item, ref, ref_kind, val, val_kind, tol, passed, note=""):
        residual = (val - ref) if isinstance(ref, (int, float)) and isinstance(val, (int, float)) else ""
        self.rows.append({"criterion": criterion, "item": item, "reference_value": ref,
                          "reference_kind": ref_kind, "model_value": val, "model_kind": val_kind,
                          "residual": residual, "tolerance": tol, "passed": passed, "note": note})

    def done(self, cid, passed, n_pass, n_total, summary, extra=None):
        self.criteria[cid] = {"passed": passed, "cells_passed": n_pass, "cells_total": n_total,
                              "summary": summary}
        if extra:
            self.criteria[cid].update(extra)
        print(f"[{cid}] {'PASS' if passed is True else ('FAIL' if passed is False else str(passed))} "
              f"({n_pass}/{n_total}) {summary}", flush=True)


def rng_for(args, label):
    """One generator per criterion, all derived from the single seed (default 2003)."""
    return np.random.default_rng([args.seed, int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)])


def crit_A1_A2(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A1")
    cells, n_ok, t_cells, t_ok, not_eval = [], 0, 0, 0, []
    for N in a.n_grid:
        for r in a.r_grid:
            fixed, steps = sim_moran(r, N, a.n_moran, rng)
            k = int(fixed.sum())
            rho = moran_rho(r, N)
            p = binom_p(k, a.n_moran, rho)
            ok = p >= a.p_min
            n_ok += ok
            _, t_cond = moran_times(r, N)
            cell = {"r": r, "N": N, "n": a.n_moran, "fixations": k, "simulated": k / a.n_moran,
                    "exact": rho, "binomial_p": p, "passed": bool(ok), "exact_steps_given_fixation": t_cond}
            run.row("A1", f"Moran fixation probability r={r} N={N}", rho, "proved formula (Lean)",
                    k / a.n_moran, "simulated", f"binomial p >= {a.p_min} (p = {p:.4g})", bool(ok))
            if k >= a.a2_min_fixations:
                m, se = float(steps[fixed].mean()), se_mean(steps[fixed])
                ok2 = abs(m - t_cond) <= a.se_mult * se
                t_cells += 1
                t_ok += ok2
                cell.update({"sim_steps_given_fixation": m, "se": se, "time_passed": bool(ok2)})
                run.row("A2", f"Moran mean steps to fixation given fixation r={r} N={N}", t_cond,
                        "exact (first-step linear system; not proved in Lean)", m, "simulated",
                        f"{a.se_mult} SE = {a.se_mult * se:.4g}", bool(ok2))
            else:
                not_eval.append({"r": r, "N": N, "fixations": k})
                cell["time_passed"] = None
            cells.append(cell)
    run.data["A1"] = cells
    run.done("A1", n_ok == len(cells), n_ok, len(cells),
             f"Moran fixation probability, n = {a.n_moran} per cell, binomial p >= {a.p_min}; "
             f"smallest p = {min(c['binomial_p'] for c in cells):.4g}")
    run.done("A2", t_ok == t_cells, t_ok, t_cells,
             f"Moran mean steps to fixation within {a.se_mult} SE; not evaluated (fewer than "
             f"{a.a2_min_fixations} fixations): {not_eval}", {"not_evaluated": not_eval})
    run.timing["A1-A2"] = time.time() - t0


def crit_A3_A4(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A3")
    cells, exceptions, n_runs, t_ok, law_bad = [], 0, 0, 0, 0
    for N in a.n_grid:
        for r in list(a.r_grid) + [a.r_extra_linear]:
            j = np.repeat(np.arange(N), a.n_linear_per_position)
            c0 = np.zeros((j.size, N), dtype=np.uint8)
            c0[np.arange(j.size), j] = 1
            res = sim_line(c0, [1.0, r], rng)
            stem = j == 0
            exc = int((~res["mutant"][stem]).sum() + res["mutant"][~stem].sum())
            exceptions += exc
            n_runs += j.size
            # Lean `washout` on the simulated runs: stem never changes; absorbed no later than
            # the (N-1)th division of the stem cell
            law_bad += int(res["stem_changed"].sum() + (res["stem_divisions"] > N - 1).sum())
            st = res["steps"][stem]
            exact = linear_fix_steps(r, N)
            m, se = float(st.mean()), se_mean(st)
            ok = abs(m - exact) <= a.se_mult * se
            t_ok += ok
            cells.append({"r": r, "N": N, "runs_per_position": a.n_linear_per_position,
                          "fixed_from_stem": int(res["mutant"][stem].sum()), "runs_from_stem": int(stem.sum()),
                          "fixed_from_other": int(res["mutant"][~stem].sum()), "runs_from_other": int((~stem).sum()),
                          "max_stem_divisions": int(res["stem_divisions"].max()),
                          "exact_steps": exact, "sim_steps": m, "se": se, "time_passed": bool(ok)})
            run.row("A3", f"linear fixations from stem position r={r} N={N}", int(stem.sum()),
                    "proved (Lean): all", int(res["mutant"][stem].sum()), "simulated", "exact count", exc == 0)
            run.row("A3", f"linear fixations from non-stem positions r={r} N={N}", 0,
                    "proved (Lean): none", int(res["mutant"][~stem].sum()), "simulated", "exact count", exc == 0)
            run.row("A4", f"linear mean steps to fixation from stem r={r} N={N}", exact,
                    "exact (sum formula; not proved in Lean)", m, "simulated",
                    f"{a.se_mult} SE = {a.se_mult * se:.4g}", bool(ok))
    run.data["A3"] = cells
    run.data["A3_law_violations"] = law_bad
    run.done("A3", exceptions == 0, len(cells) - sum(1 for c in cells if c["fixed_from_other"] or
             c["fixed_from_stem"] != c["runs_from_stem"]), len(cells),
             f"linear process, {n_runs} runs: {exceptions} exceptions to 'stem mutant always fixes, "
             f"other mutants never'", {"runs": n_runs, "exceptions": exceptions})
    run.done("A4", t_ok == len(cells), t_ok, len(cells),
             f"linear mean steps to fixation from the stem position within {a.se_mult} SE of the sum formula")
    run.timing["A3-A4"] = time.time() - t0


def crit_A5(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A5")
    cells, n_ok = [], 0
    for N in a.n_grid:
        for r in a.a5_r:
            j = rng.integers(0, N, size=a.n_linear_random)
            c0 = np.zeros((j.size, N), dtype=np.uint8)
            c0[np.arange(j.size), j] = 1
            res = sim_line(c0, [1.0, r], rng)
            k = int(res["mutant"].sum())
            p = binom_p(k, j.size, 1.0 / N)
            ok = p >= a.p_min
            below = None
            if r > 1 and "A1" in run.data:
                moran_sim = [c["simulated"] for c in run.data["A1"] if c["r"] == r and c["N"] == N]
                if moran_sim:
                    below = k / j.size < moran_sim[0]
                    ok = ok and below
                    run.row("A5", f"linear random mutant below simulated Moran r={r} N={N}", moran_sim[0],
                            "simulated (A1)", k / j.size, "simulated", "strictly below", bool(below))
            n_ok += ok
            cells.append({"r": r, "N": N, "n": int(j.size), "fixations": k, "simulated": k / j.size,
                          "exact": 1.0 / N, "binomial_p": p, "below_simulated_moran": below, "passed": bool(ok)})
            run.row("A5", f"linear fixation probability of a uniformly random mutant r={r} N={N}", 1.0 / N,
                    "proved (Lean): pi(stem) = 1/N", k / j.size, "simulated",
                    f"binomial p >= {a.p_min} (p = {p:.4g})", bool(p >= a.p_min))
    run.data["A5"] = cells
    run.done("A5", n_ok == len(cells), n_ok, len(cells),
             f"linear process, uniformly random start, n = {a.n_linear_random}: binomial p >= {a.p_min} "
             f"against 1/N, and below the simulated Moran fraction for r > 1")
    run.timing["A5"] = time.time() - t0


def within(sim, exact, se_factor, rel, se_mult):
    tol = max(rel * abs(exact), se_mult * se_factor)
    return abs(sim - exact) <= tol, tol


def crit_A6(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A6")
    N, u, T = a.a6_N, a.a6_u, a.a6_generations
    n_steps = int(round(T * N))  # one generation = N steps
    cells, n_ok = [], 0
    for r in a.a6_r:
        for arch in ("linear", "moran"):
            if arch == "linear":
                # paper, text: each daughter of a wild-type cell is mutated with probability u/2
                fixed = sim_line_mutation(N, a.a6_compartments, n_steps, [1.0, r], [u / 2.0, 0.0], rng)
                exact = 0.5  # P(t) = u t/(2 tau_0), text; factor 1/2 for tau_0 = 1
            else:
                fixed = sim_moran_mutation(N, a.a6_compartments, n_steps, [1.0, r], [u, 0.0], rng)
                exact = N * moran_rho(r, N)  # P(t) = 1 - exp(-N u rho t), text after Fig. 1
            f = float(fixed.mean())
            factor = -math.log1p(-f) / (u * T)
            se_f = math.sqrt(f * (1 - f) / fixed.size)
            se_factor = se_f / ((1 - f) * u * T)
            ok, tol = within(factor, exact, se_factor, a.a6_rel, a.se_mult)
            n_ok += ok
            cells.append({"architecture": arch, "r": r, "N": N, "u": u, "generations": T,
                          "compartments": int(fixed.size), "fraction_fixed": f, "factor_simulated": factor,
                          "factor_formula": exact, "se": se_factor, "tolerance": tol, "passed": bool(ok)})
            run.row("A6", f"{arch} one-hit factor of u t, r={r} N={N}", exact, "paper formula", factor,
                    "simulated (u assumed)", f"max({a.a6_rel:.0%}, {a.se_mult} SE) = {tol:.4g}", bool(ok))
    run.data["A6"] = cells
    run.done("A6", n_ok == len(cells), n_ok, len(cells),
             f"one-hit accumulation, {a.a6_compartments} compartments, N = {N}, u = {u} (assumed), "
             f"{T} generations; failed cells: "
             f"{[(c['architecture'], c['r'], round(c['factor_simulated'], 4), round(c['factor_formula'], 4)) for c in cells if not c['passed']]}")
    run.timing["A6"] = time.time() - t0


def crit_A7(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A7")
    cells, n_ok = [], 0
    r1, r2 = 1.0, a.a7_ratio
    for N in a.n_grid:
        for a2N in a.a7_a2N:
            a2 = a2N / N
            c0 = np.zeros((a.a7_n, N), dtype=np.uint8)
            c0[:, 0] = 1
            res = sim_line(c0, [r1, r2], rng, death=[0.0, a2])
            k = int(res["mutant"].sum())
            exact = eq1_rho(r1, r2, a2, N)
            p = binom_p(k, a.a7_n, exact)
            ok = p >= a.p_min
            n_ok += ok
            cells.append({"N": N, "a2N": a2N, "n": a.a7_n, "fixations": k, "simulated": k / a.a7_n,
                          "eq1": exact, "eq2_chain": eq2_chain_rho(r1, r2, a2, N), "binomial_p": p, "passed": bool(ok)})
            run.row("A7", f"linear with premature death of mutants, stem mutant, a2N={a2N} N={N}", exact,
                    "paper formula (Eq. 1)", k / a.a7_n, "simulated", f"binomial p >= {a.p_min} (p = {p:.4g})", bool(ok))
    run.data["A7"] = cells
    run.done("A7", n_ok == len(cells), n_ok, len(cells),
             f"Eq. 1 against configuration-level simulation, n = {a.a7_n}; smallest p = "
             f"{min(c['binomial_p'] for c in cells):.4g}")
    run.timing["A7"] = time.time() - t0


def crit_A8(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A8")
    N, r = a.a8_N, a.a8_r
    j = rng.integers(0, N, size=a.a8_n)
    c0 = np.zeros((a.a8_n, N), dtype=np.uint8)
    c0[np.arange(a.a8_n), j] = 1
    res = sim_line(c0, [1.0, r], rng, death=[a.a8_a, a.a8_a])
    f = float(res["mutant"].mean())
    exact = moran_rho(r, N)
    se = math.sqrt(f * (1 - f) / a.a8_n)
    ok, tol = within(f, exact, se, a.a8_rel, a.se_mult)
    run.data["A8"] = {"N": N, "r": r, "a1": a.a8_a, "a2": a.a8_a, "n": a.a8_n, "simulated": f,
                      "moran": exact, "se": se, "tolerance": tol, "passed": bool(ok)}
    run.row("A8", f"high-death limit a1=a2={a.a8_a}, r={r} N={N}, random start", exact,
            "paper statement (limit) with the proved Moran value", f, "simulated",
            f"max({a.a8_rel:.0%}, {a.se_mult} SE) = {tol:.4g}", bool(ok))
    run.done("A8", bool(ok), int(ok), 1, f"high-death limit: simulated {f:.5f}, Moran value {exact:.5f}, tolerance {tol:.4g}")
    run.timing["A8"] = time.time() - t0


def crit_A9(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A9")
    cells = []
    # linear, two hits: first hit neutral, double mutant of fitness r (Eq. 4, tau_0 = 1)
    N, u1, u2, T = a.a9_lin_N, a.a9_lin_u1, a.a9_lin_u2, a.a9_lin_generations
    fixed = sim_line_mutation(N, a.a9_compartments, int(round(T * N)), [1.0, 1.0, a.a9_r],
                              [u1 / 2.0, u2 / 2.0, 0.0], rng)
    f = float(fixed.mean())
    exact = eq4(u1, u2, T, 1.0)
    se = math.sqrt(f * (1 - f) / fixed.size)
    ok, tol = within(f, exact, se, a.a9_rel, a.se_mult)
    cells.append({"architecture": "linear", "N": N, "u1": u1, "u2": u2, "r": a.a9_r, "generations": T,
                  "compartments": int(fixed.size), "simulated": f, "formula": exact, "formula_name": "Eq. 4",
                  "se": se, "tolerance": tol, "passed": bool(ok)})
    run.row("A9", f"linear two-hit fraction fixed N={N} u1={u1} u2={u2} T={T}", exact, "paper formula (Eq. 4)",
            f, "simulated (u1, u2 assumed)", f"max({a.a9_rel:.0%}, {a.se_mult} SE) = {tol:.4g}", bool(ok))
    # Moran, two hits, first branch of Eq. 3 (N < 1/sqrt(u2))
    N, u1, u2 = a.a9_moran_N, a.a9_moran_u1, a.a9_moran_u2
    rho = moran_rho(a.a9_r, N)
    T = a.a9_moran_T_factor / (N * u2 * rho)
    fixed = sim_moran_mutation(N, a.a9_compartments, int(round(T * N)), [1.0, 1.0, a.a9_r], [u1, u2, 0.0], rng)
    f = float(fixed.mean())
    exact = eq3_first_branch(N, u1, u2, rho, T, 1.0)
    se = math.sqrt(f * (1 - f) / fixed.size)
    ok2, tol = within(f, exact, se, a.a9_rel, a.se_mult)
    cells.append({"architecture": "moran", "N": N, "u1": u1, "u2": u2, "r": a.a9_r, "generations": T,
                  "compartments": int(fixed.size), "simulated": f, "formula": exact,
                  "formula_name": "Eq. 3, first branch", "se": se, "tolerance": tol, "passed": bool(ok2),
                  "first_branch_condition_N_lt_1_over_sqrt_u2": bool(N < 1 / math.sqrt(u2))})
    run.row("A9", f"Moran two-hit fraction fixed N={N} u1={u1} u2={u2} T={T:.1f}", exact,
            "paper formula (Eq. 3, first branch)", f, "simulated (u1, u2 assumed)",
            f"max({a.a9_rel:.0%}, {a.se_mult} SE) = {tol:.4g}", bool(ok2))
    run.data["A9"] = cells
    n_ok = int(ok) + int(ok2)
    run.done("A9", n_ok == 2, n_ok, 2,
             "two hits: " + "; ".join(f"{c['architecture']} simulated {c['simulated']:.4f} vs {c['formula_name']} "
                                      f"{c['formula']:.4f} (tolerance {c['tolerance']:.4f})" for c in cells)
             + ". The tunnelling branch of Eq. 3 is evaluated for Table 3, not simulated.")
    run.timing["A9"] = time.time() - t0


def crit_A10(run):
    a = run.a
    t0 = time.time()
    rng = rng_for(a, "A10")
    N, Ns = a.a10_N, a.a10_Ns
    cells, n_ok = [], 0
    for r in a.a10_r:
        j = np.repeat(np.arange(Ns, N), a.a10_n_line)
        c0 = np.zeros((j.size, N), dtype=np.uint8)
        c0[np.arange(j.size), j] = 1
        res = sim_line(c0, [1.0, r], rng, pool=Ns)
        line_fix = int(res["mutant"].sum())
        c0 = np.zeros((a.a10_n_pool, N), dtype=np.uint8)
        c0[:, 0] = 1
        res = sim_line(c0, [1.0, r], rng, pool=Ns)
        k = int(res["mutant"].sum())
        exact = moran_rho(r, Ns)
        p = binom_p(k, a.a10_n_pool, exact)
        ok = line_fix == 0 and p >= a.p_min
        n_ok += ok
        cells.append({"r": r, "N": N, "Ns": Ns, "line_runs": int(j.size), "line_fixations": line_fix,
                      "pool_runs": a.a10_n_pool, "pool_fixations": k, "pool_simulated": k / a.a10_n_pool,
                      "pool_formula": exact, "binomial_p": p, "passed": bool(ok),
                      "random_cell_formula": Ns / N * exact})
        run.row("A10", f"stem-pool variant, line-origin fixations r={r} N={N} Ns={Ns}", 0,
                "builder's derivation (assumed variant)", line_fix, "simulated", "exact count", line_fix == 0)
        run.row("A10", f"stem-pool variant, pool-origin fixation probability r={r} N={N} Ns={Ns}", exact,
                "builder's derivation (assumed variant) with the proved Moran value", k / a.a10_n_pool,
                "simulated", f"binomial p >= {a.p_min} (p = {p:.4g})", bool(p >= a.p_min))
    run.data["A10"] = cells
    run.done("A10", n_ok == len(cells), n_ok, len(cells),
             f"stem-pool variant N = {N}, N_s = {Ns}: line-origin fixations "
             f"{[c['line_fixations'] for c in cells]}, pool-origin binomial p {[round(c['binomial_p'], 4) for c in cells]}")
    run.timing["A10"] = time.time() - t0


def crit_B(run, ref):
    a = run.a
    t0 = time.time()
    pt = ref["paper_tables"]
    # B1 ── Table 1: Moran factor N rho/tau (tau = 1); linear factor 1/(2 tau_0)
    cells, n_ok = [], 0
    for e in pt["table1"]["moran"]:
        v = e["N"] * moran_rho(e["r"], e["N"])
        ok = matches_printed(v, e["printed"])
        n_ok += ok
        cells.append({"cell": f"Moran r={e['r']} N={e['N']}", "printed": e["printed"], "computed": v, "passed": bool(ok)})
        run.row("B1", f"Table 1 Moran r={e['r']} N={e['N']}", float(e["printed"]), "paper table", v,
                "computed from the formula", "equal after rounding to the printed digits", bool(ok))
    for e in pt["table1"]["linear"]:
        v = 1.0 / (2.0 * e["tau0"])
        ok = matches_printed(v, e["printed"])
        n_ok += ok
        cells.append({"cell": f"linear tau0={e['tau0']}", "printed": e["printed"], "computed": v, "passed": bool(ok)})
        run.row("B1", f"Table 1 linear tau0={e['tau0']}", float(e["printed"]), "paper table", v,
                "computed from the formula", "equal after rounding to the printed digits", bool(ok))
    separate = [{"cell": f"Moran r={e['r']} N={e['N']}", "printed": e["printed"],
                 "computed": e["N"] * moran_rho(e["r"], e["N"]), "note": e["note"]} for e in pt["table1"]["moran_unreadable"]]
    run.data["B1"] = {"cells": cells, "reported_separately": separate}
    run.done("B1", n_ok == len(cells), n_ok, len(cells),
             f"Table 1 recomputed (not blind); reported separately, not counted: {separate}")
    # B2 ── Table 2: Moran N rho(s), s = r2/(r1 (1 + a2 N)); linear rho_Eq1/(2 tau_0)
    cells, n_ok = [], 0
    r1, r2 = 1.0, 2.0  # from the paper (Table 2 legend)
    for e in pt["table2"]["moran"]:
        N = e["N"]
        v = N * moran_rho(moran_death_s(r1, r2, 0.0, e["a2N"] / N, N), N)
        ok = matches_printed(v, e["printed"])
        n_ok += ok
        cells.append({"cell": f"Moran a2N={e['a2N']} N={N}", "printed": e["printed"], "computed": v, "passed": bool(ok)})
        run.row("B2", f"Table 2 Moran a2N={e['a2N']} N={N}", float(e["printed"]), "paper table", v,
                "computed from the formula", "equal after rounding to the printed digits", bool(ok))
    for e in pt["table2"]["linear"]:
        N = e["N"]
        v = eq1_rho(r1, r2, e["a2N"] / N, N) / 2.0
        ok = matches_printed(v, e["printed"])
        n_ok += ok
        cells.append({"cell": f"linear a2N={e['a2N']} N={N}", "printed": e["printed"], "computed": v, "passed": bool(ok)})
        run.row("B2", f"Table 2 linear a2N={e['a2N']} N={N}", float(e["printed"]), "paper table", v,
                "computed from Eq. 1", "equal after rounding to the printed digits", bool(ok))
    run.data["B2"] = {"cells": cells}
    run.done("B2", n_ok == len(cells), n_ok, len(cells),
             f"Table 2 recomputed; cells not reproduced: {[c for c in cells if not c['passed']]}")
    # B3 ── Table 3: M P(t), Eq. 3 and Eq. 4
    par = pt["table3"]["parameters"]
    M, u1, u2, rho = a.M, a.u1, a.u2, a.rho_t3
    assert (par["M"], par["u1"], par["u2"], par["rho"], par["t_years"]) == (1e7, 1e-7, 1e-6, 0.5, 70)
    t = a.years * a.days_per_year  # days; 70 years = 70 x 365.25 days (assumed conversion, registered)
    cells, n_ok = [], 0
    for e in pt["table3"]["moran"]:
        N = e["N"]
        first = N <= 1.0 / math.sqrt(u2)  # N = 1000 taken on the first branch (registered)
        P = eq3_first_branch(N, u1, u2, rho, t, a.tau) if first else eq3_second_branch(N, u1, u2, rho, t, a.tau)
        v = M * P
        printed = float(e["printed"])
        ok = abs(v - printed) <= a.b3_rel * printed
        n_ok += ok
        cell = {"cell": f"Moran N={N}", "branch": "first" if first else "second (tunnelling)", "printed": e["printed"],
                "computed": v, "relative_difference": (v - printed) / printed, "passed": bool(ok),
                "equal_to_printed_digits": matches_printed(v, e["printed"])}
        if not first:
            cell["linearised_second_branch"] = M * N * u1 * math.sqrt(u2 * rho) * t / a.tau
        cells.append(cell)
        run.row("B3", f"Table 3 Moran N={N}", printed, "paper table", v, "computed from Eq. 3",
                f"within {a.b3_rel:.0%}", bool(ok))
    for e in pt["table3"]["linear"]:
        v = M * eq4(u1, u2, t, e["tau0"])
        printed = float(e["printed"])
        ok = abs(v - printed) <= a.b3_rel * printed
        n_ok += ok
        cells.append({"cell": f"linear tau0={e['tau0']}", "printed": e["printed"], "computed": v,
                      "relative_difference": (v - printed) / printed, "passed": bool(ok),
                      "equal_to_printed_digits": matches_printed(v, e["printed"]),
                      "leading_order_u1_u2_t2_over_8": M * u1 * u2 * (t / e["tau0"]) ** 2 / 8.0})
        run.row("B3", f"Table 3 linear tau0={e['tau0']}", printed, "paper table", v, "computed from Eq. 4",
                f"within {a.b3_rel:.0%}", bool(ok))
    run.data["B3"] = {"cells": cells, "t_days": t}
    run.done("B3", n_ok == len(cells), n_ok, len(cells),
             f"Table 3 recomputed (not blind), within {a.b3_rel:.0%}; outside: "
             f"{[(c['cell'], c['printed'], round(c['computed'], 3)) for c in cells if not c['passed']]}; equal to the "
             f"printed digits: {sum(c['equal_to_printed_digits'] for c in cells)}/{len(cells)}")
    # what the builder wrote into the pre-registration as seen: recompute
    by = {c["cell"]: c for c in cells}
    computed = {
        "T3-moran-N100": by["Moran N=100"]["computed"],
        "T3-moran-N1000": by["Moran N=1000"]["computed"],
        "T3-moran-N10000-1-exp": by["Moran N=10000"]["computed"],
        "T3-moran-N10000-linearised": by["Moran N=10000"].get("linearised_second_branch"),
        "T3-linear-tau0-1-eq4": by["linear tau0=1"]["computed"],
        "T3-linear-tau0-1-leading-order": by["linear tau0=1"]["leading_order_u1_u2_t2_over_8"],
        "H_999": harmonic(999), "H_3999": harmonic(3999),
        "E4-bound": a.e4_u * a.e4_age * a.days_per_year / (2.0 * a.e4_tau0),
    }
    seen = []
    for it in ref["seen_at_registration"]["items"]:
        v = computed[it["id"]]
        s = it["stated"]
        txt = repr(s)
        decimals = len(txt.split(".")[1]) if isinstance(s, float) and "e" not in txt else 0
        seen.append({"id": it["id"], "stated_in_prereg": s, "stated_as": it.get("stated_as", "exact to the digits given"),
                     "recomputed": v, "agrees_to_stated_digits": bool(round(v, decimals) == round(s, decimals))})
    run.data["seen_at_registration"] = seen
    run.timing["B"] = time.time() - t0


def crit_E(run, ref, texts):
    a = run.a
    t0 = time.time()
    meas = ref["measured"]
    file_of = {k: (v.get("file") or "").split(" ")[0] for k, v in ref["sources"].items()}
    # locate every number in its source file
    located = []
    for e in meas + ref["context_values"] + ref["paper_tables"]["text_values"]:
        phrases = [p for p in [e.get("locator_phrase")] + e.get("extra_locator_phrases", []) if p]
        f = file_of.get(e["source"], "")
        if not phrases or not f:
            located.append({"id": e["id"], "status": "not checked by the script (cited by claim id or no phrase)"})
        elif f not in texts:
            located.append({"id": e["id"], "status": f"not checked: {f} not available"})
        else:
            missing = [p for p in phrases if p not in texts[f]]
            located.append({"id": e["id"], "status": "found in " + f if not missing else f"NOT FOUND in {f}: {missing}"})
    run.data["located"] = located
    not_found = [x for x in located if x["status"].startswith("NOT FOUND")]

    # E1 ── stem cells per crypt: the single-line premise needs fewer than 2
    e1 = [e for e in meas if e["feeds"] == "E1" and e["independent"]]
    lows = [e["central_low"] for e in e1]
    highs = [e["central_high"] for e in e1]
    if len(e1) < 2:
        v1 = "inconclusive"
    elif all(h < a.e1_threshold for h in highs):
        v1 = "supported"
    elif all(l >= a.e1_threshold for l in lows):
        v1 = "refuted"
    else:
        v1 = "mixed"
    for e in e1:
        run.row("E1", f"{e['quantity']} ({e['species']}, {e['tissue']}; {e['source']})", e["central_low"],
                f"{e['kind']}: {e['how']}", 1, "model premise (one stem cell)", f"premise holds if < {a.e1_threshold}",
                e["central_high"] < a.e1_threshold, f"central estimate {e['central_low']} to {e['central_high']}; n: {e['n']}")
    run.data["E1"] = {"verdict_on_premise": v1, "estimates": [{"id": e["id"], "low": e["central_low"], "high": e["central_high"],
                                                               "species": e["species"]} for e in e1],
                      "listed_not_counted": [e["id"] for e in meas if e["feeds"] == "E1" and not e["independent"]]}
    run.done("E1", v1, sum(h < a.e1_threshold for h in highs), len(e1),
             f"single-stem-cell premise {v1.upper()}: central estimates of stem cells per crypt "
             f"{[(e['id'], e['central_low'], e['central_high']) for e in e1]}; premise needs < {a.e1_threshold}")

    # E2 ── fate of stem-cell clones
    e2 = {e["id"]: e for e in meas if e["feeds"] == "E2"}
    items, any_refute, all_support = [], False, True
    if "snippert2014-kras-survival" in e2:
        e = e2["snippert2014-kras-survival"]
        wt_hi, wt_lo = e["value"] / e["ratio_low"], e["value"] / e["ratio_high"]
        loss_lo, loss_hi = 1 - wt_hi, 1 - wt_lo
        changes = e["ratio_low"] > 1
        refute = loss_lo >= a.e2_refute_loss or changes
        any_refute |= refute
        all_support &= (loss_hi < a.e2_support_loss and not changes)
        items.append({"id": e["id"], "mutant_survival": e["value"], "wild_type_survival_derived": [wt_lo, wt_hi],
                      "wild_type_loss_derived": [loss_lo, loss_hi], "oncogenic_mutation_changes_fate": bool(changes),
                      "refutes_premise": bool(refute)})
        run.row("E2", "loss of a wild-type stem-cell clone from its crypt (mouse; derived from Snippert 2014)", loss_lo,
                "derived by the builder from two measured statements", 0.0, "model premise (never lost)",
                f"premise holds if < {a.e2_support_loss}; refuted if >= {a.e2_refute_loss}", bool(loss_hi < a.e2_support_loss),
                f"K-ras survival {e['value']}, {e['ratio_low']} to {e['ratio_high']} times wild type")
    for key in ("nicholson2018-stag2-bias",):
        if key in e2:
            e = e2[key]
            changes = e["ci_low"] > e["neutral_value"]
            any_refute |= changes
            all_support &= not changes
            items.append({"id": e["id"], "replacement_probability": e["value"], "ci": [e["ci_low"], e["ci_high"]],
                          "neutral": e["neutral_value"], "oncogenic_mutation_changes_fate": bool(changes),
                          "refutes_premise": bool(changes)})
            run.row("E2", "replacement probability of a STAG2-deficient stem cell (human colon; Nicholson 2018)", e["value"],
                    f"{e['kind']}: {e['how']}", e["neutral_value"], "model premise (fitness does not change fate)",
                    "premise holds if the interval contains the neutral value", not changes,
                    f"95% CI {e['ci_low']} to {e['ci_high']}; n: {e['n']}")
    if "ritsma2014-position-bias" in e2:
        e = e2["ritsma2014-position-bias"]
        items.append({"id": e["id"], "central_to_border_ratio": e["value"],
                      "note": "wild-type stem cells replace one another, with a positional bias; context for the loss of clones"})
    v2 = "inconclusive" if not items else ("refuted" if any_refute else ("supported" if all_support else "mixed"))
    run.data["E2"] = {"verdict_on_premise": v2, "items": items}
    run.done("E2", v2, sum(not i.get("refutes_premise", False) for i in items if "refutes_premise" in i),
             sum("refutes_premise" in i for i in items),
             f"premise 'a stem-cell clone is never lost and fitness does not change its fate' {v2.upper()}: {items}")

    # E3 ── time to monoclonality against the flush time of the line
    Tlin = [a.e3_tau_days * harmonic(N - 1) for N in a.e3_N]  # tau H_{N-1}; model.md I2, I4
    lo, hi = min(Tlin), max(Tlin)
    e3 = [e for e in meas if e["feeds"] == "E3"]
    if not e3:
        v3, measured_days = "inconclusive", None
    else:
        measured_days = e3[0]["median_years"] * a.days_per_year
        if lo / a.e3_support_factor <= measured_days <= hi * a.e3_support_factor:
            v3 = "supported"
        elif measured_days > a.e3_refute_factor * hi or measured_days < lo / a.e3_refute_factor:
            v3 = "refuted"
        else:
            v3 = "mixed"
        run.row("E3", "time to monoclonal conversion of a human colonic crypt, median (Nicholson 2018)", measured_days,
                f"{e3[0]['kind']}: {e3[0]['how']}", hi, "computed: flush time of the line, tau H_(N-1), upper end",
                f"supported within x{a.e3_support_factor} of {lo:.2f}-{hi:.2f} d; refuted beyond x{a.e3_refute_factor}",
                v3 == "supported", f"n: {e3[0]['n']}; tau = {a.e3_tau_days} d (from the paper, assumed there), N = {a.e3_N}")
    ctx = [e for e in meas if e["feeds"] == "E3-context"]
    context = [{"id": e["id"], "days": e["value_weeks"] * 7.0,
                "inside_supported_band": bool(lo / a.e3_support_factor <= e["value_weeks"] * 7.0 <= hi * a.e3_support_factor),
                "kind": e["kind"], "how": e["how"]} for e in ctx]
    run.data["E3"] = {"verdict_on_premise": v3, "flush_time_days": [lo, hi], "N": list(a.e3_N), "tau_days": a.e3_tau_days,
                      "measured_median_days": measured_days,
                      "measured_p90_days": e3[0]["p90_years"] * a.days_per_year if e3 else None,
                      "ratio_measured_to_upper_flush_time": measured_days / hi if e3 else None,
                      "supported_band_days": [lo / a.e3_support_factor, hi * a.e3_support_factor],
                      "refuted_above_days": a.e3_refute_factor * hi,
                      "context_not_measured": context,
                      "mouse": "not evaluated: no planned source gives the number of cells in a mouse crypt (pre-registered rule)"}
    run.done("E3", v3, int(v3 == "supported"), 1 if e3 else 0,
             f"premise 'a crypt is flushed in tau H_(N-1) = {lo:.2f} to {hi:.2f} days' {v3.upper()}: measured median "
             f"{measured_days:.0f} days ({measured_days / hi:.0f} times the upper end); context, not a measured time: {context}"
             if e3 else "no measured time found")

    # E4 ── share of tissue carrying clones of one gene against u t/(2 tau_0)
    t_days = a.e4_age * a.days_per_year
    bound = a.e4_u * t_days / (2.0 * a.e4_tau0)  # P(t) = u t/(2 tau_0), text; u from the paper (not measured)
    thr = a.e4_mult * bound
    e4 = [e for e in meas if e["feeds"] == "E4"]
    items = []
    for e in e4:
        exceeds = e["share_low"] > thr
        items.append({"id": e["id"], "gene": e["gene"], "tissue": e["tissue"], "share": [e["share_low"], e["share_high"]],
                      "exceeds_10x_bound": bool(exceeds), "share_over_bound": [e["share_low"] / bound, e["share_high"] / bound],
                      "u_needed_per_division": [2.0 * a.e4_tau0 * e["share_low"] / t_days, 2.0 * a.e4_tau0 * e["share_high"] / t_days],
                      "kind": e["kind"], "claim_id": e.get("claim_id")})
        run.row("E4", f"{e['quantity']} ({e['gene']}; {e.get('claim_id')})", e["share_low"], f"{e['kind']}: {e['how']}",
                bound, "computed bound u t/(2 tau_0) (u from the paper, not measured)", f"premise holds if < {thr:.3g}",
                not exceeds, f"share {e['share_low']} to {e['share_high']}")
    v4 = "inconclusive" if not e4 else ("refuted" if any(i["exceeds_10x_bound"] for i in items) else "supported")
    run.data["E4"] = {"verdict_on_premise": v4, "bound": bound, "threshold": thr, "u": a.e4_u, "tau0_days": a.e4_tau0,
                      "age_years": a.e4_age, "items": items,
                      "context_not_counted": [{"id": e["id"], "share": [e["share_low"], e["share_high"]], "why": e["how"]}
                                              for e in meas if e["feeds"] == "E4-context"]}
    run.done("E4", v4, sum(not i["exceeds_10x_bound"] for i in items), len(items),
             f"premise 'clones of one gene cover at most u t/(2 tau_0) = {bound:.3g} of the tissue' {v4.upper()} "
             f"(threshold {thr:.3g}): {[(i['id'], i['share']) for i in items]}")
    # X1 ── EXPLORATORY, NOT PRE-REGISTERED, not counted in any status: rate at which crypts become
    # fixed for a neutral mark. The line predicts u/(2 tau_0) per unit time (text: P(t) = u t/(2 tau_0)).
    xs = {e["id"]: e for e in ref["context_values"] if e.get("feeds") == "X1"}
    need = ["nicholson2018-mutation-rate-mpas", "nicholson2018-fixation-rate-mpas", "nicholson2018-fixation-rate-maoa",
            "nicholson2018-fixation-rate-stag2"]
    if all(k in xs for k in need):
        u_meas = xs[need[0]]["value"]                      # measured (Nicholson 2018), per mitosis
        rate = xs[need[1]]["value"]                        # measured, per crypt per year
        predicted = u_meas / (2.0 * a.e4_tau0) * a.days_per_year  # tau_0 from the model paper, not measured
        run.data["X1"] = {
            "registered": False,
            "measured_fixation_rate_per_crypt_per_year": rate,
            "measured_mutation_rate_per_mitosis": u_meas,
            "linear_prediction_per_crypt_per_year": predicted,
            "tau0_days_used": a.e4_tau0,
            "prediction_over_measured": predicted / rate,
            "tau0_days_that_would_reproduce_the_measured_rate": u_meas / (2.0 * rate) * a.days_per_year,
            "stag2_over_maoa_fixation_rate": xs[need[3]]["value"] / xs[need[2]]["value"],
            "note": "tau_0 is not measured in human colon (the source says so); the two marks STAG2 and MAOA may also "
                    "differ in mutation rate, so their ratio is not a measure of selection by itself"}
        run.row("X1 (exploratory, not registered)", "fixation rate of a neutral mark (mPAS) per crypt per year, human colon",
                rate, "measured (Nicholson 2018)", predicted,
                "computed: u/(2 tau_0), u measured, tau_0 from the model paper", "none (not a criterion)", "",
                f"prediction/measured = {predicted / rate:.0f}")
        print(f"[X1] exploratory, not registered, not counted: linear prediction u/(2 tau_0) = {predicted:.3g} per crypt "
              f"per year with the measured u = {u_meas:.3g} and tau_0 = {a.e4_tau0} d; measured {rate:.3g}; ratio "
              f"{predicted / rate:.0f}; tau_0 that would reproduce it: {run.data['X1']['tau0_days_that_would_reproduce_the_measured_rate']:.0f} d")
    run.data["locator_not_found"] = not_found
    run.timing["E"] = time.time() - t0


def lean_rule_tests(run):
    """Tests of the two Lean-pinned rules on this program's own output."""
    a = run.a
    out = []

    def add(law, rule, ok, detail):
        out.append({"law": law, "rule": rule, "passed": bool(ok), "detail": detail})

    grid = [(r, N) for N in a.n_grid for r in list(a.r_grid) + [a.r_extra_linear]]
    law = "moran-fixation-probability"
    res = max(moran_recurrence_residual([moran_fix_sum_form(r, N, i) for i in range(N + 1)], r, N) for r, N in grid)
    add(law, "(1) the sum form solves the recurrence with its boundary values", res < 1e-12, f"largest residual {res:.3g}")
    dif = max(float(np.max(np.abs(moran_solve_recurrence(r, N) - np.array([moran_fix_sum_form(r, N, i) for i in range(N + 1)]))))
              for r, N in grid)
    add(law, "(2) uniqueness: the recurrence solved as a linear system gives the same values", dif < 1e-9,
        f"largest difference {dif:.3g}")
    dif = max(abs(moran_rho(r, N, i) - moran_fix_sum_form(r, N, i)) for r, N in grid for i in range(N + 1))
    add(law, "(3, 4) closed form for r != 1 and i/N for r = 1 equal the sum form", dif < 1e-9, f"largest difference {dif:.3g}")
    ok = all((moran_rho(r, N) > 1 / N) if r > 1 else ((moran_rho(r, N) < 1 / N) if r < 1 else moran_rho(r, N) == 1 / N)
             for r, N in grid if N >= 2)
    add(law, "(5, 6) above 1/N for r > 1, below 1/N for r < 1", ok, f"{len(grid)} grid cells")
    eps = 1e-7
    dif = max(abs(moran_rho(1 + s * eps, N) - 1 / N) for N in a.n_grid for s in (-1, 1))
    add(law, "neutral limit: rho -> 1/N as r -> 1", dif < 1e-6, f"largest |rho(1 +/- {eps}) - 1/N| = {dif:.3g}")
    if "A1" in run.criteria:
        add(law, "simulated fixation fractions agree with the closed form (criterion A1)", run.criteria["A1"]["passed"],
            run.criteria["A1"]["summary"])

    law = "linear-process-cancels-selection"
    add(law, "(1) washout, exhaustively: 4 cells, every configuration, every division sequence of length 6",
        washout_holds(4, 6), "16 configurations x 4096 sequences")
    ok = all(linear_law_holds(exact_chain(4, [1.0, r], "linear")[0], 4, r) for r in list(a.r_grid) + [a.r_extra_linear])
    add(law, "(2-6) exact chain of 4 cells: fixation probability is the stem indicator; random mutant 1/N; below Moran for r > 1",
        ok, "first-step equations of all 16 configurations solved for each r")
    if "A3" in run.criteria:
        add(law, "(1) on the simulated runs: stem never changes type; absorbed by the (N-1)th stem division",
            run.data["A3_law_violations"] == 0, f"{run.data['A3_law_violations']} violations in {run.criteria['A3']['runs']} runs")
        add(law, "(2, 3) simulated: stem mutants always fix, other mutants never (criterion A3)", run.criteria["A3"]["passed"],
            run.criteria["A3"]["summary"])
    if "A5" in run.criteria:
        add(law, "(4-6) simulated: random mutant fixes with probability 1/N, below the Moran value for r > 1 (criterion A5)",
            run.criteria["A5"]["passed"], run.criteria["A5"]["summary"])
    ok = all(1 / N < moran_rho(r, N) for r, N in grid if r > 1 and N >= 2)
    add(law, "(6) 1/N < (1 - 1/r)/(1 - 1/r^N) on the grid", ok, "exact arithmetic on the grid")
    return out


# ════════════════════════════════════════════════════════════════════════════
# Status, by the registered rule
# ════════════════════════════════════════════════════════════════════════════

def interpretation_status(run):
    c = run.criteria

    def allpass(ids):
        got = [c[i]["passed"] for i in ids if i in c]
        if len(got) < len(ids):
            return "not run"
        return "supported" if all(g is True for g in got) else "refuted"

    e = [c[i]["passed"] for i in ("E1", "E2", "E3", "E4") if i in c]
    if len(e) < 4:
        i4 = "not run"
    elif all(v == "supported" for v in e):
        i4 = "supported"
    elif any(v == "refuted" for v in e):
        i4 = "refuted"
    elif all(v == "inconclusive" for v in e):
        i4 = "inconclusive"
    else:
        i4 = "mixed"
    sim3 = allpass(["A6", "A7", "A8", "A9"])
    tab3 = allpass(["B1", "B2", "B3"])
    if "not run" in (sim3, tab3):
        i3 = "not run"
    elif sim3 == "supported" and tab3 == "supported":
        i3 = "supported"
    elif sim3 == "refuted":
        i3 = "refuted"  # registered: a failure of A6 to A9 sets I3 to refuted for that formula
    else:
        i3 = "mixed"    # simulations agree with the formulas; a printed table entry is not reproduced as registered
    return {"I1": allpass(["A1", "A2"]), "I2": allpass(["A3", "A4", "A5"]), "I3": i3,
            "I3_simulations": sim3, "I3_tables": tab3, "I4": i4, "I5": allpass(["A10"]), "I6": "not testable by this model"}


def overall_status(st):
    core = [st["I1"], st["I2"], st["I3"]]
    if "not run" in core or st["I4"] == "not run":
        return "incomplete run", "not every criterion was run"
    if "refuted" in core:
        return "refuted", "registered rule: I1, I2 or I3 refuted"
    if all(s == "supported" for s in core + [st["I4"]]):
        return "supported", "registered rule: I1 to I4 all supported"
    if all(s == "supported" for s in core) and st["I4"] in ("refuted", "mixed"):
        return "mixed", "registered rule: I1 to I3 supported, I4 refuted or mixed"
    if st["I4"] == "inconclusive" and all(s == "supported" for s in core):
        return "inconclusive", "registered rule: I4 inconclusive"
    return "mixed", ("NOT covered by the registered rule (I1 to I3 are neither all supported nor any refuted): "
                     "reported as mixed, and recorded as a deviation")


# ════════════════════════════════════════════════════════════════════════════
# Output
# ════════════════════════════════════════════════════════════════════════════

def write_metrics(run, path):
    cols = ["criterion", "item", "reference_value", "reference_kind", "model_value", "model_kind", "residual",
            "tolerance", "passed", "note"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in run.rows:
            w.writerow(r)


def make_figure(run, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = run.a
    d = run.data
    fig, ax = plt.subplots(2, 3, figsize=(16.5, 9.6))
    col = {10: "#1f77b4", 20: "#d62728"}

    p = ax[0, 0]
    rr = np.linspace(0.4, 2.2, 200)
    for N in a.n_grid:
        cN = col.get(N, None)
        p.plot(rr, [moran_rho(r, N) for r in rr], color=cN, label=f"Moran, proved formula, N={N}")
        p.axhline(1 / N, color=cN, ls="--", lw=1, label=f"linear, proved: 1/N, N={N}")
        if "A1" in d:
            p.plot([c["r"] for c in d["A1"] if c["N"] == N], [c["simulated"] for c in d["A1"] if c["N"] == N], "o",
                   color=cN, mfc="none", label=f"Moran simulated, N={N}")
        if "A5" in d:
            p.plot([c["r"] for c in d["A5"] if c["N"] == N], [c["simulated"] for c in d["A5"] if c["N"] == N], "s",
                   color=cN, label=f"linear simulated, N={N}")
    if "A10" in d:
        c0 = d["A10"][0]
        p.plot(rr, [c0["Ns"] / c0["N"] * moran_rho(r, c0["Ns"]) for r in rr], color="0.4", ls=":",
               label=f"stem pool (assumed variant) N={c0['N']}, N_s={c0['Ns']}")
    p.set_yscale("log")
    p.set_ylim(1e-4, 1.5)
    p.set_xlabel("relative fitness r of the mutant")
    p.set_ylabel("fixation probability of one random mutant")
    p.set_title("(a) Selection acts in the well-mixed compartment,\nnot in the line", fontsize=10)
    p.legend(fontsize=6.3, loc="lower right")

    p = ax[0, 1]
    if "A1" in d and "A3" in d:
        xs = [c["exact_steps_given_fixation"] for c in d["A1"] if c.get("sim_steps_given_fixation") is not None]
        ys = [c["sim_steps_given_fixation"] for c in d["A1"] if c.get("sim_steps_given_fixation") is not None]
        p.plot(xs, ys, "o", mfc="none", label="Moran, given fixation (A2)")
        p.plot([c["exact_steps"] for c in d["A3"]], [c["sim_steps"] for c in d["A3"]], "s", label="linear, from the stem (A4)")
        lim = [min(xs + [c["exact_steps"] for c in d["A3"]]) * 0.8, max(xs + [c["exact_steps"] for c in d["A3"]]) * 1.25]
        p.plot(lim, lim, color="0.5", lw=1)
        p.set_xscale("log")
        p.set_yscale("log")
    p.set_xlabel("exact mean number of steps to fixation")
    p.set_ylabel("simulated mean number of steps")
    p.set_title("(b) Time to fixation: simulation against exact values", fontsize=10)
    p.legend(fontsize=7)

    p = ax[0, 2]
    if "A6" in d:
        for arch, mk in (("moran", "o"), ("linear", "s")):
            cs = [c for c in d["A6"] if c["architecture"] == arch]
            p.errorbar([c["r"] for c in cs], [c["factor_simulated"] for c in cs], yerr=[a.se_mult * c["se"] for c in cs],
                       fmt=mk, mfc="none" if arch == "moran" else None, capsize=3, label=f"{arch}, simulated (u assumed)")
        N = d["A6"][0]["N"]
        rr2 = np.linspace(0.7, 2.1, 100)
        p.plot(rr2, [N * moran_rho(r, N) for r in rr2], color="C0", lw=1, label=f"Moran formula N rho, N={N}")
        p.axhline(0.5, color="C1", lw=1, label="linear formula 1/2")
        try:
            p.axvline(r_star(N), color="0.6", ls=":", lw=1, label=f"r* = {r_star(N):.3f}: both equal")
        except ValueError:
            pass
    p.set_yscale("log")
    p.set_xlabel("relative fitness r of the mutant")
    p.set_ylabel("rate of fixation, as a factor of u t")
    p.set_title("(c) One-hit accumulation (oncogene-like r > 1;\nneutral or costly r <= 1)", fontsize=10)
    p.legend(fontsize=7)

    p = ax[1, 0]
    pts = []
    for key, mk, lab in (("B1", "o", "Table 1"), ("B2", "s", "Table 2"), ("B3", "^", "Table 3")):
        if key in d:
            cs = d[key]["cells"]
            p.plot([float(c["printed"]) for c in cs], [c["computed"] for c in cs], mk, mfc="none", label=f"{lab} ({len(cs)} cells)")
            bad = [c for c in cs if not c["passed"]]
            p.plot([float(c["printed"]) for c in bad], [c["computed"] for c in bad], "x", color="k", ms=10)
            pts += [float(c["printed"]) for c in cs] + [c["computed"] for c in cs]
    if pts:
        lim = [min(pts) * 0.5, max(pts) * 2]
        p.plot(lim, lim, color="0.5", lw=1)
    p.plot([], [], "x", color="k", label="not reproduced as registered")
    p.set_xscale("log")
    p.set_yscale("log")
    p.set_xlabel("value printed in the paper")
    p.set_ylabel("recomputed from the paper's formulas")
    p.set_title("(d) The paper's tables, recomputed (not blind)", fontsize=10)
    p.legend(fontsize=7)

    p = ax[1, 1]
    est = [e for e in ref["measured"] if e["feeds"] == "E1"]
    for j, e in enumerate(est):
        mid = 0.5 * (e["central_low"] + e["central_high"])
        lo = e.get("ci_low", e["central_low"])
        hi = e.get("ci_high", e["central_high"])
        p.errorbar([j], [mid], yerr=[[mid - lo], [hi - mid]], fmt="o" if e["independent"] else "x", capsize=4,
                   color="C0" if e["species"] == "Homo sapiens" else "C2")
    p.axhline(1, color="C3", label="premise of the linear process: 1")
    p.axhline(a.e1_threshold, color="C3", ls="--", lw=1, label=f"registered threshold: {a.e1_threshold}")
    p.set_xticks(range(len(est)))
    p.set_xticklabels([e["id"].split("-")[0] + ("\n(human colon)" if e["species"] == "Homo sapiens" else "\n(mouse s.i.)")
                       + ("" if e["independent"] else "\nnot independent") for e in est], fontsize=7)
    p.set_ylabel("stem cells per crypt (source's estimate; range or interval)")
    p.set_ylim(0, 18)
    p.set_title("(e) Measured: several stem cells per crypt (E1)", fontsize=10)
    p.legend(fontsize=7)

    p = ax[1, 2]
    labels, model_v, meas_lo, meas_hi = [], [], [], []
    if "E3" in d and d["E3"]["measured_median_days"]:
        labels.append("days for a clone to\nfill a human crypt (E3)")
        model_v.append(d["E3"]["flush_time_days"][1])
        meas_lo.append(d["E3"]["measured_median_days"])
        meas_hi.append(d["E3"]["measured_p90_days"])
    if "E4" in d:
        for it in d["E4"]["items"]:
            labels.append(f"share of tissue,\n{it['gene']} clones,\n" + it["id"].split("-", 2)[-1].replace("-", " "))
            model_v.append(d["E4"]["bound"])
            meas_lo.append(it["share"][0])
            meas_hi.append(it["share"][1])
    x = np.arange(len(labels))
    p.bar(x - 0.2, model_v, 0.4, color="C3", label="linear process (computed; u, tau from the paper)")
    p.bar(x + 0.2, meas_hi, 0.4, color="C0", alpha=0.45)
    p.bar(x + 0.2, meas_lo, 0.4, color="C0", label="measured or reported (low; pale: high)")
    p.set_yscale("log")
    p.set_xticks(x)
    p.set_xticklabels(labels, fontsize=6)
    p.set_title("(f) What the single-line premise requires\nagainst what is reported (E3, E4)", fontsize=10)
    p.legend(fontsize=7)

    st = interpretation_status(run)
    fig.suptitle("Nowak, Michor & Iwasa 2003, linear process: proved rules, simulation, and measured tissue numbers  |  "
                 f"I1 {st['I1']}, I2 {st['I2']}, I3 {st['I3']}, I4 (premise) {st['I4']}  |  seed {a.seed}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ════════════════════════════════════════════════════════════════════════════
# Self-test
# ════════════════════════════════════════════════════════════════════════════

def self_test(args):
    checks = []

    def check(name, cond, detail=""):
        checks.append(name)
        if not cond:
            print(f"[self-test] FAILED: {name} {detail}")
            raise SystemExit(1)
        print(f"[self-test] ok  {len(checks):2d}  {name} {detail}")

    grid = [(r, N) for N in (2, 3, 10, 20) for r in (0.5, 0.8, 1.0, 1.2, 2.0, 100.0)]

    # conservation of probability
    check("Moran: p_up, p_down >= 0 and p_up + p_down <= 1 at every state",
          all(0 <= moran_p_up(r, N, i) and 0 <= moran_p_down(r, N, i) and moran_p_up(r, N, i) + moran_p_down(r, N, i) <= 1 + 1e-15
              for r, N in grid for i in range(N + 1)))
    # Lean law moran-fixation-probability
    res = max(moran_recurrence_residual([moran_fix_sum_form(r, N, i) for i in range(N + 1)], r, N) for r, N in grid)
    check("Lean rule (Moran 1): the sum form solves the recurrence and its boundary values", res < 1e-12, f"(residual {res:.2g})")
    dif = max(float(np.max(np.abs(moran_solve_recurrence(r, N) - np.array([moran_fix_sum_form(r, N, i) for i in range(N + 1)]))))
              for r, N in grid)
    check("Lean rule (Moran 2): the recurrence solved as a linear system gives the same values (uniqueness)", dif < 1e-9,
          f"(difference {dif:.2g})")
    dif = max(abs(moran_rho(r, N, i) - moran_fix_sum_form(r, N, i)) for r, N in grid for i in range(N + 1))
    check("Lean rule (Moran 3, 4): closed form for r != 1, i/N for r = 1", dif < 1e-9 and moran_rho(1.0, 10, 3) == 0.3)
    check("Lean rule (Moran 5, 6): rho > 1/N for r > 1, rho < 1/N for r < 1, N >= 2",
          all((moran_rho(r, N) > 1 / N) if r > 1 else (moran_rho(r, N) < 1 / N) for r, N in grid if r != 1))
    check("Lean rule (Moran, neutral limit): rho(1 +/- 1e-7, N) within 1e-6 of 1/N",
          all(abs(moran_rho(1 + s * 1e-7, N) - 1 / N) < 1e-6 for N in (2, 10, 20) for s in (-1, 1)))
    # limits with a known answer
    check("limits: N = 1 gives rho = 1; r -> infinity gives rho -> 1; r -> 0 gives rho -> 0",
          moran_rho(2.0, 1) == 1.0 and abs(moran_rho(1e9, 10) - 1) < 1e-8 and moran_rho(1e-3, 10) < 1e-20)
    t_abs, t_fix = moran_times(1.0, 2)
    check("limits: Moran, N = 2, neutral: 2 steps to absorption on average, 2 given fixation",
          abs(t_abs - 2.0) < 1e-12 and abs(t_fix - 2.0) < 1e-12)
    check("limits: linear time to fixation for r = 1 is N H_(N-1) steps",
          all(abs(linear_fix_steps(1.0, N) - N * harmonic(N - 1)) < 1e-9 for N in (2, 10, 20)))
    # Lean law linear-process-cancels-selection, exhaustively on 4 cells
    check("Lean rule (linear 1): washout for every configuration and every division sequence of length 5, N = 4",
          washout_holds(4, 5))
    hs = {r: exact_chain(4, [1.0, r], "linear") for r in (0.5, 1.0, 2.0, 100.0)}
    check("Lean rule (linear 2-6): exact chain, N = 4: stem mutant fixes, others are lost, random mutant 1/N < Moran value",
          all(linear_law_holds(h, 4, r) for r, (h, _) in hs.items()))
    check("linear time to fixation: exact chain equals the sum formula, N = 4",
          all(abs(t[single(4, 0)] - linear_fix_steps(r, 4)) < 1e-9 for r, (_, t) in hs.items()))
    # the paper's equations against the enumerated chain built from the simulated step
    ok = True
    for a2 in (0.05, 0.25, 0.5, 2.0):
        h, _ = exact_chain(4, [1.0, 2.0], "death", death=[0.0, a2])
        ok &= abs(h[single(4, 0)] - eq1_rho(1.0, 2.0, a2, 4)) < 1e-10
        ok &= abs(eq2_chain_rho(1.0, 2.0, a2, 4) - eq1_rho(1.0, 2.0, a2, 4)) < 1e-10
    check("Eq. 1 = solution of the Eq. 2 chain = exact chain of the simulated step with premature death, N = 4", ok)
    check("limits: Eq. 1 -> 1 as a2 -> 0; Eq. 1 with a2 = 0 is 1",
          abs(eq1_rho(1.0, 2.0, 1e-12, 10) - 1.0) < 1e-9 and eq1_rho(1.0, 2.0, 0.0, 10) == 1.0)
    h, _ = exact_chain(4, [1.0, 2.0], "death", death=[50.0, 50.0])
    rnd = math.fsum(h[single(4, j)] for j in range(4)) / 4
    check("limit of high death rates: exact chain, N = 4, a1 = a2 = 50: random mutant within 2% of the Moran value",
          abs(rnd - moran_rho(2.0, 4)) < 0.02 * moran_rho(2.0, 4), f"({rnd:.5f} vs {moran_rho(2.0, 4):.5f})")
    t = 1000.0
    check("limits: Eq. 4 is 0 at t = 0, about u1 u2 t^2/8 for small t, and tends to 1",
          eq4(1e-7, 1e-6, 0.0) == 0.0 and abs(eq4(1e-7, 1e-6, t) / (1e-13 * t * t / 8) - 1) < 1e-3
          and abs(eq4(1e-2, 2e-2, 1e6) - 1) < 1e-12)
    check("limits: Eq. 3 (first branch) is 0 at t = 0, about N u1 u2 rho t^2/2 for small t, and tends to 1",
          eq3_first_branch(100, 1e-7, 1e-6, 0.5, 0.0) == 0.0
          and abs(eq3_first_branch(100, 1e-7, 1e-6, 0.5, 10.0) / (1e-7 * 100 * 1e-6 * 0.5 * 100 / 2) - 1) < 1e-3
          and abs(eq3_first_branch(4, 1e-2, 1e-1, 0.5, 1e6) - 1) < 1e-12)
    # stem-pool variant
    hp1, _ = exact_chain(4, [1.0, 2.0], "pool", pool=1)
    hp4, _ = exact_chain(4, [1.0, 2.0], "pool", pool=4)
    hp2, _ = exact_chain(4, [1.0, 2.0], "pool", pool=2)
    check("stem-pool variant: N_s = 1 is the linear process; N_s = N is the Moran process; N_s = 2: pool Moran, line lost",
          all(abs(hp1[c] - hs[2.0][0][c]) < 1e-10 for c in hp1)
          and all(abs(hp4[c] - moran_rho(2.0, 4, sum(c))) < 1e-10 for c in hp4)
          and abs(hp2[single(4, 0)] - moran_rho(2.0, 2)) < 1e-10 and abs(hp2[single(4, 2)]) < 1e-12 and abs(hp2[single(4, 3)]) < 1e-12)
    # conservation and the Lean rules on seeded simulations
    rng = np.random.default_rng([args.seed, 1])
    j = np.repeat(np.arange(6), 200)
    c0 = np.zeros((j.size, 6), dtype=np.uint8)
    c0[np.arange(j.size), j] = 1
    res = sim_line(c0, [1.0, 3.0], rng)
    check("simulated linear process (N = 6, r = 3, 200 runs per position): stem mutants all fix, others never; "
          "stem never changes; absorbed by the 5th stem division",
          res["mutant"][j == 0].all() and not res["mutant"][j != 0].any() and not res["stem_changed"].any()
          and res["stem_divisions"].max() <= 5)
    fixed, steps = sim_moran(2.0, 6, 20000, np.random.default_rng([args.seed, 2]))
    p = binom_p(int(fixed.sum()), 20000, moran_rho(2.0, 6))
    check("simulated Moran process (N = 6, r = 2, 20000 runs): fixation fraction within binomial error of the closed form",
          p > 1e-4, f"(p = {p:.3f})")
    f1 = sim_moran_mutation(5, 400, 500, [1.0, 2.0], [0.01, 0.0], np.random.default_rng([args.seed, 3]))
    f2 = sim_moran_mutation(5, 400, 500, [1.0, 2.0], [0.01, 0.0], np.random.default_rng([args.seed, 3]))
    f3 = sim_line_mutation(5, 400, 500, [1.0, 2.0], [0.0, 0.0], np.random.default_rng([args.seed, 4]))
    check("conservation and reproducibility: cell number constant (asserted inside the simulators); the same seed gives "
          "the same result; with u = 0 no compartment is ever fixed", bool((f1 == f2).all()) and not f3.any())
    # broken variants that must fail
    hb, _ = exact_chain(4, [1.0, 2.0], "well-mixed")
    check("BROKEN VARIANT must fail: a step whose second daughter replaces a random cell violates the linear law",
          not linear_law_holds(hb, 4, 2.0), f"(non-stem mutant fixes with probability {hb[single(4, 2)]:.4f})")
    wrong = [(1 - 2.0 ** -i) / (1 - 2.0 ** -(10 - 1)) for i in range(11)]
    check("BROKEN VARIANT must fail: the closed form with exponent N - 1 does not solve the Moran recurrence",
          moran_recurrence_residual(wrong, 2.0, 10) > 1e-4)
    # files
    try:
        ref_bytes = load_verified(args.dataset_dir, "reference.json")
        for rel in EXPECTED_SHA256:
            load_verified(args.dataset_dir, rel)
        ok = True
    except (ChangedFile, FileNotFoundError) as e:
        ok = False
        print(e)
    check("vendored files have their recorded SHA-256", ok)
    try:
        verify_bytes("reference.json (one byte changed)", ref_bytes + b" ", EXPECTED_SHA256["reference.json"])
        refused = False
    except ChangedFile:
        refused = True
    check("a changed file is refused", refused)
    check("printed-digits comparison: 5.00489 is '5.0', 3.4226 is '3.42', 0.8151 is not '82'",
          matches_printed(5.00489, "5.0") and matches_printed(3.4226, "3.42") and not matches_printed(0.8151, "82"))
    print(f"[self-test] All {len(checks)} checks passed (seed {args.seed}; Lean-pinned rules of "
          f"{' and '.join(LEAN_LAWS)} tested; 2 broken variants failed as they must)")


# ════════════════════════════════════════════════════════════════════════════
# Command line
# ════════════════════════════════════════════════════════════════════════════

def floats(s):
    return [float(x) for x in s.split(",") if x.strip()]


def ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("general")
    g.add_argument("--seed", type=int, default=2003, help="seed of every random stream (registered)")
    g.add_argument("--self-test", action="store_true", help="run the deterministic assertions and exit")
    g.add_argument("--only", type=str, default="", help="comma-separated criteria to run (e.g. A1,B,E); empty = all")
    g.add_argument("--scale", type=float, default=1.0,
                   help="multiply every number of runs and compartments (a value other than 1 is not the registered run)")
    g.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    g.add_argument("--media-dir", type=Path, default=MEDIA_DIR)
    g.add_argument("--no-figure", action="store_true")
    g.add_argument("--no-write", action="store_true", help="do not write metrics.csv, run_output.json or the figure")
    g = p.add_argument_group("grid (from the paper, Table 1)")
    g.add_argument("--r-grid", type=floats, default=[0.5, 0.8, 1.0, 1.2, 2.0], help="relative fitness values")
    g.add_argument("--n-grid", type=ints, default=[10, 20], help="compartment sizes")
    g.add_argument("--r-extra-linear", type=float, default=100.0, help="extra fitness for the linear process (assumed)")
    g = p.add_argument_group("tolerances (registered)")
    g.add_argument("--p-min", type=float, default=0.001, help="smallest accepted binomial p-value")
    g.add_argument("--se-mult", type=float, default=4.0, help="number of standard errors accepted")
    g = p.add_argument_group("A1-A5 numbers of runs (assumed, registered)")
    g.add_argument("--n-moran", type=int, default=200000)
    g.add_argument("--a2-min-fixations", type=int, default=100)
    g.add_argument("--n-linear-per-position", type=int, default=2000)
    g.add_argument("--n-linear-random", type=int, default=100000)
    g.add_argument("--a5-r", type=floats, default=[0.5, 1.0, 2.0])
    g = p.add_argument_group("A6 one-hit accumulation (all assumed, registered)")
    g.add_argument("--a6-compartments", type=int, default=20000)
    g.add_argument("--a6-N", type=int, default=10)
    g.add_argument("--a6-u", type=float, default=0.0005, help="mutation probability per division (assumed, enlarged)")
    g.add_argument("--a6-generations", type=float, default=400.0)
    g.add_argument("--a6-r", type=floats, default=[0.8, 1.0, 1.2, 2.0])
    g.add_argument("--a6-rel", type=float, default=0.10)
    g = p.add_argument_group("A7, A8 premature cell death")
    g.add_argument("--a7-n", type=int, default=50000)
    g.add_argument("--a7-ratio", type=float, default=2.0, help="r2/r1 (from the paper, Table 2)")
    g.add_argument("--a7-a2N", type=floats, default=[0.2, 1.0, 2.0], help="a2 N values (from the paper, Table 2)")
    g.add_argument("--a8-n", type=int, default=50000)
    g.add_argument("--a8-a", type=float, default=100.0, help="death rate of both types (assumed)")
    g.add_argument("--a8-r", type=float, default=2.0)
    g.add_argument("--a8-N", type=int, default=10)
    g.add_argument("--a8-rel", type=float, default=0.05)
    g = p.add_argument_group("A9 two hits (rates assumed, enlarged)")
    g.add_argument("--a9-compartments", type=int, default=20000)
    g.add_argument("--a9-r", type=float, default=2.0, help="fitness of the double mutant (assumed)")
    g.add_argument("--a9-lin-N", type=int, default=10)
    g.add_argument("--a9-lin-u1", type=float, default=0.002)
    g.add_argument("--a9-lin-u2", type=float, default=0.004)
    g.add_argument("--a9-lin-generations", type=float, default=500.0)
    g.add_argument("--a9-moran-N", type=int, default=4)
    g.add_argument("--a9-moran-u1", type=float, default=1e-5)
    g.add_argument("--a9-moran-u2", type=float, default=1e-4)
    g.add_argument("--a9-moran-T-factor", type=float, default=3.0, help="T = factor/(N u2 rho) generations")
    g.add_argument("--a9-rel", type=float, default=0.10)
    g = p.add_argument_group("A10 stem-pool variant (builder's, assumed)")
    g.add_argument("--a10-N", type=int, default=20)
    g.add_argument("--a10-Ns", type=int, default=5)
    g.add_argument("--a10-r", type=floats, default=[1.0, 2.0])
    g.add_argument("--a10-n-line", type=int, default=2000)
    g.add_argument("--a10-n-pool", type=int, default=50000)
    g = p.add_argument_group("B3, Table 3 (from the paper)")
    g.add_argument("--M", type=float, default=1e7, help="number of compartments")
    g.add_argument("--u1", type=float, default=1e-7)
    g.add_argument("--u2", type=float, default=1e-6)
    g.add_argument("--rho-t3", type=float, default=0.5)
    g.add_argument("--tau", type=float, default=1.0, help="generation time of the Moran process, days")
    g.add_argument("--years", type=float, default=70.0)
    g.add_argument("--days-per-year", type=float, default=365.25, help="assumed conversion (registered)")
    g.add_argument("--b3-rel", type=float, default=0.01)
    g = p.add_argument_group("E1-E4 thresholds (registered)")
    g.add_argument("--e1-threshold", type=float, default=2.0)
    g.add_argument("--e2-support-loss", type=float, default=0.10)
    g.add_argument("--e2-refute-loss", type=float, default=0.50)
    g.add_argument("--e3-tau-days", type=float, default=1.0, help="cell cycle of the line, days (from the paper)")
    g.add_argument("--e3-N", type=ints, default=[1000, 4000], help="cells per human colonic crypt (from the paper)")
    g.add_argument("--e3-support-factor", type=float, default=3.0)
    g.add_argument("--e3-refute-factor", type=float, default=10.0)
    g.add_argument("--e4-u", type=float, default=1e-7, help="mutation rate per division (from the paper; not measured)")
    g.add_argument("--e4-tau0", type=float, default=1.0, help="stem-cell cycle, days (from the paper)")
    g.add_argument("--e4-age", type=float, default=70.0)
    g.add_argument("--e4-mult", type=float, default=10.0)
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        self_test(args)
        return
    defaults = parser.parse_args([])
    skip = {"only", "no_figure", "no_write", "self_test"}
    overrides = {k: str(v) for k, v in vars(args).items() if k not in skip and v != getattr(defaults, k)}
    if args.scale != 1.0:
        for k in ("n_moran", "n_linear_per_position", "n_linear_random", "a6_compartments", "a7_n", "a8_n",
                  "a9_compartments", "a10_n_line", "a10_n_pool"):
            setattr(args, k, max(50, int(getattr(args, k) * args.scale)))
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    def want(*ids):
        return not only or any(i in only for i in ids)

    t_start = time.time()
    ref = json.loads(load_verified(args.dataset_dir, "reference.json"))
    texts, file_report = load_sources(args.dataset_dir)
    for fr in file_report:
        print(f"[files] {fr['file']}: {fr['status']}")
    run = Run(args)
    if want("A1", "A2", "A"):
        crit_A1_A2(run)
    if want("A3", "A4", "A"):
        crit_A3_A4(run)
    if want("A5", "A"):
        crit_A5(run)
    if want("A6", "A"):
        crit_A6(run)
    if want("A7", "A"):
        crit_A7(run)
    if want("A8", "A"):
        crit_A8(run)
    if want("A9", "A"):
        crit_A9(run)
    if want("A10", "A"):
        crit_A10(run)
    if want("B", "B1", "B2", "B3"):
        crit_B(run, ref)
    if want("E", "E1", "E2", "E3", "E4"):
        crit_E(run, ref, texts)
    lean = lean_rule_tests(run)
    for t in lean:
        print(f"[lean-rule] {'PASS' if t['passed'] else 'FAIL'} {t['law']}: {t['rule']} ({t['detail']})")
    st = interpretation_status(run)
    status, why = overall_status(st)
    ab = [c for k, c in run.criteria.items() if k[0] in "AB"]
    derived = {"r_star": {str(N): r_star(N) for N in args.n_grid},
               "moran_mean_steps": {f"r={r},N={N}": dict(zip(("to_absorption", "to_fixation_given_fixation"), moran_times(r, N)))
                                    for N in args.n_grid for r in args.r_grid},
               "linear_mean_steps_from_stem": {f"r={r},N={N}": linear_fix_steps(r, N) for N in args.n_grid
                                               for r in list(args.r_grid) + [args.r_extra_linear]},
               "linear_generations_from_stem_neutral": {str(N): harmonic(N - 1) for N in args.n_grid}}
    out = {"model": SLUG, "script": "models/2003-nowak-linear-process.py", "seed": args.seed,
           "command_line": " ".join(sys.argv), "registered_parameters": not overrides, "overrides": overrides,
           "files": file_report, "criteria": run.criteria, "interpretation_status": st, "status": status,
           "status_rule": why,
           "internal_and_table_criteria_passed": f"{sum(c['passed'] is True for c in ab)}/{len(ab)}",
           "lean_rule_tests": lean, "data": run.data, "derived": derived, "timing_seconds": run.timing,
           "wall_clock_seconds": time.time() - t_start}
    print(f"[status] per interpretation: {st}")
    print(f"[status] internal and table criteria passed: {out['internal_and_table_criteria_passed']}; "
          f"Lean-rule tests passed: {sum(t['passed'] for t in lean)}/{len(lean)}")
    print(f"[status] {status} ({why})")
    if not args.no_write:
        write_metrics(run, args.dataset_dir / "metrics.csv")
        (args.dataset_dir / "run_output.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"[written] {args.dataset_dir / 'metrics.csv'}; {args.dataset_dir / 'run_output.json'}")
        if not args.no_figure:
            fig = args.media_dir / f"{SLUG}_comparison.png"
            make_figure(run, ref, fig)
            print(f"[written] {fig}")
    print(f"[done] wall clock {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
