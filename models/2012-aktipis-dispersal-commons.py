#!/usr/bin/env python3
"""
2012-aktipis-dispersal-commons.py
=================================
Resource depletion and the evolution of cell movement: a re-implementation of the agent-based model of

  Aktipis CA, Maley CC, Pepper JW (2012) Dispersal evolution in neoplasms: the role of disregulated
  metabolism in the evolution of cell motility. Cancer Prevention Research 5(2):266-275.
  doi:10.1158/1940-6207.CAPR-11-0004, PMID 21930797, PMC3273626.

plus a two-patch reduction and a whole-grid balance that are small enough to prove
(Lean 4: DispersalCommonsTwoPatch.lean, DispersalCommonsCapacity.lean in the Delphi worktree,
claim-sources/cancer-cell-cooperation/lean/).

What kind of evidence this is. The paper measures nothing: every number it reports is the output of its
authors' NetLogo program, which is not published. This script re-implements the program from the paper's
Methods, Tables 1 and 2 and Appendix and compares its output with what the paper reports. Agreement shows
that two programs agree. It does not show that tumours behave this way. Four words are kept apart:
  measured   a number from a paper or dataset        (none is used by this script)
  assumed    a modelling choice made here            (A1 to A10 below; each is a command-line option)
  simulated  what a program printed                  (the paper's reference numbers AND this script's output)
  proved     what Lean checked                       (rules T1 to T5 and the balance B1, tested here on the output)

The paper has no reuse licence. Its rules are restated in my own words and cited by section; no text or
figure of it is in this repository. The reference numbers live in
datasets/aktipis-dispersal-commons/reference.json (SHA-256 pinned below; a changed file is refused).

The model (section names are the paper's; claim ids are those of claim-sources/cancer-cell-cooperation):
  space      L x L torus of patches, L = 51 (State variables and scales); cells have continuous coordinates
  one step   for each cell in random order (Process overview and scheduling; Appendix, Model Schedule):
               M1 move with probability mu (one patch width along the heading, then a new random heading)
               M2 consume: energy += c, patch resource -= c
               M3 reproduce if energy is above the reproduction threshold: energy split between two
                  daughters on the same patch; one daughter's mu changes by N(0, sd); in experiments 2 and 3
                  that daughter switches type with probability nu
               M4 die if the patch resource is below the death threshold or the energy is below 0
             then for every patch: M5 renew by r; M6 diffuse a fraction delta to the 8 neighbours
  claims     cancer-game-2012-dispersal-evolution-01 (the simulation result), -02 (the inference to
             neoplasms, NOT tested here), cancer-coop-2016-cooperation-principles-05,
             cancer-coop-2015-tree-of-life-19

Assumptions (the paper is silent or ambiguous; model.md section 2 of the Delphi model folder):
  A1  consumption is literal: a cell gains c and its patch loses c even if the patch holds less
      (--intake literal | capped)
  A2  "above" the reproduction threshold and "below" the death threshold are strict inequalities
  A3  a mutated mu is clipped to [0, 1]
  A4  the mutating daughter is the new cell; a type switch is on that same daughter
  A5  daughters do not act in the step in which they are born
  A6  a cell belongs to the patch whose centre is nearest (here: floor of coordinates on [0, L))
  A7  the motility cost of experiment 3 is energy deducted at each move (--move-cost)
  A8  no upper limit on a patch's resource
  A9  a run is extinct if no cell is alive at its last step; its motility is left out
  A10 a daughter inherits its parent's heading, as NetLogo's hatch does (--daughter-heading inherit | random).
      This assumption was not listed in the pre-registered model.md; it is recorded as a deviation.
  The paper also contradicts itself on two values: renewal 1 (Experiment 1 text, Fig. 1 legend) or 0.1
  (Tables 1 and 2; the pre-registration misread Table 1 as giving 1); diffusion 0.001 in total (Tables 1, 2) or 0.01 to each of 8 neighbours (Appendix). The first of
  each is the default; the second is a sensitivity run.

Rules pinned in Lean and tested on this script's own output:
  T1  stayer_doomed          c > r: a cell that never moves is unfed at every step t with t(c-r) > x-theta-c
  T2/T4 two_patch_threshold  a lone stayer is fed through step H iff H(c-r) <= x-theta-c; a commuter
                             between two patches is fed for ever if c <= 2r
  T5  favoured_widens        the surpluses at which moving is favoured grow with c
  T3' commuter_doomed        c > 2r: the commuter too is eventually unfed
  B1  mean_field_balance     sum of consumption over T steps = T P r - (S_T - S_0); so c * mean N = P r
                             for a stationary stock (one_type_capacity, two_type_capacity)

Usage
  python models/2012-aktipis-dispersal-commons.py --self-test
  python models/2012-aktipis-dispersal-commons.py --benchmark
  python models/2012-aktipis-dispersal-commons.py --run exp1,control,exp2,exp3 --workers 6
  python models/2012-aktipis-dispersal-commons.py --analyze
  python models/2012-aktipis-dispersal-commons.py --single --c 1.5 --steps 20000 --warmup 10000
  python models/2012-aktipis-dispersal-commons.py --two-patch --c 1.5
Environment: Python 3 with numpy, scipy, matplotlib (the repository's requirements.txt). No other model
is imported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SLUG = "aktipis-dispersal-commons"
DATASET_DIR = ROOT / "datasets" / SLUG
REFERENCE_JSON = DATASET_DIR / "reference.json"
RUNS_JSONL = DATASET_DIR / "runs.jsonl"
METRICS_CSV = DATASET_DIR / "metrics.csv"
SUMMARY_JSON = DATASET_DIR / "summary.json"
MEDIA_DIR = ROOT / "docs" / "media"
COMPARISON_PNG = MEDIA_DIR / f"{SLUG}_comparison.png"

# The formal source is locked to a fingerprint: a changed reference file is refused.
EXPECTED_SHA256 = {
    "datasets/aktipis-dispersal-commons/reference.json":
        "3dda6aad639befadec79e6dd3fe1160c101d10ba7a120eb2558dcd37c289980c",
}

BASE_SEED = 20120207  # assumed (fixed in the pre-registration)
EXPERIMENT_NUMBER = {"exp1": 1, "exp2": 2, "exp3": 3, "control": 4,
                     "sens-diffusion": 5, "sens-renewal": 6, "sens-capped": 7,
                     "posthoc-scaled": 8, "posthoc-scaled-exp2": 9}   # NOT pre-registered; added after the first runs

# Levels of the three experiments. Source: Experiment 1, 2 and 3 descriptions of the paper.
C_LEVELS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]          # from the paper
COST_LEVELS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]  # from the paper
CONTROL_LEVELS = [1.5, 2.0, 2.5, 3.0]               # pre-registered (control_no_motility)
SENS_LEVELS = [1.0, 2.0]                            # pre-registered (sensitivity runs)

# Protocol. Source: Process overview and scheduling; Appendix, Observation.
PRIMARY_STEPS, PRIMARY_WARMUP, REPLICATES = 200_000, 100_000, 10   # from the paper
FALLBACK_STEPS, FALLBACK_WARMUP = 60_000, 30_000                    # pre-registered fallback
CONTROL_STEPS = 500                                                 # pre-registered
SENS_REPLICATES = 3                                                 # pre-registered
POSTHOC_UNIT = 0.1          # assumed; resource per unit of relative metabolic rate in the post-hoc reading


@dataclass(frozen=True)
class Params:
    """Every parameter of the model. `paper` = taken from the paper, `assumed` = chosen here."""
    L: int = 51                    # paper: 51 x 51 toroidal lattice (State variables and scales)
    renewal: float = 1.0           # paper: Experiment 1 text (Tables 1 and 2 print .1; see the docstring)
    diffusion: float = 0.001       # paper: Tables 1, 2 (Appendix prints .01 to each of 8 neighbours)
    theta: float = 1.0             # paper: death threshold, Table 1
    e_star: float = 50.0           # paper: reproduction threshold, Table 1
    mut_sd: float = 0.01           # paper: motility mutation, Table 1 and Appendix
    switch_rate: float = 0.01      # paper: neoplastic mutation per division, Table 1 (experiments 2, 3)
    c: float = 1.0                 # paper: metabolic rate of the single type (experiment 1), or of normal cells
    c_neo: float | None = None     # paper: metabolic rate of neoplastic cells; None = one cell type
    mu0: float = 0.001             # paper: initial motility rate, Table 1
    e0: float = 5.0                # paper: initial energy, Table 1
    r0_max: float = 50.0           # paper: initial resource uniform on 0 to 50, Table 1
    move_cost: float = 0.0         # values from the paper (experiment 3); charged per move: assumed (A7)
    intake: str = "literal"        # assumed (A1): "literal" or "capped"
    daughter_heading: str = "inherit"  # assumed (A10): "inherit" or "random"


X, Y, HD, EN, MU, TY, CC = range(7)   # rows of the cell-state array
NROW = 7
DEG = math.pi / 180.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference() -> dict:
    """Load the formal source and refuse a changed file."""
    if not REFERENCE_JSON.exists():
        raise FileNotFoundError(f"missing formal source: {REFERENCE_JSON}")
    actual = sha256_file(REFERENCE_JSON)
    expected = EXPECTED_SHA256["datasets/aktipis-dispersal-commons/reference.json"]
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {REFERENCE_JSON}: {actual} != pinned {expected}")
    ref = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
    ref["_by_id"] = {r["id"]: r for r in ref["reference"]}
    return ref


# =============================================================================================
# 1. The agent-based model
# =============================================================================================

class State:
    """Cells (columns of S), the patch index of each cell, and the resource of each patch."""
    __slots__ = ("S", "patch", "R")

    def __init__(self, S, patch, R):
        self.S, self.patch, self.R = S, patch, R


def init_state(p: Params, rng: np.random.Generator) -> State:
    """Initial state. Source: Table 1 and Fig. 1 legend: one cell in the middle of each patch, energy 5,
    motility 0.001, heading uniform on 0 to 359 degrees, resource uniform on 0 to 50; experiment 2 starts
    with normal cells only."""
    P = p.L * p.L
    R = rng.uniform(0.0, p.r0_max, P)
    S = np.empty((NROW, P))
    ii, jj = np.divmod(np.arange(P), p.L)
    S[X] = ii + 0.5
    S[Y] = jj + 0.5
    S[HD] = rng.integers(0, 360, P)
    S[EN] = p.e0
    S[MU] = p.mu0
    S[TY] = 0.0
    S[CC] = p.c
    return State(S, np.arange(P, dtype=np.int64), R)


def diffuse(R: np.ndarray, L: int, delta: float) -> np.ndarray:
    """M6. A fraction delta of each patch's resource leaves it, split evenly over the 8 neighbours on the
    torus (Tables 1, 2). Conserves the total."""
    A = R.reshape(L, L)
    box = A + np.roll(A, 1, 0) + np.roll(A, -1, 0)
    box = box + np.roll(box, 1, 1) + np.roll(box, -1, 1)
    return ((1.0 - delta) * A + (delta / 8.0) * (box - A)).ravel()


def step(st: State, rng: np.random.Generator, p: Params, broken: str | None = None) -> float:
    """One time step of the model; returns the total resource consumed in it.

    The paper's schedule is 'each cell in random order: move, consume, reproduce, die'. A cell's draw is
    made at its position after its own move and nothing a cell does later changes what it saw, so the same
    process is: all cells move; on each patch the cells draw in a uniformly random order; each cell is
    checked against what is left right after its own draw. `step_reference` below is the literal
    one-cell-at-a-time schedule; the self-test checks that both give the same state from the same draws.

    `broken` is used only by the self-test ("no-debit": cells gain energy but the patch is not debited),
    a deliberately wrong variant that the pinned rules must catch."""
    S, patch, R = st.S, st.patch, st.R
    n = S.shape[1]
    L = p.L
    consumed = 0.0
    if n:
        # M1 move (Appendix: move forward one patch width along the heading, then set the heading randomly)
        mv = np.flatnonzero(rng.random(n) < S[MU])
        nm = mv.size
        if nm:
            hd = S[HD, mv] * DEG
            x = (S[X, mv] + np.sin(hd)) % L      # NetLogo: heading 0 is up, clockwise
            y = (S[Y, mv] + np.cos(hd)) % L
            S[X, mv] = x
            S[Y, mv] = y
            S[HD, mv] = rng.integers(0, 360, nm)
            if p.move_cost:
                S[EN, mv] -= p.move_cost         # A7 (assumed)
            patch[mv] = (np.floor(x).astype(np.int64) % L) * L + (np.floor(y).astype(np.int64) % L)  # A6
        # M2 consume, in a random order within each patch
        key = rng.random(n)
        key += patch
        order = np.argsort(key)
        ps = patch[order]
        cs = S[CC, order]
        cum = np.cumsum(cs)
        newg = np.empty(n, dtype=bool)
        newg[0] = True
        np.not_equal(ps[1:], ps[:-1], out=newg[1:])
        first = np.flatnonzero(newg)
        gid = np.cumsum(newg)
        gid -= 1
        within = cum - (cum[first] - cs[first])[gid]   # resource drawn on the patch up to and including this cell
        Rp = R[ps]
        starve = np.empty(n, dtype=bool)
        if p.intake == "literal":                      # A1: energy += c, resource -= c (Appendix, Model Schedule)
            starve[order] = (Rp - within) < p.theta    # M4, first clause (A2: strictly below)
            intake = S[CC]
        else:                                          # sensitivity variant: a cell cannot draw what is not there
            Rpos = np.maximum(Rp, 0.0)
            hi = np.minimum(within, Rpos)
            lo = np.minimum(within - cs, Rpos)
            starve[order] = (Rp - hi) < p.theta
            intake = np.empty(n)
            intake[order] = hi - lo
        S[EN] += intake
        if broken != "no-debit":
            R -= np.bincount(patch, weights=intake, minlength=L * L)
        consumed = float(intake.sum())
        # M3 reproduce (Appendix: split the energy between two daughters on the same patch; the motility
        # rate mutates in one daughter by N(0, mut_sd); experiments 2, 3: that daughter may switch type)
        rep = np.flatnonzero(S[EN] > p.e_star)         # A2: strictly above
        nr = rep.size
        if nr:
            S[EN, rep] *= 0.5
            D = S[:, rep]                              # the new cell (A4), same coordinates as the parent
            D[MU] = np.clip(D[MU] + rng.normal(0.0, p.mut_sd, nr), 0.0, 1.0)   # A3
            if p.c_neo is not None:
                sw = rng.random(nr) < p.switch_rate
                D[TY, sw] = 1.0 - D[TY, sw]
                D[CC] = np.where(D[TY] > 0.5, p.c_neo, p.c)
            if p.daughter_heading == "random":         # A10 alternative
                D[HD] = rng.integers(0, 360, nr)
            dp = patch[rep]
        # M4 die (Appendix: patch resource below the death threshold, or internal stores below 0)
        dead = starve | (S[EN] < 0.0)
        if nr or dead.any():
            keep = ~dead
            if nr:                                     # A5: daughters join after the step
                st.S = np.concatenate((S[:, keep], D), axis=1)
                st.patch = np.concatenate((patch[keep], dp))
            else:
                st.S = S[:, keep]
                st.patch = patch[keep]
    # M5 renew, M6 diffuse (Process overview: after all cells, for every patch)
    R += p.renewal
    if p.diffusion:
        st.R = diffuse(R, L, p.diffusion)
    return consumed


def step_reference(st: State, rng: np.random.Generator, p: Params) -> float:
    """The paper's schedule taken literally: one cell at a time, in random order, each cell moves, consumes,
    reproduces and is checked for death before the next cell acts. Slow; used by the self-test only.
    It takes its random numbers from `rng` in the same sequence as `step`, so that with equal seeds the two
    must produce the same state. `step` sorts the same uniform numbers within each patch; here they order
    all cells at once, which induces the same order on every patch. The mutation deviates are assigned to
    reproducing cells by index, which relabels independent draws and changes nothing else."""
    S, patch, R = st.S, st.patch, st.R
    n = S.shape[1]
    L = p.L
    consumed = 0.0
    if n:
        movers = np.flatnonzero(rng.random(n) < S[MU])
        newhead = dict(zip(movers.tolist(), rng.integers(0, 360, movers.size).tolist())) if movers.size else {}
        order = np.argsort(rng.random(n))      # ONE random order over all cells, as the paper states it
        dead = np.zeros(n, dtype=bool)
        repro = []
        for i in order.tolist():
            if i in newhead:
                hd = S[HD, i] * DEG
                S[X, i] = (S[X, i] + math.sin(hd)) % L
                S[Y, i] = (S[Y, i] + math.cos(hd)) % L
                S[HD, i] = newhead[i]
                S[EN, i] -= p.move_cost
                patch[i] = (int(math.floor(S[X, i])) % L) * L + (int(math.floor(S[Y, i])) % L)
            q = patch[i]
            c = S[CC, i]
            take = c if p.intake == "literal" else min(c, max(R[q], 0.0))
            S[EN, i] += take
            R[q] -= take
            consumed += take
            if S[EN, i] > p.e_star:
                S[EN, i] *= 0.5
                repro.append(i)
            if R[q] < p.theta or S[EN, i] < 0.0:
                dead[i] = True
        repro.sort()
        nr = len(repro)
        if nr:
            rep = np.array(repro)
            D = S[:, rep]
            D[MU] = np.clip(D[MU] + rng.normal(0.0, p.mut_sd, nr), 0.0, 1.0)
            if p.c_neo is not None:
                sw = rng.random(nr) < p.switch_rate
                D[TY, sw] = 1.0 - D[TY, sw]
                D[CC] = np.where(D[TY] > 0.5, p.c_neo, p.c)
            if p.daughter_heading == "random":
                D[HD] = rng.integers(0, 360, nr)
            st.S = np.concatenate((S[:, ~dead], D), axis=1)
            st.patch = np.concatenate((patch[~dead], patch[rep]))
        else:
            st.S = S[:, ~dead]
            st.patch = patch[~dead]
    R += p.renewal
    if p.diffusion:
        st.R = diffuse(R, L, p.diffusion)
    return consumed


def simulate(p: Params, entropy, steps: int, warmup: int, series_every: int = 0,
             broken: str | None = None) -> dict:
    """Run the model and return the per-run quantities of the pre-registration: the mean number of cells of
    each type over the collection window (steps warmup..steps-1), the mean over collection steps of the mean
    motility rate of each type (steps with no cell of the type left out), whether the run is extinct, the
    resource stock at the start and end of the window and the consumption summed over it."""
    rng = np.random.default_rng(np.random.SeedSequence(list(entropy)))
    st = init_state(p, rng)
    two = p.c_neo is not None
    P = p.L * p.L
    T = steps - warmup
    half = warmup + T // 2
    n_sum = [0.0, 0.0]
    mu_sum = [0.0, 0.0]
    mu_cnt = [0, 0]
    mu_half = [[0.0, 0.0], [0.0, 0.0]]     # [half][type]
    mu_half_cnt = [[0, 0], [0, 0]]
    cons_window = 0.0
    cons_total = 0.0
    S_init = float(st.R.sum())
    S_start = S_init if warmup == 0 else None
    n_window_start = st.S.shape[1] if warmup == 0 else 0     # cells alive when the window opens
    extinct_step = None
    series = []
    t = 0
    for t in range(steps):
        if t == warmup and warmup > 0:
            S_start = float(st.R.sum())
            n_window_start = st.S.shape[1]
        cons = step(st, rng, p, broken)
        cons_total += cons
        S = st.S
        n = S.shape[1]
        if t >= warmup:
            cons_window += cons
            if two:
                n1 = float(S[TY].sum())
                m1 = float(S[MU] @ S[TY])
                n0 = n - n1
                m0 = float(S[MU].sum()) - m1
            else:
                n0, n1, m0, m1 = float(n), 0.0, float(S[MU].sum()), 0.0
            h = 0 if t < half else 1
            n_sum[0] += n0
            n_sum[1] += n1
            if n0 > 0:
                v = m0 / n0
                mu_sum[0] += v
                mu_cnt[0] += 1
                mu_half[h][0] += v
                mu_half_cnt[h][0] += 1
            if n1 > 0:
                v = m1 / n1
                mu_sum[1] += v
                mu_cnt[1] += 1
                mu_half[h][1] += v
                mu_half_cnt[h][1] += 1
        if series_every and t % series_every == 0:
            if two:
                n1 = float(S[TY].sum())
                m1 = float(S[MU] @ S[TY])
                series.append([t, n - n1, n1, (float(S[MU].sum()) - m1) / (n - n1) if n - n1 > 0 else None,
                               m1 / n1 if n1 > 0 else None])
            else:
                series.append([t, n, 0, float(S[MU].mean()) if n else None, None])
        if n == 0:
            extinct_step = t
            break
    S_after = float(st.R.sum())               # stock after step t
    left = steps - 1 - t                      # steps not simulated because no cell was left
    # With no cells the stock grows by P r per step and diffusion conserves it (B1 with C = 0).
    S_end = S_after + left * P * p.renewal
    if S_start is None:                       # extinct before the window opened
        S_start = S_after + (warmup - 1 - t) * P * p.renewal
    n_final = st.S.shape[1]
    out = {
        "extinct": n_final == 0,
        "extinct_step": extinct_step,
        "n_final": n_final,
        "n_window_start": n_window_start,
        # cells are counted at the end of each step (after births and deaths); the cells that draw in a step
        # are those alive at its start, so sum of consumers = sum of counts - n_final + n_window_start
        "n_mean": [n_sum[0] / T, n_sum[1] / T],
        "mu_mean": [mu_sum[i] / mu_cnt[i] if mu_cnt[i] else None for i in (0, 1)],
        "mu_steps": mu_cnt,
        "mu_first_half": [mu_half[0][i] / mu_half_cnt[0][i] if mu_half_cnt[0][i] else None for i in (0, 1)],
        "mu_second_half": [mu_half[1][i] / mu_half_cnt[1][i] if mu_half_cnt[1][i] else None for i in (0, 1)],
        "S_init": S_init, "S_start": S_start, "S_end": S_end,
        "consumption_window": cons_window, "consumption_total": cons_total,
        "window_steps": T, "steps": steps, "warmup": warmup,
        # B1 on the window: sum C = T P r - (S_end - S_start); residual relative to T P r
        "balance_residual": abs(cons_window - (T * P * p.renewal - (S_end - S_start))) / (T * P * p.renewal),
        # B1 on the whole run
        "balance_residual_total": abs(cons_total - (steps * P * p.renewal - (S_end - S_init))) / (steps * P * p.renewal),
    }
    if series_every:
        out["series"] = series
    return out


# =============================================================================================
# 2. The two-patch reduction (model.md section 5; Lean: DispersalCommonsTwoPatch)
# =============================================================================================

def stayer_first_unfed(x, c, r, theta, e=0, tmax=10**6):
    """First step at which a cell that never moves is unfed (own draw leaves the patch below theta), when
    co-residents draw `e` per step; None if fed through tmax. Recursion of `stay` in the Lean file:
    x_{t+1} = x_t - c - e + r."""
    for t in range(tmax + 1):
        if x - c < theta:
            return t
        x = x - c - e + r
    return None


def commuter_first_unfed(x, y, c, r, theta, tmax=10**4):
    """First step at which a cell that changes patch after every step is unfed; None if fed through tmax.
    Recursion of `commute` in the Lean file: (a, b) -> (b + r, a - c + r)."""
    a, b = x, y
    for t in range(tmax + 1):
        if a - c < theta:
            return t
        a, b = b + r, a - c + r
    return None


def stayer_fed_through(x, c, r, theta, H) -> bool:
    """Direct evaluation: is a lone stayer fed at every step 0..H?"""
    u = stayer_first_unfed(x, c, r, theta, 0, tmax=H)
    return u is None


def rule_T4(x, c, r, theta, H) -> bool:
    """two_patch_threshold, second part: fed through H iff H (c - r) <= x - theta - c (needs x - c >= theta)."""
    return H * (c - r) <= x - theta - c


def rule_T4_broken(x, c, r, theta, H) -> bool:
    """A deliberately wrong threshold (forgets the cell's own first draw). The self-test must reject it."""
    return H * (c - r) <= x - theta


def c_star(x, theta, r, H):
    """Consumption above which moving is favoured over a horizon H: s < H (c - r) with s = x - theta - c,
    solved for c (moving_favoured_iff)."""
    return (x - theta + H * r) / (H + 1)


def t1_bound(x_max, c, r, theta) -> int:
    """stayer_doomed: with c > r every cell on a patch that started at or below x_max and that nobody
    entered is unfed at the first step t with t (c - r) > x_max - theta - c."""
    return math.floor((x_max - theta - c) / (c - r)) + 1


# =============================================================================================
# 3. Experiments
# =============================================================================================

def make_jobs(exp: str, steps: int, warmup: int, base: Params, replicates: int | None = None,
              levels=None) -> list[dict]:
    """The runs of one experiment. The seed of a run is [BASE_SEED, experiment number, level index, replicate]."""
    jobs = []
    if exp == "exp1":
        lv, reps = levels or C_LEVELS, replicates or REPLICATES
        mk = lambda c: replace(base, c=c, c_neo=None)
        st, wu = steps, warmup
    elif exp == "exp2":
        lv, reps = levels or C_LEVELS, replicates or REPLICATES
        mk = lambda c: replace(base, c=1.0, c_neo=c)                       # normal cells consume 1 (Experiment 2)
        st, wu = steps, warmup
    elif exp == "exp3":
        lv, reps = levels or COST_LEVELS, replicates or REPLICATES
        mk = lambda k: replace(base, c=1.0, c_neo=1.5, move_cost=k)        # Experiment 3: neoplastic rate 1.5
        st, wu = steps, warmup
    elif exp == "control":
        # Pre-registered control: movement off, no mutation, no diffusion; run until extinct or 500 steps.
        lv, reps = levels or CONTROL_LEVELS, replicates or REPLICATES
        mk = lambda c: replace(base, c=c, c_neo=None, mu0=0.0, mut_sd=0.0, diffusion=0.0)
        st, wu = CONTROL_STEPS, 0
    elif exp == "sens-diffusion":
        lv, reps = levels or SENS_LEVELS, replicates or SENS_REPLICATES
        mk = lambda c: replace(base, c=c, c_neo=None, diffusion=0.08)      # Appendix: .01 to each of 8 neighbours
        st, wu = steps, warmup
    elif exp == "sens-renewal":
        lv, reps = levels or SENS_LEVELS, replicates or SENS_REPLICATES
        mk = lambda c: replace(base, c=c, c_neo=None, renewal=0.1)         # Tables 1 and 2, rates literal
        st, wu = steps, warmup
    elif exp == "sens-capped":
        lv, reps = levels or SENS_LEVELS, replicates or SENS_REPLICATES
        mk = lambda c: replace(base, c=c, c_neo=None, intake="capped")     # alternative to A1
        st, wu = steps, warmup
    elif exp == "posthoc-scaled":
        # NOT pre-registered, feeds no criterion. A reading that reconciles the renewal of .1 in Tables 1
        # and 2 with the Experiment 1 text ("relative" rates; a location receives what one cell at rate 1
        # consumes) and with the cell numbers of Fig. 2a (2601 / rate): one unit of relative rate draws 0.1
        # unit of resource per step and a patch regains 0.1 per step. P r / c is the same as in the literal
        # reading; what changes is how fast a patch is drawn down against the thresholds 1 and 50. ASSUMED.
        lv, reps = levels or C_LEVELS, replicates or SENS_REPLICATES
        mk = lambda c: replace(base, c=POSTHOC_UNIT * c, c_neo=None, renewal=POSTHOC_UNIT)
        st, wu = steps, warmup
    elif exp == "posthoc-scaled-exp2":
        # NOT pre-registered: experiment 2 under the same reading (normal cells at relative rate 1).
        lv, reps = levels or C_LEVELS, replicates or SENS_REPLICATES
        mk = lambda c: replace(base, c=POSTHOC_UNIT * 1.0, c_neo=POSTHOC_UNIT * c, renewal=POSTHOC_UNIT)
        st, wu = steps, warmup
    else:
        raise ValueError(f"unknown experiment {exp}")
    all_levels = {"exp1": C_LEVELS, "exp2": C_LEVELS, "exp3": COST_LEVELS, "control": CONTROL_LEVELS,
                  "posthoc-scaled": C_LEVELS, "posthoc-scaled-exp2": C_LEVELS}.get(exp, SENS_LEVELS)
    for level in lv:
        li = all_levels.index(level) if level in all_levels else 100 + lv.index(level)
        for rep in range(reps):
            jobs.append({"exp": exp, "level": level, "level_index": li, "rep": rep, "steps": st, "warmup": wu,
                         "params": asdict(mk(level)),
                         "entropy": [BASE_SEED, EXPERIMENT_NUMBER[exp], li, rep]})
    return jobs


def job_key(j: dict) -> str:
    return json.dumps([j["exp"], j["level"], j["rep"], j["steps"], j["warmup"], j["params"], j["entropy"]], sort_keys=True)


def run_job(job: dict) -> dict:
    t0 = time.time()
    p = Params(**job["params"])
    res = simulate(p, job["entropy"], job["steps"], job["warmup"],
                   series_every=max(1, job["steps"] // 100) if job["exp"] != "control" else 0)
    out = dict(job)
    out["result"] = res
    out["wall_seconds"] = round(time.time() - t0, 2)
    return out


def load_runs(path: Path = RUNS_JSONL) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_experiments(exps: list[str], steps: int, warmup: int, base: Params, workers: int,
                    replicates: int | None, levels) -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    done = {job_key(r) for r in load_runs()}
    jobs = []
    for e in exps:
        jobs += [j for j in make_jobs(e, steps, warmup, base, replicates, levels) if job_key(j) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {RUNS_JSONL.name}), {workers} workers", flush=True)
    if not jobs:
        return
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool, RUNS_JSONL.open("a") as f:
        for k, out in enumerate(pool.imap_unordered(run_job, jobs), 1):
            f.write(json.dumps(out) + "\n")
            f.flush()
            r = out["result"]
            print(f"[{k}/{len(jobs)} {time.time() - t0:7.0f}s] {out['exp']} level={out['level']} rep={out['rep']} "
                  f"N={r['n_mean'][0]:.0f}/{r['n_mean'][1]:.0f} mu={r['mu_mean']} extinct={r['extinct']} "
                  f"({out['wall_seconds']}s)", flush=True)


# =============================================================================================
# 4. Analysis: every pre-registered criterion, the metrics table and the figure
# =============================================================================================

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _sem(xs):
    xs = [x for x in xs if x is not None]
    return float(np.std(xs, ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else None


REGISTERED = {"exp1": "exp1", "exp2": "exp2", "exp3": "exp3", "control": "control"}
# Not pre-registered: the same evaluation applied to the runs of the post-hoc reading. Its outcomes are
# reported under "post_hoc_not_pre_registered" and never enter the criteria or the status.
POSTHOC = {"exp1": "posthoc-scaled", "exp2": "posthoc-scaled-exp2", "exp3": None, "control": None}


def _evaluate(runs: list, R: dict, steps: int, warmup: int, names: dict):
    """Evaluate the pre-registered criteria C1 to C10 on the runs named by `names` (experiment -> name in
    runs.jsonl). Returns (criteria, numbers, rows of the metrics table)."""
    from scipy import stats
    # P r / c with c the rate as the paper labels it. In the registered reading r = 1 and a cell draws c;
    # in the post-hoc reading both are multiplied by 0.1, which leaves P r / c unchanged.
    P_r = 51 * 51 * 1.0

    def sel(exp, level=None, st=steps, wu=warmup):
        name = names.get(exp, exp)
        if name is None:
            return []
        if exp == "control":
            st, wu = CONTROL_STEPS, 0
        rs = [r for r in runs if r["exp"] == name and r["steps"] == st and r["warmup"] == wu
              and (level is None or r["level"] == level)]
        return sorted(rs, key=lambda r: (r["level"], r["rep"]))

    rows = []       # metrics.csv

    def metric(quantity, exp, level, ref_id, sim, criterion, tol=None, sd=None, n=None, note=""):
        refv = R[ref_id]["value"] if ref_id else None
        res = (sim - refv) if (sim is not None and refv is not None) else None
        rel = (res / refv) if (res is not None and refv) else None
        ok = (abs(rel) <= tol) if (rel is not None and tol is not None) else None
        rows.append({"quantity": quantity, "experiment": exp, "level": level,
                     "reference_id": ref_id or "", "reference_value": refv,
                     "reference_kind": (R[ref_id]["kind"].split(" (")[0] if ref_id else ""),
                     "simulated_value": sim, "simulated_sem": sd, "n_runs": n,
                     "residual": res, "relative_residual": rel, "tolerance": tol,
                     "within_tolerance": ok, "criterion": criterion, "note": note})
        return ok

    crit = {}
    numbers = {}

    # ---- Experiment 1 ------------------------------------------------------------------------
    e1 = {c: sel("exp1", c) for c in C_LEVELS}
    have1 = all(len(e1[c]) == REPLICATES for c in C_LEVELS)
    if have1:
        xs, ys = [], []
        per = {}
        for c in C_LEVELS:
            alive = [r for r in e1[c] if not r["result"]["extinct"]]
            mus = [r["result"]["mu_mean"][0] for r in alive]
            ns_all = [r["result"]["n_mean"][0] for r in e1[c]]
            ns_alive = [r["result"]["n_mean"][0] for r in alive]
            per[c] = {"n_runs": len(e1[c]), "extinct": len(e1[c]) - len(alive),
                      "motility_mean": _mean(mus), "motility_sem": _sem(mus), "motility_runs": mus,
                      "n_cells_mean_all_runs": _mean(ns_all), "n_cells_mean_surviving": _mean(ns_alive),
                      "n_cells_runs": ns_all, "capacity_P_r_over_c": P_r / c,
                      # moves between two divisions of a lineage: mu * E* / (2 * resource drawn per step)
                      "moves_per_generation": (_mean(mus) * 50.0 / (2 * e1[c][0]["params"]["c"])) if mus else None,
                      "extinct_steps": [r["result"]["extinct_step"] for r in e1[c] if r["result"]["extinct"]]}
            xs += [c] * len(mus)
            ys += mus
        numbers["exp1"] = per
        levels_with_3 = sum(1 for c in C_LEVELS if len(per[c]["motility_runs"]) >= 3)
        levels_used = sorted(set(xs))
        if len(levels_used) >= 2:
            lr = stats.linregress(xs, ys)
            p_one = lr.pvalue / 2 if lr.slope > 0 else 1 - lr.pvalue / 2
            numbers["exp1_regression"] = {"slope": lr.slope, "intercept": lr.intercept, "R2": lr.rvalue ** 2,
                                          "p_one_sided": p_one, "n_runs": len(xs), "levels_in_regression": levels_used,
                                          "levels_with_at_least_3_surviving_runs": levels_with_3}
            metric("OLS R^2 of evolved motility on c", "exp1", "all", "exp1.motility_regression_R2", lr.rvalue ** 2, "C1",
                   n=len(xs), note=f"slope {lr.slope:.5f}, one-sided p {p_one:.3g}; levels with a non-extinct run: {levels_used}")
            c1_dir = lr.slope > 0 and p_one < 0.05
            c1 = lr.slope > 0 and p_one < 0.001 and lr.rvalue ** 2 >= 0.90
            crit["C1"] = {"pass": bool(c1), "direction_reproduced": bool(c1_dir),
                          "meaningful_by_preregistration": bool(levels_with_3 >= 3),
                          "detail": f"slope {lr.slope:.5f}, R^2 {lr.rvalue ** 2:.4f}, one-sided p {p_one:.3g}, {len(xs)} non-extinct runs "
                                    f"at {len(levels_used)} of 6 levels ({levels_with_3} levels with at least 3 non-extinct runs)"
                                    + ("" if c1 or not c1_dir else "; direction reproduced, linearity not")}
            if levels_with_3 < 3:
                # prereg.json, inconclusive_if, first clause: with fewer than three levels holding at least
                # three non-extinct runs the regression has no meaning. The criterion is then neither passed
                # nor failed, whatever the fitted numbers are.
                crit["C1"].update({"pass": None, "outcome": "inconclusive", "met_as_written": bool(c1),
                                   "direction_reproduced": None, "direction_in_the_runs_that_exist": bool(c1_dir)})
                crit["C1"]["detail"] += ("; INCONCLUSIVE by the pre-registration: fewer than three levels have at least three "
                                         "non-extinct runs, so the regression has no meaning")
        else:
            numbers["exp1_regression"] = {"slope": None, "intercept": None, "R2": None, "p_one_sided": None, "n_runs": len(xs),
                                          "levels_in_regression": levels_used, "levels_with_at_least_3_surviving_runs": levels_with_3}
            crit["C1"] = {"pass": None, "outcome": "inconclusive", "direction_reproduced": None, "meaningful_by_preregistration": False,
                          "detail": f"no regression possible: non-extinct runs at {len(levels_used)} level(s) only"}
        oks = []
        for c in C_LEVELS:
            if per[c]["motility_runs"]:
                oks.append(metric("evolved motility rate", "exp1", c, f"exp1.motility.c{c:g}", per[c]["motility_mean"],
                                  "C2", 0.25, per[c]["motility_sem"], len(per[c]["motility_runs"])))
        crit["C2"] = {"pass": bool(all(oks)), "detail": f"{sum(oks)} of {len(oks)} compared levels within 25% of the Fig. 2b read-off"}
        oks = [metric("number of cells", "exp1", c, f"exp1.n_cells.c{c:g}", per[c]["n_cells_mean_all_runs"], "C3", 0.05,
                      _sem(per[c]["n_cells_runs"]), per[c]["n_runs"]) for c in [0.5, 1.0, 1.5, 2.0]]
        for c in [2.5, 3.0]:
            metric("number of cells (all runs)", "exp1", c, f"exp1.n_cells.c{c:g}", per[c]["n_cells_mean_all_runs"], "none (context)",
                   None, _sem(per[c]["n_cells_runs"]), per[c]["n_runs"])
            if per[c]["n_cells_mean_surviving"] is not None:
                metric("number of cells (surviving runs)", "exp1", c, f"exp1.n_cells_surviving.c{c:g}",
                       per[c]["n_cells_mean_surviving"], "none (context)", None, None, per[c]["n_runs"] - per[c]["extinct"])
        crit["C3"] = {"pass": bool(all(oks)), "detail": f"{sum(oks)} of 4 levels within 5% of the Fig. 2a read-off"}
        ext = {c: per[c]["extinct"] for c in C_LEVELS}
        metric("extinct runs", "exp1", 2.5, "exp1.extinct.c2.5", ext[2.5], "C4", n=10)
        metric("extinct runs", "exp1", 3.0, "exp1.extinct.c3", ext[3.0], "C4", n=10)
        c4 = all(ext[c] == 0 for c in [0.5, 1.0, 1.5, 2.0]) and 5 <= ext[2.5] <= 10 and 5 <= ext[3.0] <= 10
        crit["C4"] = {"pass": bool(c4), "detail": "extinct runs of 10 per level: " + ", ".join(f"c={c:g}: {ext[c]}" for c in C_LEVELS)}
        # drift flag (convergence check)
        drift = []
        for c in C_LEVELS:
            for r in e1[c]:
                a, b = r["result"]["mu_first_half"][0], r["result"]["mu_second_half"][0]
                if not r["result"]["extinct"] and a is not None and b is not None:
                    drift.append(abs(a - b) / ((a + b) / 2) > 0.10)
        numbers["exp1_drifting_runs"] = {"flagged": int(sum(drift)), "of_non_extinct": len(drift),
                                         "more_than_20pct": bool(drift and sum(drift) / len(drift) > 0.20)}
        # capacity (C10, second part)
        cap_ok = []
        for c in [0.5, 1.0, 1.5, 2.0]:
            for r in e1[c]:
                if not r["result"]["extinct"]:
                    cap_ok.append(abs(r["result"]["n_mean"][0] - P_r / c) / (P_r / c) <= 0.02)
            metric("number of cells against P r / c", "exp1", c, None, per[c]["n_cells_mean_surviving"], "C10",
                   note=f"P r / c = {P_r / c:.1f}; relative difference {(per[c]['n_cells_mean_surviving'] - P_r / c) / (P_r / c):+.4f}"
                   if per[c]["n_cells_mean_surviving"] is not None else "no surviving run")
        numbers["exp1_capacity"] = {"runs_within_2pct": int(sum(cap_ok)), "of": len(cap_ok)}
    else:
        for k in ("C1", "C2", "C3", "C4"):
            crit[k] = {"pass": None, "detail": "not run: experiment 1 incomplete at this protocol"}

    # ---- Experiment 2 ------------------------------------------------------------------------
    e2 = {c: sel("exp2", c) for c in C_LEVELS}
    have2 = all(len(e2[c]) == REPLICATES for c in C_LEVELS)
    if have2:
        per = {}
        c5_parts, c7_oks = {}, []
        for c in C_LEVELS:
            rs = e2[c]
            pairs = [(r["result"]["mu_mean"][0], r["result"]["mu_mean"][1]) for r in rs
                     if r["result"]["mu_mean"][0] is not None and r["result"]["mu_mean"][1] is not None]
            nor = [a for a, _ in pairs]
            neo = [b for _, b in pairs]
            share = [r["result"]["n_mean"][1] / (r["result"]["n_mean"][0] + r["result"]["n_mean"][1])
                     for r in rs if r["result"]["n_mean"][0] + r["result"]["n_mean"][1] > 0]
            if len(pairs) >= 2:
                alt = "greater" if c > 1 else ("less" if c < 1 else "two-sided")
                tt = stats.ttest_rel(neo, nor, alternative=alt)
                tval, pval = float(tt.statistic), float(tt.pvalue)
            else:
                alt, tval, pval = None, None, None
            per[c] = {"n_runs": len(rs), "paired_runs": len(pairs), "extinct": sum(r["result"]["extinct"] for r in rs),
                      "motility_normal": _mean(nor), "motility_normal_sem": _sem(nor),
                      "motility_neoplastic": _mean(neo), "motility_neoplastic_sem": _sem(neo),
                      "n_normal": _mean([r["result"]["n_mean"][0] for r in rs]),
                      "n_neoplastic": _mean([r["result"]["n_mean"][1] for r in rs]),
                      "neoplastic_share": _mean(share), "paired_t": tval, "paired_p": pval, "alternative": alt,
                      "consumption_weighted_cells": _mean([r["result"]["n_mean"][0] * 1.0 + r["result"]["n_mean"][1] * c for r in rs])}
            if c > 1:
                c5_parts[c] = (pval is not None and per[c]["motility_neoplastic"] > per[c]["motility_normal"] and pval < 0.05)
            elif c < 1:
                c5_parts[c] = (pval is not None and per[c]["motility_neoplastic"] < per[c]["motility_normal"] and pval < 0.05)
            else:
                c5_parts[c] = (pval is not None and pval > 0.05)
            c7_oks.append(metric("motility rate, normal cells", "exp2", c, f"exp2.motility_normal.c{c:g}", per[c]["motility_normal"],
                                 "C7", 0.25, per[c]["motility_normal_sem"], len(pairs)))
            c7_oks.append(metric("motility rate, neoplastic cells", "exp2", c, f"exp2.motility_neoplastic.c{c:g}",
                                 per[c]["motility_neoplastic"], "C7", 0.25, per[c]["motility_neoplastic_sem"], len(pairs)))
            metric("number of normal cells", "exp2", c, f"exp2.n_normal.c{c:g}", per[c]["n_normal"], "none (context)", n=len(rs))
            metric("number of neoplastic cells", "exp2", c, f"exp2.n_neoplastic.c{c:g}", per[c]["n_neoplastic"], "none (context)", n=len(rs))
            refshare = R[f"exp2.n_neoplastic.c{c:g}"]["value"] / (R[f"exp2.n_neoplastic.c{c:g}"]["value"] + R[f"exp2.n_normal.c{c:g}"]["value"])
            sh = per[c]["neoplastic_share"]
            rows.append({"quantity": "neoplastic share of cells", "experiment": "exp2", "level": c, "reference_id": "derived from exp2.n_*",
                         "reference_value": refshare, "reference_kind": "derived from figure read-offs",
                         "simulated_value": sh, "simulated_sem": _sem(share), "n_runs": len(share),
                         "residual": None if sh is None else sh - refshare, "relative_residual": None if sh is None else (sh - refshare) / refshare,
                         "tolerance": None, "within_tolerance": None, "criterion": "C6", "note": ""})
        numbers["exp2"] = per
        # Fail criterion of C5: the direction is NOT reproduced if neoplastic motility is not above normal at
        # two or more of the four rates above 1 (means compared; the significance is in the pass criterion).
        above = sum(1 for c in [1.5, 2.0, 2.5, 3.0] if per[c]["motility_neoplastic"] is not None
                    and per[c]["motility_normal"] is not None and per[c]["motility_neoplastic"] > per[c]["motility_normal"])
        above_sig = sum(1 for c in [1.5, 2.0, 2.5, 3.0] if c5_parts[c])
        numbers["exp2_direction"] = {"rates_above_1_with_neoplastic_mean_above_normal": above, "of": 4,
                                     "of_which_with_one_sided_paired_p_below_0.05": above_sig,
                                     "comparisons_as_stated": int(sum(bool(v) for v in c5_parts.values())), "comparisons": 6}
        crit["C5"] = {"pass": bool(all(c5_parts.values())), "direction_reproduced": bool(above >= 3),
                      "detail": "; ".join(f"c_neo={c:g}: neo {per[c]['motility_neoplastic']:.4f} vs normal {per[c]['motility_normal']:.4f}, "
                                          f"t={per[c]['paired_t']:.2f}, p={per[c]['paired_p']:.3g} ({per[c]['alternative']}) -> {'as stated' if c5_parts[c] else 'NOT as stated'}"
                                          if per[c]["paired_t"] is not None else f"c_neo={c:g}: no paired runs"
                                          for c in C_LEVELS) + f"; neoplastic mean above normal at {above} of 4 rates above 1 ({above_sig} of 4 with p < 0.05)"}
        shares = {c: per[c]["neoplastic_share"] for c in C_LEVELS}
        c6a = all(shares[c] is not None and 0 < shares[c] < 0.5 for c in [1.5, 2.0, 2.5, 3.0])
        defined = {c: v for c, v in shares.items() if v is not None}
        c6b = bool(defined) and max(defined, key=defined.get) == 1.0
        crit["C6"] = {"pass": bool(c6a and c6b),
                      "detail": "mean neoplastic share: " + ", ".join(f"c_neo={c:g}: " + ("no cells in any run" if shares[c] is None else f"{shares[c]:.3f}") for c in C_LEVELS)
                                + f"; between 0 and 0.5 at every rate above 1: {c6a}; highest at rate 1: {c6b}"}
        crit["C7"] = {"pass": bool(all(c7_oks)), "detail": f"{sum(bool(o) for o in c7_oks)} of {len(c7_oks)} values within 25% of the Fig. 4b read-off"
                                + ("" if all(o is not None for o in c7_oks) else f" ({sum(o is None for o in c7_oks)} have no simulated value: type absent)")}
    else:
        for k in ("C5", "C6", "C7"):
            crit[k] = {"pass": None, "detail": "not run: experiment 2 incomplete at this protocol"}

    # ---- Experiment 3 ------------------------------------------------------------------------
    e3 = {k: sel("exp3", k) for k in COST_LEVELS}
    have3 = all(len(e3[k]) == REPLICATES for k in COST_LEVELS)
    if have3:
        per = {}
        for k in COST_LEVELS:
            rs = e3[k]
            nor = [r["result"]["mu_mean"][0] for r in rs if r["result"]["mu_mean"][0] is not None]
            neo = [r["result"]["mu_mean"][1] for r in rs if r["result"]["mu_mean"][1] is not None]
            per[k] = {"n_runs": len(rs), "motility_normal": _mean(nor), "motility_normal_sem": _sem(nor),
                      "motility_neoplastic": _mean(neo), "motility_neoplastic_sem": _sem(neo),
                      "n_normal": _mean([r["result"]["n_mean"][0] for r in rs]),
                      "n_neoplastic": _mean([r["result"]["n_mean"][1] for r in rs]),
                      "extinct": sum(r["result"]["extinct"] for r in rs)}
            metric("motility rate, normal cells", "exp3", k, f"exp3.motility_normal.k{k:g}", per[k]["motility_normal"], "C8 (orderings only)",
                   None, per[k]["motility_normal_sem"], len(nor))
            metric("motility rate, neoplastic cells", "exp3", k, f"exp3.motility_neoplastic.k{k:g}", per[k]["motility_neoplastic"],
                   "C8 (orderings only)", None, per[k]["motility_neoplastic_sem"], len(neo))
            metric("number of normal cells", "exp3", k, f"exp3.n_normal.k{k:g}", per[k]["n_normal"], "none (context)", n=len(rs))
            metric("number of neoplastic cells", "exp3", k, f"exp3.n_neoplastic.k{k:g}", per[k]["n_neoplastic"], "none (context)", n=len(rs))
        numbers["exp3"] = per
        parts = {}
        for name, key in (("normal", "motility_normal"), ("neoplastic", "motility_neoplastic")):
            v = [per[k][key] for k in COST_LEVELS]
            if all(x is not None for x in v):
                rho = float(stats.spearmanr(COST_LEVELS, v).statistic)
                parts[name] = {"cost0.05_below_cost0": bool(v[-1] < v[0]), "spearman": rho, "ok": bool(v[-1] < v[0] and rho <= -0.8)}
            else:
                parts[name] = {"cost0.05_below_cost0": None, "spearman": None, "ok": False}
        n_above = sum(1 for k in COST_LEVELS if per[k]["motility_neoplastic"] is not None and per[k]["motility_normal"] is not None
                      and per[k]["motility_neoplastic"] > per[k]["motility_normal"])
        fmt = lambda x: "undefined (type absent at some cost)" if x is None else f"{x:.2f}"
        numbers["exp3_orderings"] = {**parts, "neoplastic_above_normal_costs": n_above, "of": 6}
        crit["C8"] = {"pass": bool(parts["normal"]["ok"] and parts["neoplastic"]["ok"] and n_above == 6),
                      "detail": f"normal: Spearman {fmt(parts['normal']['spearman'])}, cost 0.05 below cost 0: {parts['normal']['cost0.05_below_cost0']}; "
                                f"neoplastic: Spearman {fmt(parts['neoplastic']['spearman'])}, cost 0.05 below cost 0: {parts['neoplastic']['cost0.05_below_cost0']}; "
                                f"neoplastic above normal at {n_above} of 6 costs"}
    else:
        crit["C8"] = {"pass": None, "detail": "not run: experiment 3 incomplete at this protocol"}

    # ---- Control: the pinned rule T1 on the agent-based model (C9) ----------------------------
    ctl = {c: sel("control", c) for c in CONTROL_LEVELS}
    if all(len(ctl[c]) == REPLICATES for c in CONTROL_LEVELS):
        per, ok_all = {}, True
        for c in CONTROL_LEVELS:
            bound = t1_bound(50.0, c, 1.0, 1.0)
            es = [r["result"]["extinct_step"] for r in ctl[c]]
            ok = all(e is not None and e <= bound for e in es)
            ok_all &= ok
            per[c] = {"T1_bound_step": bound, "extinct_steps": es, "runs_extinct_by_bound": sum(1 for e in es if e is not None and e <= bound), "of": len(es)}
            rows.append({"quantity": "last step with a living cell, movement off", "experiment": "control", "level": c,
                         "reference_id": "theorem stayer_doomed (T1)", "reference_value": bound, "reference_kind": "proved bound (Lean)",
                         "simulated_value": max(e for e in es if e is not None) if any(e is not None for e in es) else None,
                         "simulated_sem": None, "n_runs": len(es), "residual": None, "relative_residual": None, "tolerance": None,
                         "within_tolerance": ok, "criterion": "C9", "note": "simulated value is the latest extinction step over the runs; must be <= the bound"})
        numbers["control"] = per
        crit["C9"] = {"pass": bool(ok_all), "detail": "; ".join(f"c={c:g}: {per[c]['runs_extinct_by_bound']} of {per[c]['of']} runs extinct by step {per[c]['T1_bound_step']} (latest {max((e for e in per[c]['extinct_steps'] if e is not None), default='none')})" for c in CONTROL_LEVELS)}
    else:
        crit["C9"] = {"pass": None, "detail": "not run: control incomplete"}

    # ---- B1 on every run (C10) ----------------------------------------------------------------
    evo = [r for e in ("exp1", "exp2", "exp3") for r in sel(e)]
    if evo and have1:
        worst = max(r["result"]["balance_residual"] for r in evo)
        cap = numbers["exp1_capacity"]
        c10 = worst < 1e-9 and cap["runs_within_2pct"] == cap["of"] and cap["of"] > 0
        two_type = [abs(r["result"]["n_mean"][0] * r["params"]["c"] + r["result"]["n_mean"][1] * r["params"]["c_neo"]
                        + (r["result"]["S_end"] - r["result"]["S_start"]) / r["result"]["window_steps"]
                        - 2601 * r["params"]["renewal"]) / (2601 * r["params"]["renewal"])
                    for r in evo if r["params"]["c_neo"] is not None]
        numbers["balance"] = {"runs_checked": len(evo), "worst_relative_residual": worst,
                              "two_type_capacity_worst_relative_residual": max(two_type) if two_type else None,
                              "experiments_included": sorted({r["exp"] for r in evo})}
        rows.append({"quantity": "worst relative residual of the balance over all runs", "experiment": "exp1-3", "level": "all",
                     "reference_id": "theorem mean_field_balance (B1)", "reference_value": 0.0, "reference_kind": "proved identity (Lean)",
                     "simulated_value": worst, "simulated_sem": None, "n_runs": len(evo), "residual": worst, "relative_residual": None,
                     "tolerance": 1e-9, "within_tolerance": worst < 1e-9, "criterion": "C10", "note": ""})
        crit["C10"] = {"pass": bool(c10), "detail": f"worst balance residual {worst:.2e} over {len(evo)} runs ({', '.join(numbers['balance']['experiments_included'])}); "
                                                    f"{cap['runs_within_2pct']} of {cap['of']} non-extinct experiment-1 runs at c <= 2 within 2% of P r / c"}
    else:
        crit["C10"] = {"pass": None, "detail": "not run"}

    return crit, numbers, rows


def analyze(steps: int, warmup: int, make_figure: bool = True) -> dict:
    ref = load_reference()
    R = ref["_by_id"]
    runs = load_runs()
    crit, numbers, rows = _evaluate(runs, R, steps, warmup, REGISTERED)

    # ---- pre-registered sensitivity runs (feed no criterion) -----------------------------------
    sens = {}
    for name in ("sens-diffusion", "sens-renewal", "sens-capped"):
        per = {}
        for c in SENS_LEVELS:
            rs = sorted([r for r in runs if r["exp"] == name and r["level"] == c and r["steps"] == steps and r["warmup"] == warmup],
                        key=lambda r: r["rep"])
            if not rs:
                continue
            alive = [r for r in rs if not r["result"]["extinct"]]
            per[c] = {"n_runs": len(rs), "extinct": len(rs) - len(alive),
                      "extinct_steps": [r["result"]["extinct_step"] for r in rs if r["result"]["extinct"]],
                      "motility_mean": _mean([r["result"]["mu_mean"][0] for r in alive]),
                      "motility_runs": [r["result"]["mu_mean"][0] for r in alive],
                      "n_cells_mean": _mean([r["result"]["n_mean"][0] for r in rs]),
                      "paper_motility_read_off": R[f"exp1.motility.c{c:g}"]["value"],
                      "paper_cells_read_off": R[f"exp1.n_cells.c{c:g}"]["value"]}
            for q, key, rid, n in (("evolved motility rate", "motility_mean", f"exp1.motility.c{c:g}", len(alive)),
                                   ("number of cells", "n_cells_mean", f"exp1.n_cells.c{c:g}", len(rs))):
                refv, sim = R[rid]["value"], per[c][key]
                rows.append({"quantity": f"{q} ({name})", "experiment": name, "level": c, "reference_id": rid, "reference_value": refv,
                             "reference_kind": R[rid]["kind"].split(" (")[0], "simulated_value": sim, "simulated_sem": None, "n_runs": n,
                             "residual": None if sim is None else sim - refv, "relative_residual": None if sim is None else (sim - refv) / refv,
                             "tolerance": None, "within_tolerance": None, "criterion": "none (pre-registered sensitivity run)", "note": ""})
        if per:
            sens[name] = per
    numbers["sensitivity"] = sens

    # ---- post hoc, NOT pre-registered: the same evaluation on the scaled-rate reading ---------------
    ph_runs = [r for r in runs if r["exp"] in ("posthoc-scaled", "posthoc-scaled-exp2") and r["steps"] == steps and r["warmup"] == warmup]
    posthoc = None
    if ph_runs:
        pc, pn, prow = _evaluate(runs, R, steps, warmup, POSTHOC)
        for r in prow:
            r["experiment"] = POSTHOC.get(r["experiment"], r["experiment"]) or r["experiment"]
            r["criterion"] = f"none (post hoc, not pre-registered; the registered design would use this row for {r['criterion']})"
        rows += prow
        posthoc = {"what": "Experiment 1 (and experiment 2 if run) with renewal 0.1 and a draw of 0.1 x the relative metabolic rate "
                           "per cell per step; everything else as registered. NOT pre-registered. The entries under "
                           "'registered_criteria_evaluated_as_if' say what the registered criteria would have returned had this reading "
                           "been the registered one; they are not outcomes of the pre-registration and do not enter the status.",
                   "runs": {name: sum(1 for r in ph_runs if r["exp"] == name) for name in ("posthoc-scaled", "posthoc-scaled-exp2")},
                   "registered_criteria_evaluated_as_if": {k: v for k, v in pc.items() if k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C10")},
                   "numbers": pn}

    summary = {"model": SLUG, "protocol": {"steps": steps, "warmup": warmup, "replicates": REPLICATES},
               "runs_in_file": len(runs), "criteria": crit, "numbers": numbers,
               "status_by_preregistered_rule": status_rule(crit, numbers),
               "post_hoc_not_pre_registered": posthoc,
               "reference_sha256": EXPECTED_SHA256["datasets/aktipis-dispersal-commons/reference.json"]}
    with METRICS_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["quantity"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=1) + "\n")
    if make_figure:
        draw_figure(summary, ref, steps, warmup)
    return summary


def outcome_label(v: dict) -> str:
    """pass, FAIL, not run, or the explicit outcome a criterion carries (inconclusive)."""
    if v.get("outcome"):
        return v["outcome"]
    return "pass" if v["pass"] else ("not run" if v["pass"] is None else "FAIL")


def status_rule(crit: dict, numbers: dict) -> dict:
    """The status rule of prereg.json, applied to the criteria. L1 and L2 (the Lean dry runs) are not run by
    this script; I2 and I3 are therefore given here conditional on them and settled in result.json."""
    P = lambda k: crit.get(k, {}).get("pass")
    notes = []
    c1, c5 = crit.get("C1", {}), crit.get("C5", {})
    number_keys = ["C2", "C3", "C4", "C6", "C7"]
    not_run = [k for k in ["C1", "C5"] + number_keys if P(k) is None]
    reg = numbers.get("exp1_regression", {})
    few_levels = reg.get("levels_with_at_least_3_surviving_runs") is not None and reg["levels_with_at_least_3_surviving_runs"] < 3
    drifting = numbers.get("exp1_drifting_runs", {}).get("more_than_20pct", False)
    c1_fails_by_fail_criterion = P("C1") is False and not c1.get("direction_reproduced")
    c5_direction_not_reproduced = P("C5") is not None and not c5.get("direction_reproduced")
    if few_levels:
        i1 = "inconclusive"
        notes.append("fewer than three levels of experiment 1 have at least three non-extinct runs (inconclusive_if, first clause), "
                     "so the direction of selection in experiment 1 cannot be judged by the registered regression")
        failing = [k for k in number_keys if P(k) is False]
        notes.append("number criteria failing all the same: " + (", ".join(failing) or "none")
                     + "; number criteria passing: " + (", ".join(k for k in number_keys if P(k)) or "none"))
        if P("C5") is not None:
            notes.append("experiment 2 direction (C5): " + ("reproduced" if c5.get("direction_reproduced") else "not reproduced")
                         + "; C5 as stated: " + ("pass" if P("C5") else "fail"))
    elif "C1" in not_run or "C5" in not_run:
        i1 = "inconclusive"
        notes.append("a direction criterion was not run: " + ", ".join(k for k in ("C1", "C5") if k in not_run))
    elif c1_fails_by_fail_criterion or c5_direction_not_reproduced:
        i1 = "refuted"
        notes.append("C1 fails by its fail criterion" if c1_fails_by_fail_criterion else "C5: direction not reproduced")
    elif P("C1") and P("C5") and all(P(k) for k in number_keys):
        i1 = "supported"
    elif P("C1") and P("C5") and any(P(k) is False for k in number_keys):
        i1 = "mixed"
        notes.append("direction criteria pass; number criteria failing: " + ", ".join(k for k in number_keys if P(k) is False))
    else:
        i1 = "mixed"
        notes.append("the rule's last clause ('otherwise mixed'): direction reproduced in C1 and C5 but "
                     + ", ".join(k for k in ("C1", "C5") if P(k) is False) + " not met as stated; number criteria failing: "
                     + (", ".join(k for k in number_keys if P(k) is False) or "none"))
    if drifting:
        notes.append("more than 20% of non-extinct experiment-1 runs are flagged drifting: C2 and C7 are inconclusive by the pre-registration")
    return {"I1-simulation": i1,
            "I2-two-patch": {"if_L1_candidate": "supported" if P("C9") else ("refuted" if P("C9") is False else "not run"),
                             "if_L1_not_candidate": "inconclusive" if P("C9") else ("refuted" if P("C9") is False else "not run")},
            "I3-mean-field": {"if_L2_candidate": "supported" if P("C10") else ("not supported: C10 fails as stated (see its two parts)" if P("C10") is False else "not run")},
            "I4-empirical": "not tested",
            "overall": i1, "notes": notes,
            "criteria_passed": sum(1 for k in crit if P(k)), "criteria_evaluated": sum(1 for k in crit if P(k) is not None),
            "criteria_inconclusive": [k for k in crit if crit[k].get("outcome") == "inconclusive"],
            "criteria_not_run": [k for k in crit if P(k) is None and crit[k].get("outcome") != "inconclusive"]}


def draw_figure(summary: dict, ref: dict, steps: int, warmup: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = ref["_by_id"]
    nums = summary["numbers"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    paper = dict(color="#b91c1c", marker="s", ms=7, ls="none", mfc="none", mew=1.8)
    simc = "#1d4ed8"

    ax = axes[0, 0]
    cs = np.linspace(0.45, 3.1, 100)
    ax.plot(cs, 2601 / cs, color="0.4", lw=1, ls="--", label="P r / c (proved balance, stationary stock)")
    ax.plot(C_LEVELS, [R[f"exp1.n_cells.c{c:g}"]["value"] for c in C_LEVELS], label="paper Fig. 2a, mean of 10 runs (read off)", **paper)
    if "exp1" in nums:
        for c in C_LEVELS:
            ax.plot([c] * len(nums["exp1"][c]["n_cells_runs"]), nums["exp1"][c]["n_cells_runs"], ".", color=simc, alpha=0.35, ms=5)
        ax.plot(C_LEVELS, [nums["exp1"][c]["n_cells_mean_all_runs"] for c in C_LEVELS], "o", color=simc, ms=6, label="this script, mean of 10 runs (dots: runs)")
        for c in C_LEVELS:
            ax.annotate(f"{nums['exp1'][c]['extinct']}/10 extinct", (c, nums["exp1"][c]["n_cells_mean_all_runs"]), textcoords="offset points",
                        xytext=(4, 8), fontsize=7, color=simc)
    ax.set_xlabel("consumption c (resource per cell per step)")
    ax.set_ylabel("number of cells (window mean)")
    ax.set_title("Experiment 1: cell number (C3, C4, C10)\npaper: 8/10 and 7/10 runs extinct at c = 2.5, 3", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    ax.plot(C_LEVELS, [R[f"exp1.motility.c{c:g}"]["value"] for c in C_LEVELS], label="paper Fig. 2b (read off; simulated by its authors)", **paper)
    if "exp1" in nums:
        for c in C_LEVELS:
            ax.plot([c] * len(nums["exp1"][c]["motility_runs"]), nums["exp1"][c]["motility_runs"], ".", color=simc, alpha=0.35, ms=5)
        cc = [c for c in C_LEVELS if nums["exp1"][c]["motility_mean"] is not None]
        ax.plot(cc, [nums["exp1"][c]["motility_mean"] for c in cc], "o", color=simc, ms=6, label="this script, mean of non-extinct runs (dots: runs)")
        rg = nums["exp1_regression"]
        if rg["slope"] is not None:
            ax.plot(cs, rg["intercept"] + rg["slope"] * cs, color=simc, lw=1, label=f"OLS on runs: slope {rg['slope']:.3f}, R$^2$ {rg['R2']:.3f}")
    ph = ((summary.get("post_hoc_not_pre_registered") or {}).get("numbers") or {}).get("exp1")
    if ph:
        lv = [c for c in C_LEVELS if ph[c]["motility_mean"] is not None]
        ax.plot(lv, [ph[c]["motility_mean"] for c in lv], "x", color="#6b7280", ms=8, mew=1.8,
                label="NOT pre-registered: renewal 0.1, draw 0.1 x rate (mean of non-extinct runs)")
        for c in lv:
            ax.annotate(f"{ph[c]['extinct']}/10 ext.", (c, ph[c]["motility_mean"]), textcoords="offset points", xytext=(5, -10), fontsize=6.5, color="#6b7280")
    ax.set_xlabel("consumption c")
    ax.set_ylabel("evolved probability of moving per step")
    ax.set_title("Experiment 1: evolved motility (C1, C2)\npaper: linear, R$^2$ = 0.9836", fontsize=10)
    ax.legend(fontsize=6.5)

    ax = axes[0, 2]
    ax.plot(C_LEVELS, [R[f"exp2.motility_normal.c{c:g}"]["value"] for c in C_LEVELS], color="#b91c1c", marker="s", ms=7, ls="none", mfc="none", mew=1.8, label="paper Fig. 4b normal (read off)")
    ax.plot(C_LEVELS, [R[f"exp2.motility_neoplastic.c{c:g}"]["value"] for c in C_LEVELS], color="#b91c1c", marker="^", ms=8, ls="none", mfc="none", mew=1.8, label="paper Fig. 4b neoplastic (read off)")
    if "exp2" in nums:
        e = nums["exp2"]
        for key, f_, col, lab in (("motility_normal", "o", simc, "this script, normal (mean, s.e.m.)"),
                                  ("motility_neoplastic", "^", "#0e7490", "this script, neoplastic (mean, s.e.m.)")):
            lv = [c for c in C_LEVELS if e[c][key] is not None]
            ax.errorbar(lv, [e[c][key] for c in lv], yerr=[e[c][key + "_sem"] or 0 for c in lv], fmt=f_, color=col, ms=6, capsize=3, label=lab)
    ax.set_xlabel("neoplastic consumption (normal cells consume 1)")
    ax.set_ylabel("evolved probability of moving per step")
    ax.set_title("Experiment 2: motility of the two types (C5, C7)", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    ax.plot(C_LEVELS, [R[f"exp2.n_normal.c{c:g}"]["value"] for c in C_LEVELS], color="#b91c1c", marker="s", ms=7, ls="none", mfc="none", mew=1.8, label="paper Fig. 4a normal (read off)")
    ax.plot(C_LEVELS, [R[f"exp2.n_neoplastic.c{c:g}"]["value"] for c in C_LEVELS], color="#b91c1c", marker="^", ms=8, ls="none", mfc="none", mew=1.8, label="paper Fig. 4a neoplastic (read off)")
    if "exp2" in nums:
        e = nums["exp2"]
        ax.plot(C_LEVELS, [e[c]["n_normal"] for c in C_LEVELS], "o", color=simc, ms=6, label="this script, normal")
        ax.plot(C_LEVELS, [e[c]["n_neoplastic"] for c in C_LEVELS], "^", color="#0e7490", ms=7, label="this script, neoplastic")
    ax.set_xlabel("neoplastic consumption")
    ax.set_ylabel("number of cells (window mean)")
    ax.set_title("Experiment 2: cell numbers (C6)\nboth satisfy 1*N_normal + c*N_neo = 2601 if the stock is stationary", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.plot(COST_LEVELS, [R[f"exp3.motility_normal.k{k:g}"]["value"] for k in COST_LEVELS], color="#b91c1c", marker="s", ms=7, ls="none", mfc="none", mew=1.8, label="paper Fig. 6 normal (read off)")
    ax.plot(COST_LEVELS, [R[f"exp3.motility_neoplastic.k{k:g}"]["value"] for k in COST_LEVELS], color="#b91c1c", marker="^", ms=8, ls="none", mfc="none", mew=1.8, label="paper Fig. 6 neoplastic (read off)")
    if "exp3" in nums:
        e = nums["exp3"]
        for key, f_, col, lab in (("motility_normal", "o", simc, "this script, normal"), ("motility_neoplastic", "^", "#0e7490", "this script, neoplastic")):
            lv = [k for k in COST_LEVELS if e[k][key] is not None]
            ax.errorbar(lv, [e[k][key] for k in lv], yerr=[e[k][key + "_sem"] or 0 for k in lv], fmt=f_, color=col, ms=6, capsize=3, label=lab)
    else:
        ax.text(0.5, 0.5, "experiment 3 not run at this protocol", transform=ax.transAxes, ha="center", fontsize=9)
    ax.set_xlabel("motility cost (energy per move; how it is charged is ASSUMED)")
    ax.set_ylabel("evolved probability of moving per step")
    ax.set_title("Experiment 3: motility cost (C8, orderings only)", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    # Two-patch reduction: region of (c, home surplus s) where moving is favoured over H steps (proved),
    # and the control: latest extinction step with movement off against the proved bound T1.
    r, theta = 1.0, 1.0
    cgrid = np.linspace(0.5, 3.0, 200)
    for H, shade in ((10, 0.75), (25, 0.55), (50, 0.35)):
        ax.fill_between(cgrid, 0, np.clip(H * (cgrid - r), 0, None), color=str(shade), alpha=0.5, lw=0,
                        label=f"moving favoured over H = {H} steps: s < H (c - r)")
    ax.axvline(1.0, color="k", lw=0.8, ls=":")
    ax.axvline(2.0, color="k", lw=0.8, ls=":")
    ax.text(1.02, 46, "c = r", fontsize=7)
    ax.text(2.02, 46, "c = 2r (two patches\nno longer enough)", fontsize=7, va="top")
    if "control" in nums:
        cc = CONTROL_LEVELS
        ax.plot(cc, [nums["control"][c]["T1_bound_step"] for c in cc], "_", color="k", ms=18, mew=2, label="T1 bound on the last living step, movement off")
        for c in cc:
            es = nums["control"][c]["extinct_steps"]
            ax.plot([c] * len(es), es, ".", color=simc, ms=6, alpha=0.6)
        ax.plot([], [], ".", color=simc, label="this script: step of extinction, movement off (10 runs each)")
    ax.set_ylim(0, 100)
    ax.set_xlabel("consumption c (renewal r = 1, death threshold 1)")
    ax.set_ylabel("home surplus s = x - theta - c   |   time steps")
    ax.set_title("Two-patch reduction (proved in Lean) and its test on the program (C9)", fontsize=10)
    ax.legend(fontsize=6.5, loc="upper left")

    crit = summary["criteria"]
    line = "   ".join(f"{k}: {outcome_label(v)}" for k, v in crit.items())
    fig.suptitle("Aktipis, Maley & Pepper 2012, dispersal evolution: a re-implementation against the paper's reported outcomes "
                 f"({steps:,} steps, {warmup:,} warm-up, 10 runs per level)\n"
                 "Red: the paper's own simulation outputs. Blue: this script. Agreement shows that two programs agree, not that tumours behave this way.\n"
                 + line, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(COMPARISON_PNG, dpi=140)
    plt.close(fig)


# =============================================================================================
# 5. Self-test
# =============================================================================================

def self_test() -> int:
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond)))
        print(f"  [{'pass' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    print("formal source")
    ref = load_reference()
    check("reference.json matches its pinned SHA-256", True)
    check("reference.json says plainly that there is no specimen", ref["specimens"] == "none found")
    check("every reference record has value, unit, n, source and kind",
          all(all(k in r for k in ("value", "unit", "n", "source", "kind")) for r in ref["reference"]), f"{len(ref['reference'])} records")
    tmp = DATASET_DIR / ".selftest-tampered.json"
    tmp.write_bytes(REFERENCE_JSON.read_bytes() + b" ")
    check("a changed reference file would be refused",
          sha256_file(tmp) != EXPECTED_SHA256["datasets/aktipis-dispersal-commons/reference.json"])
    tmp.unlink()

    print("conservation")
    rng = np.random.default_rng(1)
    R = rng.uniform(0, 50, 51 * 51)
    R2 = diffuse(R, 51, 0.001)
    check("diffusion conserves the total resource", abs(R2.sum() - R.sum()) < 1e-8 * R.sum(), f"difference {R2.sum() - R.sum():.2e}")
    check("diffusion leaves a uniform field uniform", np.allclose(diffuse(np.full(49, 3.0), 7, 0.08), 3.0))
    spike = np.zeros(49)
    spike[24] = 8.0
    d = diffuse(spike, 7, 0.08).reshape(7, 7)
    check("a fraction delta leaves a patch, one eighth of it to each of 8 neighbours",
          abs(d[3, 3] - 8.0 * 0.92) < 1e-12 and np.allclose(d[2:5, 2:5].sum() - d[3, 3], 0.64) and abs(d[2, 2] - 0.08) < 1e-12)
    p = Params(L=15, c=1.5)
    rng = np.random.default_rng(np.random.SeedSequence([7, 1]))
    st = init_state(p, rng)
    worst = 0.0
    for _ in range(400):
        S0 = st.R.sum()
        cons = step(st, rng, p)
        worst = max(worst, abs(st.R.sum() - (S0 + 225 * p.renewal - cons)))
    check("B1 every step: stock(t+1) = stock(t) + P r - consumption (one type)", worst < 1e-8, f"worst {worst:.2e}")
    p2 = Params(L=15, c=1.0, c_neo=2.0, move_cost=0.02)
    rng = np.random.default_rng(np.random.SeedSequence([7, 2]))
    st = init_state(p2, rng)
    worst, types_seen = 0.0, set()
    for _ in range(400):
        S0 = st.R.sum()
        cons = step(st, rng, p2)
        worst = max(worst, abs(st.R.sum() - (S0 + 225 * p2.renewal - cons)))
        types_seen |= set(np.unique(st.S[TY]).tolist())
    check("B1 every step with two types and a motility cost", worst < 1e-8 and types_seen == {0.0, 1.0}, f"worst {worst:.2e}")

    print("the vectorised step is the paper's one-cell-at-a-time schedule")
    for label, pp in (("one type", Params(L=9, c=1.5, mu0=0.2)),
                      ("two types, cost, 8% diffusion", Params(L=9, c=1.0, c_neo=2.0, mu0=0.2, move_cost=0.03, diffusion=0.08)),
                      ("capped intake", Params(L=9, c=2.0, mu0=0.3, intake="capped"))):
        ra = np.random.default_rng(np.random.SeedSequence([11, 3]))
        rb = np.random.default_rng(np.random.SeedSequence([11, 3]))
        a, b = init_state(pp, ra), init_state(pp, rb)
        same, ncells = True, []
        for _ in range(150):
            ca = step(a, ra, pp)
            cb = step_reference(b, rb, pp)
            same &= (a.S.shape == b.S.shape and np.allclose(a.S, b.S, atol=1e-9, rtol=0) and np.array_equal(a.patch, b.patch)
                     and np.allclose(a.R, b.R, atol=1e-8, rtol=0) and abs(ca - cb) < 1e-8)
            ncells.append(a.S.shape[1])
        check(f"same cells, energies, traits and resource after 150 steps ({label})", same and max(ncells) > 0,
              f"cells between {min(ncells)} and {max(ncells)}")

    print("limits with a known answer")
    # no births (reproduction threshold out of reach), no movement, no diffusion: every cell is a lone stayer
    pl = Params(L=12, c=0.75, mu0=0.0, mut_sd=0.0, diffusion=0.0, e_star=1e18)
    rng = np.random.default_rng(np.random.SeedSequence([5, 1]))
    st = init_state(pl, rng)
    R0 = st.R.copy()
    fed0 = (R0 - pl.c) >= pl.theta
    for _ in range(600):
        step(st, rng, pl)
    check("T2: lone stayers with c <= r that are fed at step 0 never die (600 steps)",
          st.S.shape[1] == int(fed0.sum()) and np.array_equal(np.sort(st.patch), np.flatnonzero(fed0)), f"{st.S.shape[1]} cells")
    check("T2: their patch gains r - c per step", np.allclose(st.R[fed0], R0[fed0] + 600 * (pl.renewal - pl.c)))
    pl = Params(L=12, c=1.5, mu0=0.0, mut_sd=0.0, diffusion=0.0, e_star=1e18)
    rng = np.random.default_rng(np.random.SeedSequence([5, 2]))
    st = init_state(pl, rng)
    R0 = st.R.copy()
    died = np.full(144, -1)
    for t in range(200):
        before = set(st.patch.tolist())
        step(st, rng, pl)
        for q in before - set(st.patch.tolist()):
            died[q] = t
    pred = np.array([stayer_first_unfed(x, pl.c, pl.renewal, pl.theta) for x in R0])
    formula = np.where(R0 - pl.c < pl.theta, 0, np.floor((R0 - pl.theta - pl.c) / (pl.c - pl.renewal)) + 1)
    check("T4: a lone stayer with c > r dies exactly at the first step t with t (c - r) > x - theta - c",
          np.array_equal(died, pred) and np.array_equal(pred, formula.astype(int)), f"death steps {died.min()} to {died.max()}")
    check("T1: nobody outlives the bound for the richest patch", died.max() <= t1_bound(50.0, 1.5, 1.0, 1.0), f"bound {t1_bound(50.0, 1.5, 1.0, 1.0)}")
    # with births: co-residents only shorten a stayer's life (T1 with e >= 0)
    pb = Params(L=12, c=1.5, mu0=0.0, mut_sd=0.0, diffusion=0.0)
    res = simulate(pb, [5, 3], 300, 0)
    check("T1 with births: movement off and c > r, extinct by the bound", res["extinct"] and res["extinct_step"] <= t1_bound(50.0, 1.5, 1.0, 1.0),
          f"extinct at step {res['extinct_step']}, bound {t1_bound(50.0, 1.5, 1.0, 1.0)}")
    res = simulate(Params(L=12, c=1.0, mu0=0.0, mut_sd=0.0, diffusion=0.0, e_star=1e18), [5, 4], 300, 100)
    nlive = res["n_final"]
    check("B1 limit: c = r, no births, no movement: occupied patches are stationary, empty ones gain r per step",
          res["n_mean"][0] == nlive and abs(res["consumption_window"] - 200 * nlive * 1.0) < 1e-9
          and abs((res["S_end"] - res["S_start"]) - 200 * (144 - nlive) * 1.0) < 1e-6, f"{nlive} of 144 cells live on")

    print("the two-patch reduction, in exact rational arithmetic (rules pinned in Lean)")
    F = Fraction
    r, th = F(1), F(1)
    grid_c = [F(k, 4) for k in range(1, 13)]             # 1/4 .. 3
    grid_x = [F(k, 2) for k in range(4, 101, 7)]
    okT4 = okT1 = okT2 = True
    n = 0
    for c in grid_c:
        for x in grid_x:
            if x - c < th:
                continue
            for H in (0, 1, 2, 5, 17, 60):
                n += 1
                okT4 &= stayer_fed_through(x, c, r, th, H) == rule_T4(x, c, r, th, H)
            if c > r:
                for e in (F(0), F(1, 3), c):
                    u = stayer_first_unfed(x, c, r, th, e)
                    t_star = math.floor((x - th - c) / (c - r)) + 1
                    okT1 &= u is not None and u <= t_star
            else:
                okT2 &= stayer_first_unfed(x, c, r, th, 0, tmax=2000) is None
    check("T4 (two_patch_threshold): lone stayer fed through H iff H (c - r) <= x - theta - c", okT4, f"{n} cases")
    check("T1 (stayer_doomed): unfed by floor(s/(c-r)) + 1 with any co-resident draw e >= 0", okT1)
    check("T2: c <= r, a lone stayer fed at step 0 is fed for 2000 steps", okT2)
    grid_y = grid_x[::4]
    okT3 = all(commuter_first_unfed(x, y, c, r, th, 400) is None
               for c in grid_c if c <= 2 * r for x in grid_x for y in grid_y if x - c >= th and y + r - c >= th)
    check("T3 (commuter_fed): c <= 2r, the commuter is fed for 400 steps", okT3)
    okT3b = all(commuter_first_unfed(x, y, c, r, th, 5000) is not None for c in grid_c if c > 2 * r for x in grid_x for y in grid_y)
    check("T3' (commuter_doomed): c > 2r, the commuter is eventually unfed", okT3b)
    okfav = True
    for c in grid_c:
        if c > 2 * r:
            continue
        for x in grid_x:
            for H in (1, 5, 17, 60):
                if x - c < th:
                    continue
                direct = (commuter_first_unfed(x, x, c, r, th, H) is None) and not stayer_fed_through(x, c, r, th, H)
                okfav &= direct == (x - th - c < H * (c - r))
                if c != r or H != 0:
                    okfav &= (c > c_star(x, th, r, H)) == (x - th - c < H * (c - r))
    check("moving_favoured_iff: commuter fed and stayer not, exactly when s < H (c - r), i.e. c > c*(x, H)", okfav)
    okw = True
    for H in (1, 5, 17):
        for i, c in enumerate(grid_c[:-1]):
            c2 = grid_c[i + 1]
            lo, hi = H * (c - r), H * (c2 - r)
            okw &= lo <= hi and (hi <= 0 or max(F(0), lo) < hi)   # nested, and strictly wider once c' > r
    check("T5 (favoured_widens): the favoured surpluses are nested in c and strictly wider once c > r", okw)
    w = dict(r=F(1), c=F(3, 2), th=F(1), x=F(10), y=F(10), H=20)
    check("the Lean witness instance: stayer unfed within 20 steps, commuter fed",
          not stayer_fed_through(w["x"], w["c"], w["r"], w["th"], w["H"]) and commuter_first_unfed(w["x"], w["y"], w["c"], w["r"], w["th"], 400) is None
          and w["x"] - w["th"] - w["c"] == F(15, 2) and w["H"] * (w["c"] - w["r"]) == 10)
    one = [stayer_first_unfed(F(34), F(3, 2), r, th, F(3, 2)), stayer_first_unfed(F(12), F(3, 2), r, th, 0),
           stayer_first_unfed(F(34), F(3), r, th, F(3)), stayer_first_unfed(F(12), F(3), r, th, 0)]
    check("what is NOT monotone: one relocation to a poorer patch pays at c = 1.5 (16 < 20 fed steps) and not at c = 3 (7 > 5)",
          one == [16, 20, 7, 5], str(one))
    check("capacity_antitone: P r / c is 5202, 2601, 1734, 1300.5, 1040.4, 867 for the six rates",
          [float(F(2601) / F(c).limit_denominator(10)) for c in C_LEVELS] == [5202.0, 2601.0, 1734.0, 1300.5, 1040.4, 867.0])

    print("broken variants must fail")
    disagree = sum(stayer_fed_through(x, c, r, th, H) != rule_T4_broken(x, c, r, th, H)
                   for c in grid_c for x in grid_x if x - c >= th for H in (1, 5, 17, 60))
    check("a threshold that forgets the cell's own first draw is rejected by the recursion", disagree > 0, f"{disagree} disagreements")
    resb = simulate(Params(L=12, c=1.5, mu0=0.0, mut_sd=0.0, diffusion=0.0), [5, 3], 300, 0, broken="no-debit")
    check("a program that does not debit the patch violates T1 (cells outlive the bound)", not resb["extinct"], f"{resb['n_final']} cells alive at step 300")
    check("... and violates B1 (balance residual far above 1e-9)", resb["balance_residual"] > 1e-3, f"residual {resb['balance_residual']:.3f}")

    print("reproducibility and the run-level quantities")
    pa = Params(L=21, c=1.0)
    a = simulate(pa, [BASE_SEED, 1, 2, 0], 3000, 1500)
    b = simulate(pa, [BASE_SEED, 1, 2, 0], 3000, 1500)
    c_ = simulate(pa, [BASE_SEED, 1, 2, 1], 3000, 1500)
    check("the same seed gives the same run", a == b)
    check("another replicate gives another run", not a["extinct"] and not c_["extinct"] and a["n_mean"] != c_["n_mean"])
    check("B1 on the window of a run (residual < 1e-9)", a["balance_residual"] < 1e-9 and a["balance_residual_total"] < 1e-9, f"{a['balance_residual']:.1e}")
    consumers = a["n_mean"][0] * 1500 - a["n_final"] + a["n_window_start"]     # cells alive at the start of each step
    check("one_type_capacity on a run: c * (mean number of cells drawing per step) = P r - (S_end - S_start)/T",
          abs(pa.c * consumers / 1500 - (441 * pa.renewal - (a["S_end"] - a["S_start"]) / 1500)) < 1e-6,
          f"end-of-step census {a['n_mean'][0]:.2f}, cells drawing {consumers / 1500:.2f}, P r / c = {441 * pa.renewal / pa.c:.0f}")
    ext = simulate(Params(L=9, c=3.0, mu0=0.0, mut_sd=0.0), [3, 3], 2000, 1000)
    check("an extinct run reports extinct, zero cells in the window and a balanced stock",
          ext["extinct"] and ext["n_mean"] == [0.0, 0.0] and ext["mu_mean"] == [None, None] and ext["balance_residual"] < 1e-9
          and abs((ext["S_end"] - ext["S_start"]) - 1000 * 81) < 1e-6)
    jobs = make_jobs("exp1", 10, 5, Params()) + make_jobs("exp2", 10, 5, Params()) + make_jobs("exp3", 10, 5, Params()) + make_jobs("control", 10, 5, Params())
    check("the pre-registered design: 60 + 60 + 60 evolution runs and 40 control runs with distinct seeds",
          len(jobs) == 220 and len({tuple(j["entropy"]) for j in jobs}) == 220)
    j = make_jobs("exp3", 10, 5, Params())[-1]
    check("experiment 3 uses normal rate 1, neoplastic rate 1.5 and the stated costs",
          j["params"]["c"] == 1.0 and j["params"]["c_neo"] == 1.5 and j["params"]["move_cost"] == 0.05)

    npass = sum(ok for _, ok in results)
    print(f"SELF-TEST {'PASSED' if npass == len(results) else 'FAILED'}: {npass} of {len(results)} checks passed")
    return 0 if npass == len(results) else 1


# =============================================================================================
# 6. Command line
# =============================================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="deterministic assertions; exit code 0 if all pass")
    ap.add_argument("--benchmark", action="store_true", help="time 2000 steps at c = 1 (prints wall-clock time only)")
    ap.add_argument("--run", default=None, help="comma-separated experiments: exp1, exp2, exp3, control, sens-diffusion, sens-renewal, sens-capped; "
                                               "posthoc-scaled (not pre-registered, feeds no criterion)")
    ap.add_argument("--analyze", action="store_true", help="evaluate the pre-registered criteria on runs.jsonl; write metrics.csv, summary.json and the figure")
    ap.add_argument("--single", action="store_true", help="one run with the parameters given; prints its quantities")
    ap.add_argument("--two-patch", action="store_true", help="print the two-patch reduction for the given c, renewal and death threshold")
    ap.add_argument("--steps", type=int, default=PRIMARY_STEPS, help="time steps per run (paper: 200000)")
    ap.add_argument("--warmup", type=int, default=PRIMARY_WARMUP, help="warm-up steps before collection (paper: 100000)")
    ap.add_argument("--replicates", type=int, default=None, help="runs per level (paper: 10)")
    ap.add_argument("--levels", default=None, help="comma-separated subset of levels for --run")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, nargs="+", default=[BASE_SEED, 0, 0, 0], help="seed entropy for --single")
    ap.add_argument("--no-figure", action="store_true")
    d = Params()
    ap.add_argument("--L", type=int, default=d.L, help="grid side [paper: 51]")
    ap.add_argument("--renewal", type=float, default=d.renewal, help="resource added per patch per step [paper: 1 (Experiment 1 text) or 0.1 (Tables 1 and 2)]")
    ap.add_argument("--diffusion", type=float, default=d.diffusion, help="fraction of a patch's resource leaving it per step [paper: 0.001 (Tables) or 0.08 (Appendix)]")
    ap.add_argument("--death-threshold", type=float, default=d.theta, help="[paper: 1]")
    ap.add_argument("--repro-threshold", type=float, default=d.e_star, help="[paper: 50]")
    ap.add_argument("--mut-sd", type=float, default=d.mut_sd, help="[paper: 0.01]")
    ap.add_argument("--switch-rate", type=float, default=d.switch_rate, help="[paper: 0.01 per division]")
    ap.add_argument("--c", type=float, default=d.c, help="consumption of the single type, or of normal cells [paper: 0.5 .. 3]")
    ap.add_argument("--c-neo", type=float, default=None, help="consumption of neoplastic cells; omit for one cell type [paper: 0.5 .. 3]")
    ap.add_argument("--mu0", type=float, default=d.mu0, help="initial motility rate [paper: 0.001]")
    ap.add_argument("--e0", type=float, default=d.e0, help="initial energy [paper: 5]")
    ap.add_argument("--r0-max", type=float, default=d.r0_max, help="initial resource uniform on 0..r0-max [paper: 50]")
    ap.add_argument("--move-cost", type=float, default=d.move_cost, help="energy per move [paper: 0 .. 0.05; charging rule assumed]")
    ap.add_argument("--intake", choices=["literal", "capped"], default=d.intake, help="[assumed A1: literal]")
    ap.add_argument("--daughter-heading", choices=["inherit", "random"], default=d.daughter_heading, help="[assumed A10: inherit]")
    a = ap.parse_args()
    base = Params(L=a.L, renewal=a.renewal, diffusion=a.diffusion, theta=a.death_threshold, e_star=a.repro_threshold,
                  mut_sd=a.mut_sd, switch_rate=a.switch_rate, c=a.c, c_neo=a.c_neo, mu0=a.mu0, e0=a.e0, r0_max=a.r0_max,
                  move_cost=a.move_cost, intake=a.intake, daughter_heading=a.daughter_heading)

    if a.self_test:
        return self_test()
    if a.benchmark:
        t0 = time.time()
        simulate(replace(base, c=1.0, c_neo=None), [BASE_SEED, 99, 0, 0], 2000, 1000)
        dt = time.time() - t0
        per = dt / 2000
        print(f"benchmark: 2000 steps at c = 1 in {dt:.2f} s ({per * 1e6:.0f} microseconds per step)")
        for st in (PRIMARY_STEPS, FALLBACK_STEPS):
            print(f"  projected: one run of {st} steps ~ {per * st / 60:.1f} min; 180 runs on {a.workers} workers ~ {per * st * 180 / a.workers / 60:.0f} min "
                  f"(upper estimate: runs with fewer cells and extinct runs are faster, runs at c = 0.5 slower)")
        return 0
    if a.two_patch:
        c, r, th = a.c, a.renewal, a.death_threshold
        print(f"two-patch reduction, c = {c}, r = {r}, theta = {th}")
        print(f"  stayer: {'sustained for ever if fed at step 0 (c <= r)' if c <= r else 'doomed (c > r)'}; "
              f"commuter: {'sustained (c <= 2r)' if c <= 2 * r else 'doomed (c > 2r)'}")
        for x in (10.0, 25.0, 50.0):
            u = stayer_first_unfed(x, c, r, th)
            print(f"  home patch x = {x}: surplus s = {x - th - c}; lone stayer first unfed at step {u}; "
                  + "; ".join(f"c*(x, H={H}) = {c_star(x, th, r, H):.3f}" for H in (10, 25, 50)))
        return 0
    if a.single:
        t0 = time.time()
        res = simulate(base, a.seed, a.steps, a.warmup)
        res["wall_seconds"] = round(time.time() - t0, 2)
        res["params"] = asdict(base)
        print(json.dumps(res, indent=1))
        return 0
    if a.run:
        load_reference()
        levels = [float(x) for x in a.levels.split(",")] if a.levels else None
        run_experiments([e.strip() for e in a.run.split(",")], a.steps, a.warmup, base, a.workers, a.replicates, levels)
    if a.analyze:
        s = analyze(a.steps, a.warmup, make_figure=not a.no_figure)
        for k, v in s["criteria"].items():
            print(f"{k}: {outcome_label(v)} - {v['detail']}")
        print("status by the pre-registered rule:", json.dumps(s["status_by_preregistered_rule"]))
    if not (a.run or a.analyze):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
