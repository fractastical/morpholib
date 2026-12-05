#!/usr/bin/env python3
"""Adaptive abiraterone: Lotka-Volterra competition between drug-sensitive and drug-resistant
prostate cancer cells, with a PSA marker and two dosing policies (continuous; the trial's rule).

Slug: zhang-adaptive-abiraterone. Builder only: this script does not assess or score itself.

SOURCES (every equation below carries its source in a comment)
  [Z17] Zhang J, Cunningham JJ, Brown JS, Gatenby RA (2017) Nat Commun 8:1816,
        doi:10.1038/s41467-017-01968-5, PMC5703947, CC BY 4.0.
        Eq. 1 (three-population competition), Eq. 2 (PSA), Tables 1 and 3, carrying-capacity rules.
  [Z22] Zhang J, Cunningham J, Brown J, Gatenby R (2022) eLife 11:e76284,
        doi:10.7554/eLife.76284, PMC9239688, CC BY 4.0. Eqs. 2-3 (two-population model),
        Appendix 2 tables 3-4; deposited data (CC0) and code (MIT) at
        github.com/cunninghamjj/Evolution-based-mathematical-models-significantly-prolong-response-to-Abiraterone-in-mCRPC
        commit ffa835c.
  [C17] the authors' program for [Z17], github.com/cunninghamjj/Integrating-evolutionary-dynamics-into-treatment-of-mCRPC
        commit c40d71f (no licence): READ for the settings the paper's prose leaves open, restated in
        model.md, re-implemented here from Eq. 1; no line and no hard-coded value of it is used.
  [C22] the authors' program for [Z22] (MIT): read for the integration scheme and the rule; re-implemented.
  [LEAN] claim-sources/cancer-cell-cooperation/lean/AdaptiveSuppression.lean in the Delphi worktree,
        law id adaptive-therapy-competitive-suppression (theorem suppression_and_comparison,
        theorem threePop_suppression).

LABELS. measured = observed in patients; assumed = a value somebody chose (the authors, or this
builder where it says "assumed here"); simulated = output of this program; proved = Lean accepted it.
No number printed by this program is a measurement. Agreement between the simulated numbers and the
trial's numbers cannot show that competitive suppression is why the trial's patients did better:
the comparison between the trial's two groups was not randomized and no resistant population was
measured in any patient.

VARIANTS (model.md gives the table of differences between each paper and its program)
  three-population  as-coded      (primary for C1-C3): the settings of [C17]
                    as-published  (sensitivity): the settings printed in [Z17]
  two-population    as-coded      (primary for C5-C11): the settings of [C22]
                    as-published  (sensitivity): the settings printed in [Z22]

USAGE
  python models/2017-zhang-adaptive-abiraterone.py                 full run: metrics.csv, run.json, figure
  python models/2017-zhang-adaptive-abiraterone.py --self-test     deterministic assertions, no files written
  python models/2017-zhang-adaptive-abiraterone.py --help          every parameter has a command-line override
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SLUG = "zhang-adaptive-abiraterone"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / SLUG
FIGURE = ROOT / "docs" / "media" / f"{SLUG}_comparison.png"

# SHA-256 of every vendored file the program reads. A changed file is refused.
EXPECTED_SHA256 = {
    "sources/PMC5703947.xml": "7112c974b63dc55b7d33ac9a4072581f53c8a03e99d6efbfd4089946735ec1c8",
    "sources/PMC9239688.xml": "5fd5f9e0a84d21a17b887fe254136f06f9c6ff39fd88b18448a1c78afd2108a2",
    "deposited/TrialPatientData.mat": "738b7a02be9e02d187d12c45fd38aa956e548cab40495cfb68933abea5c00dea",
    "deposited/optimizedModelFits.mat": "c155db54ded712966e6b674e1bc20681afd3122c9f0d09a2554c0f3820451901",
    "deposited/KMPlotTrial.m": "0886b3f0226bad4c169e784fd2052b8948d449bda8aa679e6ae0d8e742c61ddc",
    "reference.json": "f8d191e28adeb755b35ea08725019fe81092ed036ccfd07c2b70d1de076a55d8",
}

# Order of the rows of optimizedModelFits.mat: from code/GiveAlternativeTreatments.m of [C22].
ADAPTIVE = ["P1001", "P1002", "P1003", "P1004", "P1005", "P1006", "P1007", "P1009", "P1010", "P1011",
            "P1012", "P1014", "P1015", "P1016", "P1017", "P1018", "P1020"]
SOC = [f"C{i:03d}" for i in range(1, 16)]
FIT_ORDER = ADAPTIVE + SOC

# ----------------------------------------------------------------------------------------------
# Defaults. Each value: where it comes from and its label.
# ----------------------------------------------------------------------------------------------
VARIANTS3 = {
    "as-coded": dict(
        r3pop=[0.27726, 0.34657, 0.66542],  # per day; assumed by the authors (cell-line doubling times); these digits are in [C17], [Z17] prints 0.278, 0.355, 0.665
        scale=0.01,          # [C17]; [Z17] says "scaled each to 10%". assumed by the authors
        init_frac=0.40,      # [C17]; [Z17] says 25% of the untreated equilibrium. assumed by the authors
        nadir_ratio=0.40,    # [C17]: drug off below 0.8/2 of the starting PSA; [Z17] says 50%. assumed by the authors
        substeps3=1,         # [C17]: one explicit step per unit time
    ),
    "as-published": dict(r3pop=[0.278, 0.355, 0.665], scale=0.1, init_frac=0.25, nadir_ratio=0.50, substeps3=1),
}
COMMON3 = dict(
    zenith_frac=0.80,        # [Z17] line 79 of the vendored text: treatment starts when PSA reaches 80% of the equilibrium. assumed by the authors
    k2_off=10000.0,          # [Z17]: carrying capacity of TP without abiraterone. assumed by the authors
    k2_on=100.0,             # [Z17]: with abiraterone. assumed by the authors
    k3=10000.0,              # [Z17]: carrying capacity of T-. assumed by the authors
    k1_off_factor=1.5,       # [Z17]: K1 = 1.5 x2 without abiraterone (T+ lives on testosterone made by TP). assumed by the authors
    k1_on_factor=0.5,        # [Z17]: K1 = 0.5 x2 with abiraterone. assumed by the authors
    psa_decay=0.5,           # [Z17] Eq. 2. assumed by the authors
    floor=1e-9,              # [C17]: populations below this are reset to it each step. assumed by the authors
    horizon3=10000,          # [C17]: steps simulated. assumed by the authors
    ess_steps=100000,        # [C17]: steps of the map with r = 1 used to reach the untreated equilibrium
    coeff_values=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9],  # [Z17] line 71. assumed by the authors
    metro_induction=800, metro_offset=2000, metro_period=1000, metro_on=200, metro_cycles=11,  # [C17]. assumed by the authors
)
VARIANTS2 = {
    "as-coded": dict(
        k_on=500.0,          # [C22]: 10000 - 9500 u. assumed by the authors
        rk_h=1.0 / 6.0,      # [C22]: one RK4 step of size 1/6 per day index
        rk_steps_per_day=1,  # [C22]
    ),
    "as-published": dict(k_on=1000.0, rk_h=1.0 / 6.0, rk_steps_per_day=6),  # [Z22] Eq. 2: 10,000 - 9,000 Lambda, rates per day
}
COMMON2 = dict(
    rS=0.0156,               # per day; [Z22] line 92: estimated by the authors from rising PSA (not a measurement of cells)
    rR=0.0091,               # per day; [Z22] line 92: estimated by the authors
    alpha_SR=1.0,            # [Z22] line 89: fixed by the authors (assumed)
    alpha_RS=None,           # None = the value in the deposited fits (6; fitted by the authors)
    beta=None,               # None = the value in the deposited fits (8; fitted by the authors)
    k=10000.0,               # [Z22] line 83: "arbitrarily set". assumed by the authors
    stop_frac=0.5,           # the trial's rule: stop at a 50% fall from baseline (protocol)
    horizon2_days=3650,      # assumed here (the authors' program stops at 1,750 day indices)
    days_per_month=30.4375,  # assumed here (365.25 / 12)
)
LEANTEST = dict(n_random=1000, n_steps_random=5000, seed=20171128)


# ----------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def check_sha(name, data):
    """Refuse a vendored file whose bytes are not the ones this program was written against."""
    got = sha256_bytes(data)
    if got != EXPECTED_SHA256[name]:
        raise ValueError(f"checksum mismatch for {name}: expected {EXPECTED_SHA256[name]}, got {got}")
    return got


def read_verified(name):
    data = (DATA / name).read_bytes()
    check_sha(name, data)
    return data


def load_reference():
    return json.loads(read_verified("reference.json").decode("utf8"))


def load_trial_data():
    """Deposited per-patient series (CC0): columns day, PSA, abiraterone flag, PSA / max PSA."""
    import io
    import scipy.io as sio
    series = sio.loadmat(io.BytesIO(read_verified("deposited/TrialPatientData.mat")))
    fits = sio.loadmat(io.BytesIO(read_verified("deposited/optimizedModelFits.mat")))["optimizedModelFits"]
    if fits.shape != (len(FIT_ORDER), 4):
        raise ValueError(f"optimizedModelFits has shape {fits.shape}, expected (32, 4)")
    out = {}
    for i, name in enumerate(FIT_ORDER):
        a = np.asarray(series[name], dtype=float)
        if a.ndim != 2 or a.shape[1] < 3:
            raise ValueError(f"{name}: expected at least three columns (day, PSA, flag)")
        out[name] = dict(days=a[:, 0].tolist(), psa=a[:, 1].tolist(), flag=[int(v) for v in a[:, 2]],
                         xS0=float(fits[i, 0]), xR0=float(fits[i, 1]), alpha_RS=float(fits[i, 2]), beta=float(fits[i, 3]))
    return out


def xml_table(xml_name, table_id):
    root = ET.fromstring(read_verified(xml_name))
    for tw in root.iter("table-wrap"):
        if tw.get("id") == table_id:
            return [[" ".join("".join(c.itertext()).split()) for c in tr] for tr in tw.iter("tr")]
    raise ValueError(f"table {table_id} not in {xml_name}")


# ----------------------------------------------------------------------------------------------
# Three-population model [Z17]
# ----------------------------------------------------------------------------------------------
def enumerate_matrices(values):
    """All assignments of the six values to (a12, a13, a21, a23, a31, a32) that satisfy the six
    inequalities of [Z17] (vendored text line 70): a31 > a21, a32 > a12, a13 > a23, a13 > a12,
    a23 > a21, a32 > a31. Returned as 3x3 matrices, rows = affected type, columns = acting type."""
    out = []
    for a12, a13, a21, a23, a31, a32 in itertools.permutations(values):
        if a31 > a21 and a32 > a12 and a13 > a23 and a13 > a12 and a23 > a21 and a32 > a31:
            out.append([[1.0, a12, a13], [a21, 1.0, a23], [a31, a32, 1.0]])
    return out


def growth_tminus(r3, k3, a31, a32, x1, x2, x3):
    """Per-capita growth rate of T- cells: third row of Eq. 1 of [Z17] divided by x3.
    [LEAN] growthTminus; pure arithmetic, so it also runs on exact fractions."""
    return r3 * (1 - (a31 * x1 + a32 * x2 + x3) / k3)


def rhs3(y, A, on, r, p):
    """Eq. 1 of [Z17]: dx_i/dt = r_i x_i (1 - sum_j a_ij x_j / K_i), with K1 = 1.5 x2 (0.5 x2 on
    abiraterone), K2 = 10,000 (100 on abiraterone), K3 = 10,000; Eq. 2: dPSA/dt = sum x_i - 0.5 PSA."""
    x1, x2, x3, psa = y
    k1 = (p.k1_on_factor if on else p.k1_off_factor) * x2
    k2 = p.k2_on if on else p.k2_off
    d1 = r[0] * x1 * (1 - (x1 + A[0][1] * x2 + A[0][2] * x3) / k1) if k1 > 0 else -x1  # no TP cells: no testosterone, T+ cannot persist
    d2 = r[1] * x2 * (1 - (A[1][0] * x1 + x2 + A[1][2] * x3) / k2)
    d3 = x3 * growth_tminus(r[2], p.k3, A[2][0], A[2][1], x1, x2, x3)
    dpsa = (x1 + x2 + x3) - p.psa_decay * psa
    return d1, d2, d3, dpsa


def step3(y, A, on, r, p, floor):
    """One unit of time: `substeps3` explicit steps ([C17] uses one). Floor as in [C17]."""
    dt = 1.0 / p.substeps3
    for _ in range(p.substeps3):
        d = rhs3(y, A, on, r, p)
        y = [y[i] + dt * d[i] for i in range(4)]
        if floor is not None:
            y = [v if v >= floor else floor for v in y]
    return y


def equilibrium3(mats, p):
    """Untreated equilibrium of each matrix, reached as [C17] reaches it: iterate the one-step map
    with r = 1 from (100, 100, 100), PSA 0, then floor. Computed here; nothing is copied."""
    A = np.array(mats, dtype=float)
    n = len(mats)
    x1 = np.full(n, 100.0); x2 = np.full(n, 100.0); x3 = np.full(n, 100.0); psa = np.zeros(n)
    for _ in range(p.ess_steps):
        k1 = p.k1_off_factor * x2
        d1 = x1 * (1 - (x1 + A[:, 0, 1] * x2 + A[:, 0, 2] * x3) / k1)
        d2 = x2 * (1 - (A[:, 1, 0] * x1 + x2 + A[:, 1, 2] * x3) / p.k2_off)
        d3 = x3 * (1 - (A[:, 2, 0] * x1 + A[:, 2, 1] * x2 + x3) / p.k3)
        dpsa = (x1 + x2 + x3) - p.psa_decay * psa
        x1, x2, x3, psa = x1 + d1, x2 + d2, x3 + d3, psa + dpsa
    ess = np.stack([x1, x2, x3, psa], axis=1)
    ess[ess < p.floor] = p.floor
    return ess.tolist()


def simulate3(A, policy, p, ess):
    """One run of the three-population model, indexed as [C17] indexes it (1-based: index 1 is the
    initial state). policy: 'none', 'continuous', 'metronomic', 'rule'."""
    r = [v * p.scale for v in p.r3pop]
    y0 = [p.init_frac * v for v in ess]
    zenith = p.zenith_frac * ess[3]
    nadir = zenith * p.nadir_ratio
    T = p.horizon3
    y, first = list(y0), 0
    while y[3] < zenith and first <= T:     # untreated growth until PSA reaches the treatment trigger
        first += 1
        y = step3(y, A, False, r, p, None)
    first = max(first, 1)
    flag = [0] * (T + 2)
    if policy == "continuous":
        for t in range(first, T + 1):
            flag[t] = 1
    elif policy == "metronomic":           # the fixed schedule of [C17] ("predetermined intermittent" in [Z17])
        for t in range(first, min(first + p.metro_induction, T) + 1):
            flag[t] = 1
        for c in range(p.metro_cycles):
            a = first + p.metro_offset + c * p.metro_period
            for t in range(a, min(a + p.metro_on, T) + 1):
                flag[t] = 1
    y = list(y0)
    sol = [None, tuple(y)]
    for t in range(2, T + 1):
        if policy == "rule":               # the trial's rule: on above the starting PSA, off below nadir, else unchanged
            flag[t] = 1 if y[3] > zenith else (0 if y[3] < nadir else flag[t - 1])
        y = step3(y, A, flag[t] == 1, r, p, p.floor)
        sol.append(tuple(y))
    share = [None] + [100.0 * s[2] / (s[0] + s[1] + s[2]) for s in sol[1:]]
    t5 = next((t for t in range(1, T + 1) if share[t] > 5), None)
    t90 = next((t for t in range(1, T + 1) if share[t] > 90), None)
    dose = 100.0 * sum(flag[1:T + 1]) / (T - first + 1)
    psa_ref = sol[max(first - 1, 1)][3]
    psa_min = min(s[3] for s in sol[first:])
    return dict(sol=sol, flag=flag, first=first, t5=t5, t90=t90, dose_pct=dose, zenith=zenith, nadir=nadir,
                share=share, psa_ref=psa_ref, psa_min_after_first=psa_min, r=r)


# ----------------------------------------------------------------------------------------------
# Two-population model [Z22]
# ----------------------------------------------------------------------------------------------
def growth_resistant(q, S, R):
    """Per-capita growth rate of resistant cells: Eq. 3 of [Z22] divided by xR. [LEAN] growthR with
    rR = beta r_R, b = alpha_RS, KR = K."""
    return q.beta * q.rR * (1 - (R + q.alpha_RS * S) / q.k)


def rhs2(S, R, u, q):
    """Eqs. 2-3 of [Z22]: dxS/dt = beta r_S xS (1 - (xS + alpha_SR xR) / K_S(u)),
    dxR/dt = beta r_R xR (1 - (xR + alpha_RS xS) / K); K_S = K off drug and k_on on drug."""
    ks = q.k_on if u else q.k
    return q.beta * q.rS * S * (1 - (S + q.alpha_SR * R) / ks), R * growth_resistant(q, S, R)


def day_step2(S, R, u, q):
    """Advance one day index: `rk_steps_per_day` fourth-order Runge-Kutta steps of size `rk_h`, then
    clip to [0, K] ([C22] takes one step of size 1/6 per day index)."""
    h = q.rk_h
    for _ in range(q.rk_steps_per_day):
        a1, b1 = rhs2(S, R, u, q)
        a2, b2 = rhs2(S + h * a1 / 2, R + h * b1 / 2, u, q)
        a3, b3 = rhs2(S + h * a2 / 2, R + h * b2 / 2, u, q)
        a4, b4 = rhs2(S + h * a3, R + h * b3, u, q)
        S = S + h * (a1 + 2 * (a2 + a3) + a4) / 6
        R = R + h * (b1 + 2 * (b2 + b3) + b4) / 6
        S = min(max(S, 0.0), q.k)
        R = min(max(R, 0.0), q.k)
    return S, R


def expand_schedule(days, flags):
    """Daily on/off schedule from the deposited record, as createU of [C22]: the flag of row i-1
    holds for day indices floor(t[i-1]) .. floor(t[i]) - 1 (0-based)."""
    u = [0] * int(math.floor(days[-1]))
    for i in range(1, len(days)):
        for d in range(int(math.floor(days[i - 1])), int(math.floor(days[i]))):
            u[d] = int(flags[i - 1])
    return u


def simulate2(S0, R0, policy, q, t_first, n_days, u_rec=None):
    """States S[0..n_days], R[0..n_days] and the schedule u[0..n_days]. policy: 'continuous' (drug on
    from day t_first), 'rule' (the trial's rule applied without delay, as solveSRODE_Adaptive of
    [C22]: on if total > total at t_first, off if total < stop_frac x that, else unchanged),
    'recorded' (u_rec), 'none'."""
    S, R = [S0], [R0]
    if policy == "recorded":
        u = list(u_rec[:n_days]) + [u_rec[n_days - 1] if n_days > 0 else 0]
    elif policy == "continuous":
        u = [1 if d >= t_first else 0 for d in range(n_days + 1)]
    elif policy == "none":
        u = [0] * (n_days + 1)
    else:
        u = [0] * (n_days + 1)
        u[0] = 1 if t_first == 0 else 0
    base = None
    for i in range(n_days):
        if i == t_first:
            base = S[i] + R[i]
        s, r = day_step2(S[i], R[i], u[i], q)
        S.append(s); R.append(r)
        if policy == "rule":
            if base is not None:
                tot = s + r
                u[i + 1] = 1 if tot > base else (0 if tot < base * q.stop_frac else u[i])
            else:
                u[i + 1] = u[i]
    return dict(S=S, R=R, u=u, t_first=t_first)


def ttp_base(run, last):
    """Pre-registered definition (prereg.json, analysis.definitions): first day d after the first
    abiraterone day with the drug on, total at or above its value on the first abiraterone day, and
    total on day d+1 not lower. Returns (days since first abiraterone, event). Not reached by day
    `last`: censored there."""
    S, R, u, t0 = run["S"], run["R"], run["u"], run["t_first"]
    base = S[t0] + R[t0]
    for d in range(t0 + 1, last):
        tot = S[d] + R[d]
        if u[d] == 1 and tot >= base and S[d + 1] + R[d + 1] >= tot:
            return d - t0, True
    return last - t0, False


def on_switches(u, start, end):
    """Days in [start, end) on which the drug is switched on (the day `start` counts if the drug is on)."""
    out = []
    for d in range(start, end):
        if u[d] == 1 and (d == start or u[d - 1] == 0):
            out.append(d)
    return out


def km_median(times, events):
    """Kaplan-Meier median: the smallest time at which the estimated survival is <= 0.5; None if not
    reached. Events at a time are taken before censorings at that time."""
    order = sorted(zip(times, [0 if e else 1 for e in events]))
    at_risk, s = len(order), 1.0
    i = 0
    while i < len(order):
        t = order[i][0]
        d = sum(1 for (tt, c) in order if tt == t and c == 0)
        n_t = sum(1 for (tt, c) in order if tt == t)
        if d:
            s *= (at_risk - d) / at_risk
            if s <= 0.5 + 1e-12:
                return t
        at_risk -= n_t
        i += n_t
    return None


def km_curve(times, events):
    order = sorted(zip(times, [0 if e else 1 for e in events]))
    xs, ys, at_risk, s = [0.0], [1.0], len(order), 1.0
    for t in sorted(set(t for t, _ in order)):
        d = sum(1 for (tt, c) in order if tt == t and c == 0)
        n_t = sum(1 for (tt, c) in order if tt == t)
        if d:
            xs += [t, t]; ys += [s, s * (at_risk - d) / at_risk]
            s *= (at_risk - d) / at_risk
        at_risk -= n_t
    xs.append(max(times)); ys.append(s)
    return xs, ys


def spearman(x, y):
    def ranks(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            for k in range(i, j + 1):
                r[idx[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def median(v):
    return float(np.median(v)) if len(v) else None


# ----------------------------------------------------------------------------------------------
# The Lean-pinned rules, tested on this program's own output  [LEAN]
# ----------------------------------------------------------------------------------------------
def admissible(P):
    """The named hypothesis `Admissible` of the Lean file, field by field (vectorised)."""
    return ((P["rS"] > 0) & (P["rR"] > 0) & (P["a"] >= 0) & (P["b"] > 0) & (P["Kon"] > 0) & (P["Kon"] <= P["Koff"])
            & (P["KR"] > 0) & (P["rS"] * (2 * P["Koff"] + P["a"] * P["KR"]) <= P["Kon"])
            & (P["rR"] * (2 * P["KR"] + P["b"] * P["Koff"]) <= P["KR"]))


def sample_admissible(rng, n):
    """Random parameter sets inside the hypothesis region. The ranges are choices made here (assumed),
    picked so that the drug lowers the sensitive capacity enough for the rule to take holidays in
    most sets: without a holiday the two arms are the same trajectory and the comparison is empty."""
    Koff = 10 ** rng.uniform(2, 4.5, n)
    KR = Koff * 10 ** rng.uniform(-0.5, 0.5, n)
    Kon = Koff * rng.uniform(0.005, 0.3, n)
    a = rng.uniform(0.0, 1.5, n)
    b = rng.uniform(0.05, 2.0, n)
    rS = rng.uniform(0.05, 1.0, n) * Kon / (2 * Koff + a * KR)
    rR = rng.uniform(0.05, 1.0, n) * KR / (2 * KR + b * Koff)
    P = dict(rS=rS, rR=rR, a=a, b=b, Kon=Kon, Koff=Koff, KR=KR)
    S0 = rng.uniform(0.3, 1.0, n) * Koff
    R0 = 10 ** rng.uniform(-4, -1.3, n) * KR
    return P, S0, R0


THETAS = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]   # resistant burden levels, as fractions of KR
PHIS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]           # resistant shares


def comparison_test(P, S0, R0, steps, stop_frac=0.5, schedule=None):
    """[LEAN] suppression_and_comparison, parts 2-4, on the explicit one-step map
    S' = S + rS S (1 - (S + a R)/K(u)), R' = R + rR R (1 - (R + b S)/KR).
    Runs continuous dosing and the trial's rule (on at the start; off when S+R < stop_frac x the
    starting total; on again when S+R > the starting total) from the same start, and returns the
    largest violation of S(rule) >= S(continuous) and R(rule) <= R(continuous) (relative to the
    capacities), the number of threshold crossings that come earlier under the rule, the largest
    excursion out of the box, and how many parameter sets took at least one holiday. With
    `schedule` (a function step -> boolean array) the drug follows that schedule instead of the
    rule: the theorem is about ANY schedule."""
    P = {k: np.asarray(v, dtype=float) for k, v in P.items()}
    Sc, Rc = np.array(S0, dtype=float), np.array(R0, dtype=float)
    Su, Ru = Sc.copy(), Rc.copy()
    n = Sc.size
    on = np.ones(n, dtype=bool)
    base = Sc + Rc
    worst_S = worst_R = worst_box = 0.0
    holiday = np.zeros(n, dtype=bool)
    inf = np.iinfo(np.int64).max
    cross = {(kind, lvl, arm): np.full(n, inf, dtype=np.int64)
             for kind, lvls in (("theta", THETAS), ("phi", PHIS)) for lvl in lvls for arm in ("c", "u")}
    for step in range(steps + 1):
        for lvl in THETAS:
            for arm, R in (("c", Rc), ("u", Ru)):
                c = cross[("theta", lvl, arm)]
                c[(R >= lvl * P["KR"]) & (c == inf)] = step
        for lvl in PHIS:
            for arm, S, R in (("c", Sc, Rc), ("u", Su, Ru)):
                c = cross[("phi", lvl, arm)]
                c[(R >= lvl * (S + R)) & (c == inf)] = step
        worst_S = max(worst_S, float(np.max((Sc - Su) / P["Koff"])))
        worst_R = max(worst_R, float(np.max((Ru - Rc) / P["KR"])))
        worst_box = max(worst_box, float(np.max(np.maximum.reduce([-Su / P["Koff"], Su / P["Koff"] - 1, -Ru / P["KR"], Ru / P["KR"] - 1,
                                                                    -Sc / P["Koff"], Sc / P["Koff"] - 1, -Rc / P["KR"], Rc / P["KR"] - 1]))))
        tot = Su + Ru
        if schedule is None:
            on = np.where(tot > base, True, np.where(tot < stop_frac * base, False, on))
        else:
            on = schedule(step)
        holiday |= ~on
        cap_u = np.where(on, P["Kon"], P["Koff"])
        Sc, Rc = (Sc + P["rS"] * Sc * (1 - (Sc + P["a"] * Rc) / P["Kon"]),
                  Rc + P["rR"] * Rc * (1 - (Rc + P["b"] * Sc) / P["KR"]))
        Su, Ru = (Su + P["rS"] * Su * (1 - (Su + P["a"] * Ru) / cap_u),
                  Ru + P["rR"] * Ru * (1 - (Ru + P["b"] * Su) / P["KR"]))
    earlier = 0
    for kind, lvls in (("theta", THETAS), ("phi", PHIS)):
        for lvl in lvls:
            earlier += int(np.sum(cross[(kind, lvl, "u")] < cross[(kind, lvl, "c")]))
    return dict(worst_S=worst_S, worst_R=worst_R, worst_box=worst_box, earlier_crossings=earlier,
                sets=int(n), sets_with_holiday=int(holiday.sum()), steps=steps)


def suppression_exact(states, r3, k3, a31, a32):
    """[LEAN] threePop_suppression on sampled states, in exact rational arithmetic (every float is a
    rational): raising x1 or x2 by one cell lowers the T- per-capita growth rate by exactly
    r3 a31 / K3 or r3 a32 / K3. Also returns the largest relative deviation in float64."""
    fr = lambda v: Fraction(v)
    R3, K3, A31, A32 = fr(r3), fr(k3), fr(a31), fr(a32)
    worst_exact, worst_float, not_decreasing = Fraction(0), 0.0, 0
    for (x1, x2, x3, _) in states:
        X1, X2, X3 = fr(x1), fr(x2), fr(x3)
        g = growth_tminus(R3, K3, A31, A32, X1, X2, X3)
        for dx1, dx2, coef, fcoef in ((1, 0, A31, a31), (0, 1, A32, a32)):
            g2 = growth_tminus(R3, K3, A31, A32, X1 + dx1, X2 + dx2, X3)
            expect = R3 * coef / K3
            worst_exact = max(worst_exact, abs((g - g2) - expect) / expect)
            if not g2 < g:
                not_decreasing += 1
            gf = growth_tminus(r3, k3, a31, a32, x1, x2, x3)
            gf2 = growth_tminus(r3, k3, a31, a32, x1 + dx1, x2 + dx2, x3)
            if not gf2 < gf:
                not_decreasing += 1
            fexp = r3 * fcoef / k3
            worst_float = max(worst_float, abs((gf - gf2) - fexp) / fexp)
    return dict(states=len(states), worst_relative_exact=float(worst_exact), worst_relative_float64=worst_float,
                not_decreasing=not_decreasing)


ZHANG2017_PAIR = dict(rS=0.0034657, rR=0.0066542, a=0.5, b=0.9, Kon=100.0, Koff=10000.0, KR=10000.0)  # the Lean witness


def broken_variant():
    """A variant that must fail: sensitive cells HELP resistant cells (b < 0), outside the hypothesis.
    The comparison must then be violated."""
    P = dict(ZHANG2017_PAIR, b=-0.9)
    return comparison_test({k: [v] for k, v in P.items()}, [2800.0], [10.0], 5000), bool(admissible({k: np.array([v]) for k, v in P.items()})[0])


# ----------------------------------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------------------------------
def classify(ess):
    share = 100.0 * ess[2] / (ess[0] + ess[1] + ess[2])
    return share, ("no_Tminus" if share < 0.1 else "low_Tminus" if share < 20 else "Tminus_at_least_20pct")


def rel(sim, ref):
    return abs(sim - ref) / abs(ref)


def analyse_three_population(p, ref, sample_every=50):
    mats = enumerate_matrices(p.coeff_values)
    ess = equilibrium3(mats, p)
    out = dict(n_orderings=len(mats), matrices=[])
    counts = {"no_Tminus": 0, "low_Tminus": 0, "Tminus_at_least_20pct": 0}
    supp = dict(states=0, worst_relative_exact=0.0, worst_relative_float64=0.0, not_decreasing=0)
    runs_keep = {}
    P1, P2 = ref["model_2017"]["table3_patient1"]["value"], ref["model_2017"]["table3_patient2"]["value"]
    responders = violations = 0
    for A, e in zip(mats, ess):
        share, cls = classify(e)
        counts[cls] += 1
        cont = simulate3(A, "continuous", p, e)
        rule = simulate3(A, "rule", p, e)
        responder = cont["psa_min_after_first"] <= 0.5 * cont["psa_ref"]
        later = lambda a, b: (a is None) or (b is not None and a >= b)   # a (rule) no earlier than b (continuous); None = not within the horizon
        ok90, ok5 = later(rule["t90"], cont["t90"]), later(rule["t5"], cont["t5"])
        if responder:
            responders += 1
            violations += 0 if (ok90 and ok5) else 1
        for run in (cont, rule):
            s = suppression_exact(run["sol"][1::sample_every], run["r"][2], p.k3, A[2][0], A[2][1])
            supp["states"] += s["states"]; supp["not_decreasing"] += s["not_decreasing"]
            supp["worst_relative_exact"] = max(supp["worst_relative_exact"], s["worst_relative_exact"])
            supp["worst_relative_float64"] = max(supp["worst_relative_float64"], s["worst_relative_float64"])
        tag = "patient1" if A == P1 else "patient2" if A == P2 else None
        out["matrices"].append(dict(matrix=A, equilibrium=e, tminus_share_pct=share, cls=cls, table3=tag, responder=bool(responder),
                                    first_treatment_step=cont["first"], continuous=dict(t5=cont["t5"], t90=cont["t90"]),
                                    rule=dict(t5=rule["t5"], t90=rule["t90"], dose_pct=rule["dose_pct"]),
                                    rule_not_earlier=bool(ok90 and ok5)))
        if tag:
            runs_keep[tag] = dict(A=A, ess=e, continuous=cont, rule=rule, metronomic=simulate3(A, "metronomic", p, e))
    out["class_counts"] = counts
    # descriptive, added after registration: the same split if any T- above the floor counts as "low"
    present = [m for m in out["matrices"] if m["equilibrium"][2] > p.floor]
    out["class_counts_if_any_Tminus_above_floor_counts_as_low"] = dict(
        no_Tminus=len(out["matrices"]) - len(present), low_Tminus=sum(1 for m in present if m["tminus_share_pct"] < 20),
        Tminus_at_least_20pct=sum(1 for m in present if m["tminus_share_pct"] >= 20))
    out["responders"] = responders
    out["responder_violations"] = violations
    out["suppression"] = supp
    table1 = {}
    for tag, runs in runs_keep.items():
        table1[tag] = {name: dict(t5=runs[pol]["t5"], t90=runs[pol]["t90"], dose_pct=runs[pol]["dose_pct"], first=runs[pol]["first"])
                       for name, pol in (("MTD", "continuous"), ("Metronomic", "metronomic"), ("Adaptive", "rule"))}
    out["table1"] = table1
    return out, runs_keep


def table1_only(p, ref):
    """Table 1 under another variant (sensitivity)."""
    res = {}
    for tag in ("patient1", "patient2"):
        A = ref["model_2017"][f"table3_{tag}"]["value"]
        e = equilibrium3([A], p)[0]
        res[tag] = {}
        for name, pol in (("MTD", "continuous"), ("Metronomic", "metronomic"), ("Adaptive", "rule")):
            r = simulate3(A, pol, p, e)
            res[tag][name] = dict(t5=r["t5"], t90=r["t90"], dose_pct=r["dose_pct"], first=r["first"],
                                  min_population=min(min(s[:3]) for s in r["sol"][1:]))
    return res


def criterion_c1(sim, ref):
    t1 = ref["model_2017"]["table1"]["value"]
    rows, worst, indefinite_ok, dose_rule, dose_metro = [], 0.0, True, [], []
    for tag in ("patient1", "patient2"):
        for name in ("MTD", "Metronomic", "Adaptive"):
            for key in ("t5", "t90"):
                r, s = t1[tag][name][key], sim[tag][name][key]
                if r is None:
                    ok = s is None
                    indefinite_ok &= ok
                    rows.append(dict(quantity=f"{tag} {name} {key}", reference="Indefinite", simulated="Indefinite" if s is None else s,
                                     residual=None, ok=ok))
                else:
                    e = rel(s, r) if s is not None else float("inf")
                    worst = max(worst, e)
                    rows.append(dict(quantity=f"{tag} {name} {key}", reference=r, simulated=s, residual=None if s is None else s - r,
                                     relative_error=e, ok=e <= 0.02))
        dose_rule.append(sim[tag]["Adaptive"]["dose_pct"])
        dose_metro.append(sim[tag]["Metronomic"]["dose_pct"])
        rows.append(dict(quantity=f"{tag} Adaptive dose %", reference=t1[tag]["Adaptive"]["dose_text"], simulated=dose_rule[-1],
                         residual=None, ok=dose_rule[-1] <= 1.5))
        rows.append(dict(quantity=f"{tag} Metronomic dose %", reference=24.1, simulated=dose_metro[-1], residual=dose_metro[-1] - 24.1,
                         ok=abs(dose_metro[-1] - 24.1) <= 1.0))
    passed = all(r["ok"] for r in rows)
    failed = worst > 0.10 or not indefinite_ok or max(dose_rule) > 5.0
    return dict(outcome="pass" if passed else "fail" if failed else "mixed", worst_relative_error_finite_times=worst,
                finite_times_within_2pct=sum(1 for r in rows if "relative_error" in r and r["ok"]),
                finite_times=sum(1 for r in rows if "relative_error" in r), indefinite_reproduced=indefinite_ok, rows=rows)


def analyse_two_population(q, data, ref, alpha_override=None):
    """Per patient: recorded schedule, continuous dosing, the ideal rule."""
    H = q.horizon2_days
    pats = {}
    for name in FIT_ORDER:
        d = data[name]
        qq = SimpleNamespace(**vars(q))
        qq.alpha_RS = alpha_override if alpha_override is not None else (q.alpha_RS if q.alpha_RS is not None else d["alpha_RS"])
        qq.beta = q.beta if q.beta is not None else d["beta"]
        u_rec = expand_schedule(d["days"], d["flag"])
        t_max = len(u_rec)
        t0 = u_rec.index(1)
        rec = simulate2(d["xS0"], d["xR0"], "recorded", qq, t0, t_max - 1, u_rec)
        cont = simulate2(d["xS0"], d["xR0"], "continuous", qq, t0, t0 + H)
        rule = simulate2(d["xS0"], d["xR0"], "rule", qq, t0, t0 + H)
        pats[name] = dict(q=qq, u_rec=u_rec, t_max=t_max, t0=t0, rec=rec, cont=cont, rule=rule,
                          ttp_rec=ttp_base(rec, t_max - 1), ttp_cont=ttp_base(cont, t0 + H), ttp_rule=ttp_base(rule, t0 + H))
    return pats


def cohort_summary(pats, names, key, dpm):
    t = [pats[n][key][0] for n in names]
    e = [pats[n][key][1] for n in names]
    m = km_median(t, e)
    return dict(n=len(names), events=int(sum(e)), median_days=m, median_months=None if m is None else m / dpm,
                largest_time_days=max(t), largest_time_months=max(t) / dpm, times_days=t, events_flags=[bool(x) for x in e])


def off_fraction(u, start, end):
    return None if end <= start else sum(1 for d in range(start, end) if u[d] == 0) / (end - start)


def analyse_trial(q, data, ref, pats):
    dpm = q.days_per_month
    out = {}
    out["soc_continuous"] = cohort_summary(pats, SOC, "ttp_cont", dpm)
    out["adaptive_recorded"] = cohort_summary(pats, ADAPTIVE, "ttp_rec", dpm)
    out["adaptive_recorded_without_P1002"] = cohort_summary(pats, [n for n in ADAPTIVE if n != "P1002"], "ttp_rec", dpm)
    out["adaptive_ideal_rule"] = cohort_summary(pats, ADAPTIVE, "ttp_rule", dpm)
    out["adaptive_continuous"] = cohort_summary(pats, ADAPTIVE, "ttp_cont", dpm)
    out["soc_ideal_rule"] = cohort_summary(pats, SOC, "ttp_rule", dpm)
    out["soc_recorded"] = cohort_summary(pats, SOC, "ttp_rec", dpm)
    # off-drug fraction and cycles, adaptive cohort
    per = {}
    for n in ADAPTIVE:
        p = pats[n]
        t0, t_max = p["t0"], p["t_max"]
        meas_off = off_fraction(p["u_rec"], t0, t_max)
        end_sim = min(t0 + p["ttp_rule"][0], t_max - 1)
        sim_off = off_fraction(p["rule"]["u"], t0, end_sim)
        sw_meas = on_switches(p["u_rec"], t0, t_max)
        sw_sim = on_switches(p["rule"]["u"], t0, t_max)
        per[n] = dict(record_days_after_first_abiraterone=t_max - t0, measured_off_fraction=meas_off, simulated_off_fraction=sim_off,
                      simulated_window_days=end_sim - t0, measured_cycles=max(len(sw_meas) - 1, 0), simulated_cycles=max(len(sw_sim) - 1, 0),
                      simulated_cycle_lengths_resumption_to_resumption=[b - a for a, b in zip(sw_sim[1:], sw_sim[2:])],
                      simulated_cycle_lengths_start_to_start=[b - a for a, b in zip(sw_sim, sw_sim[1:])],
                      measured_cycle_lengths_start_to_start=[b - a for a, b in zip(sw_meas, sw_meas[1:])])
    out["adaptive_per_patient"] = per
    sim_offs = [v["simulated_off_fraction"] for v in per.values() if v["simulated_off_fraction"] is not None]
    meas_offs = [v["measured_off_fraction"] for v in per.values() if v["measured_off_fraction"] is not None]
    out["off_fraction"] = dict(simulated_mean=float(np.mean(sim_offs)), simulated_n=len(sim_offs),
                               measured_mean_of_patients=float(np.mean(meas_offs)), measured_n=len(meas_offs),
                               measured_pooled=sum(sum(1 for d in range(pats[n]["t0"], pats[n]["t_max"]) if pats[n]["u_rec"][d] == 0) for n in ADAPTIVE)
                               / sum(pats[n]["t_max"] - pats[n]["t0"] for n in ADAPTIVE))
    lit = [x for v in per.values() for x in v["simulated_cycle_lengths_resumption_to_resumption"]]
    wide = [x for v in per.values() for x in v["simulated_cycle_lengths_start_to_start"]]
    meas_len = [x for v in per.values() for x in v["measured_cycle_lengths_start_to_start"]]
    out["cycles"] = dict(simulated_median=median([v["simulated_cycles"] for v in per.values()]),
                         measured_median=median([v["measured_cycles"] for v in per.values()]),
                         simulated_cycle_length_median_days=median(lit), simulated_cycle_lengths_n=len(lit),
                         simulated_cycle_length_start_to_start_median_days=median(wide), simulated_cycle_lengths_start_to_start_n=len(wide),
                         measured_cycle_length_start_to_start_median_days=median(meas_len), measured_cycle_lengths_n=len(meas_len))
    # C9: every fitted patient, ideal rule against continuous
    not_earlier = [n for n in FIT_ORDER if pats[n]["ttp_rule"][0] >= pats[n]["ttp_cont"][0]]
    out["c9"] = dict(n=len(FIT_ORDER), rule_not_earlier=len(not_earlier), earlier=[n for n in FIT_ORDER if n not in not_earlier],
                     strictly_later=sum(1 for n in FIT_ORDER if pats[n]["ttp_rule"][0] > pats[n]["ttp_cont"][0]),
                     both_censored=sum(1 for n in FIT_ORDER if not pats[n]["ttp_rule"][1] and not pats[n]["ttp_cont"][1]))
    # ordering of the trajectories themselves (outside the theorem: RK4 scheme), descriptive
    ordered = 0
    for n in FIT_ORDER:
        rc, ru = pats[n]["cont"]["R"], pats[n]["rule"]["R"]
        ordered += int(all(b <= a * (1 + 1e-9) + 1e-9 for a, b in zip(rc, ru)))
    out["resistant_never_larger_under_rule"] = dict(n=len(FIT_ORDER), holds=ordered)
    # C11
    a4 = ref["model_2022"]["appendix2_table4"]["value"]
    names = [n for n in SOC if n in a4]
    x = [pats[n]["ttp_cont"][0] for n in names]
    y = [a4[n]["ttp_months"] for n in names]
    out["c11"] = dict(n=len(names), spearman=spearman(x, y) if len(names) >= 3 else None,
                      model_ttp_months=[v / dpm for v in x], clinical_ttp_months=y, patients=names)
    na = [n for n in ADAPTIVE if n in a4]
    out["adaptive_rank_descriptive"] = dict(n=len(na), spearman=spearman([pats[n]["ttp_rec"][0] for n in na], [a4[n]["ttp_months"] for n in na]))
    # reproduction of Appendix 2-table 4 (state at first abiraterone): added after registration, descriptive
    worst, rows = 0.0, {}
    for n in FIT_ORDER:
        if n in a4:
            p = pats[n]
            s, r = p["rec"]["S"][p["t0"]], p["rec"]["R"][p["t0"]]
            e = max(rel(s, a4[n]["xS_tABI"]), rel(r, a4[n]["xR_tABI"]))
            rows[n] = dict(xS=s, xR=r, table4_xS=a4[n]["xS_tABI"], table4_xR=a4[n]["xR_tABI"], worst_relative=e)
            worst = max(worst, e)
    a3 = ref["model_2022"]["appendix2_table3"]["value"]
    same = [n for n in FIT_ORDER if abs(data[n]["xS0"] - a3[n]["xS0"]) < 0.006 and abs(data[n]["xR0"] - a3[n]["xR0"]) < 0.006]
    out["appendix_check"] = dict(patients=len(rows), worst_relative_difference_to_table4=worst,
                                 within_1pct=sum(1 for v in rows.values() if v["worst_relative"] <= 0.01), rows=rows,
                                 deposited_fits_equal_to_appendix2_table3=len(same), deposited_fits_differ=[n for n in FIT_ORDER if n not in same])
    return out


def analyse_c10(q, data, ref):
    """Statement at line 93 of the 2022 text: with alpha_RS = 6 the resistant population falls over
    successive ideal cycles; with the pre-trial ratio of about 2 it does not."""
    res = {}
    for alpha in (6.0, 2.0):
        pats = analyse_two_population(q, {n: data[n] for n in FIT_ORDER}, ref, alpha_override=alpha)
        for n in ADAPTIVE:
            p = pats[n]
            sw = on_switches(p["rule"]["u"], p["t0"], len(p["rule"]["u"]))
            r0 = p["rule"]["R"][p["t0"]]
            r4 = p["rule"]["R"][sw[4]] if len(sw) >= 5 else None
            res.setdefault(n, {})[alpha] = dict(R_first_abiraterone=r0, R_fourth_resumption=r4, resumptions=len(sw) - 1)
    evaluable = [n for n in ADAPTIVE if res[n][6.0]["R_fourth_resumption"] is not None and res[n][2.0]["R_fourth_resumption"] is not None]
    both = [n for n in evaluable if res[n][6.0]["R_fourth_resumption"] < res[n][6.0]["R_first_abiraterone"]
            and res[n][2.0]["R_fourth_resumption"] > res[n][2.0]["R_first_abiraterone"]]
    down6 = [n for n in ADAPTIVE if res[n][6.0]["R_fourth_resumption"] is not None and res[n][6.0]["R_fourth_resumption"] < res[n][6.0]["R_first_abiraterone"]]
    up2 = [n for n in ADAPTIVE if res[n][2.0]["R_fourth_resumption"] is not None and res[n][2.0]["R_fourth_resumption"] > res[n][2.0]["R_first_abiraterone"]]
    return dict(evaluable=len(evaluable), both_hold=len(both), evaluable_patients=evaluable,
                alpha6_evaluable=sum(1 for n in ADAPTIVE if res[n][6.0]["R_fourth_resumption"] is not None), alpha6_falls=len(down6),
                alpha2_evaluable=sum(1 for n in ADAPTIVE if res[n][2.0]["R_fourth_resumption"] is not None), alpha2_rises=len(up2),
                per_patient={n: {str(a): v for a, v in d.items()} for n, d in res.items()})


def recount_clinical(ref, dpm):
    """C12 (descriptive): medians of the per-patient clinical times to progression."""
    a4 = ref["model_2022"]["appendix2_table4"]["value"]
    km = ref["model_2022"]["km_plot_trial"]["value"]
    out = {}
    for cohort, prefix, reported in (("adaptive", "P", 33.5), ("control", "C", 14.3)):
        t4 = [v["ttp_months"] for n, v in a4.items() if n.startswith(prefix)]
        tk = [t for t, _ in km[cohort]]
        ek = [c == 0 for _, c in km[cohort]]
        plain4, plaink, kmm = median(t4), median(tk), km_median(tk, ek)
        best = min((abs(v - reported), v) for v in (plain4, plaink, kmm) if v is not None)
        out[cohort] = dict(reported_median_months=reported, table4_n=len(t4), table4_plain_median=plain4,
                           kmplot_n=len(tk), kmplot_censored=int(sum(1 for e in ek if not e)), kmplot_plain_median=plaink,
                           kmplot_kaplan_meier_median=kmm, same_values_in_both=sorted(t4) == sorted(tk),
                           nearest_recount=best[1], verdict="confirmed" if best[0] <= 0.5 else "differs")
    return out


def lean_tests(args, three, quick=False):
    rng = np.random.default_rng(args.seed)
    n = 200 if quick else args.n_random
    steps = 2000 if quick else args.n_steps_random
    P, S0, R0 = sample_admissible(rng, n)
    inside = int(admissible(P).sum())
    cmp_ = comparison_test(P, S0, R0, steps)
    blocks = rng.integers(1, 400, n)                      # arbitrary schedules: blocks of random length, on or off at random
    pattern = rng.random((64, n))
    rnd = comparison_test(P, S0, R0, steps, schedule=lambda step: pattern[(step // blocks) % 64, np.arange(n)] < 0.5)
    broken, broken_inside = broken_variant()
    witness_inside = bool(admissible({k: np.array([v]) for k, v in ZHANG2017_PAIR.items()})[0])
    return dict(
        a_suppression=three["suppression"] if three else None,
        b_comparison=dict(cmp_, sampled_inside_region=inside, seed=args.seed),
        b_random_schedules=rnd,
        c_broken=dict(violation_R=broken["worst_R"], violation_S=broken["worst_S"], earlier_crossings=broken["earlier_crossings"],
                      inside_region=broken_inside, reported=bool(broken["worst_R"] > 1e-9 or broken["earlier_crossings"] > 0)),
        witness_inside_region=witness_inside,
    )


def region_report(p3, q, beta, alpha_rs):
    """Which of the papers' parameter sets lie inside the hypothesis region of the Lean theorem
    (two-population explicit map). Arithmetic on the parameters only."""
    def lhs(rS, a, Kon, Koff, KR, rR, b):
        return dict(stepS_lhs=rS * (2 * Koff + a * KR), stepS_rhs=Kon, stepR_lhs=rR * (2 * KR + b * Koff), stepR_rhs=KR,
                    inside=bool(rS * (2 * Koff + a * KR) <= Kon and rR * (2 * KR + b * Koff) <= KR))
    out = {}
    for tag, sc, rr in (("as-coded", 0.01, VARIANTS3["as-coded"]["r3pop"]), ("as-published", 0.1, VARIANTS3["as-published"]["r3pop"])):
        for pt, a, b in (("patient1", 0.5, 0.9), ("patient2", 0.7, 0.9)):
            out[f"2017 TP/T- pair, {pt}, {tag}"] = lhs(sc * rr[1], a, p3.k2_on, p3.k2_off, p3.k3, sc * rr[2], b)
    for tag, v in VARIANTS2.items():
        per_day = beta * v["rk_h"] * v["rk_steps_per_day"]
        out[f"2022 model, {tag}, one explicit step per day"] = lhs(per_day * q.rS, q.alpha_SR, v["k_on"], q.k, q.k, per_day * q.rR, alpha_rs)
    return out


# ----------------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------------
def make_figure(path, three_runs, three, pats, trial, ref, data, q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    # A: three-population, patient #1, rule
    r = three_runs["patient1"]["rule"]
    T = len(r["sol"]) - 1
    t = np.arange(1, T + 1)
    sol = np.array(r["sol"][1:])
    a = ax[0, 0]
    a.fill_between(t, 0, 15000, where=np.array(r["flag"][1:T + 1]) == 1, color="0.85", step="mid", label="drug on")
    for i, (lab, col) in enumerate((("T+ (needs androgen)", "tab:blue"), ("TP (makes testosterone)", "tab:red"), ("T- (resistant)", "tab:green"))):
        a.plot(t, sol[:, i], color=col, lw=1.2, label=lab)
    a.set_ylim(0, 15000); a.set_xlabel("simulation step"); a.set_ylabel("cells (model units)")
    a.set_title("A  Three-population model, matrix of patient #1,\ntrial's rule (simulated, settings of the authors' program)", fontsize=10)
    a.legend(fontsize=7, loc="upper right")
    # B: Table 1
    a = ax[0, 1]
    t1 = ref["model_2017"]["table1"]["value"]
    xs, ys = [], []
    for tag in ("patient1", "patient2"):
        for name in ("MTD", "Metronomic", "Adaptive"):
            for key in ("t5", "t90"):
                if t1[tag][name][key] is not None and three["table1"][tag][name][key] is not None:
                    xs.append(t1[tag][name][key]); ys.append(three["table1"][tag][name][key])
    a.loglog(xs, ys, "o", color="tab:purple")
    lim = [200, 12000]
    a.plot(lim, lim, "k--", lw=0.8)
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("paper's Table 1 (authors' simulation), steps"); a.set_ylabel("this program, steps")
    a.set_title("B  Times to 5% and 90% T-: paper's Table 1 against\nthis program (both simulated)", fontsize=10)
    # C: one adaptive patient
    name = max(ADAPTIVE, key=lambda n: pats[n]["t_max"])
    p, d = pats[name], data[name]
    a = ax[0, 2]
    tot = np.array(p["rec"]["S"]) + np.array(p["rec"]["R"])
    a.fill_between(np.arange(p["t_max"]), 0, 1.05, where=np.array(p["u_rec"]) == 1, color="0.85", step="post", label="drug on (deposited record)")
    a.plot(d["days"], np.array(d["psa"]) / max(d["psa"]), "ko", ms=3, label="PSA / max (measured, deposited)")
    a.plot(np.arange(len(tot)), tot / tot.max(), color="tab:red", lw=1.2, label="model total / max (simulated, authors' fit)")
    a.plot(np.arange(len(tot)), np.array(p["rec"]["R"]) / tot.max(), color="tab:green", lw=1, ls=":", label="model resistant (never measured)")
    a.set_ylim(0, 1.05); a.set_xlabel("day"); a.set_ylabel("fraction of maximum")
    a.set_title(f"C  Two-population model, patient {name}, recorded schedule", fontsize=10)
    a.legend(fontsize=7, loc="upper left")
    # D: Kaplan-Meier
    a = ax[1, 0]
    km = ref["model_2022"]["km_plot_trial"]["value"]
    for cohort, col, lab in (("adaptive", "tab:red", "adaptive, clinical (measured)"), ("control", "tab:blue", "continuous, clinical (measured)")):
        x, y = km_curve([t for t, _ in km[cohort]], [c == 0 for _, c in km[cohort]])
        a.plot(x, y, color=col, lw=1.8, label=lab)
    dpm = q.days_per_month
    for key, col, lab in (("adaptive_recorded", "tab:red", "adaptive cohort, model, recorded schedule (simulated)"),
                          ("soc_continuous", "tab:blue", "continuous cohort, model, continuous dosing (simulated)")):
        c = trial[key]
        x, y = km_curve([v / dpm for v in c["times_days"]], c["events_flags"])
        a.plot(x, y, color=col, lw=1.2, ls="--", label=lab)
    a.axhline(0.5, color="0.6", lw=0.6)
    a.set_xlabel("months since first abiraterone"); a.set_ylabel("fraction not progressed"); a.set_xlim(0, 75)
    a.set_title("D  Time to progression. The clinical comparison was not\nrandomized; the model's parameters were fitted to these patients", fontsize=10)
    a.legend(fontsize=7, loc="upper right")
    # E: off-drug fraction
    a = ax[1, 1]
    per = trial["adaptive_per_patient"]
    names = list(per)
    xm = [per[n]["measured_off_fraction"] for n in names]
    xsim = [per[n]["simulated_off_fraction"] if per[n]["simulated_off_fraction"] is not None else np.nan for n in names]
    idx = np.arange(len(names))
    a.bar(idx - 0.2, xm, 0.4, color="0.3", label="deposited treatment record (measured)")
    a.bar(idx + 0.2, xsim, 0.4, color="tab:orange", label="model, ideal rule (simulated)")
    a.axhline(0.46, color="tab:blue", lw=1, ls="--", label="text lines 19, 75: 46%")
    a.axhline(0.54, color="tab:red", lw=1, ls="--", label="text line 102: 54%")
    a.set_xticks(idx); a.set_xticklabels([n[1:] for n in names], rotation=90, fontsize=7)
    a.set_ylabel("fraction of days off abiraterone"); a.set_ylim(0, 1)
    a.set_title("E  Time off drug per adaptive patient; the 2022 text\ngives two values and neither is chosen here", fontsize=10)
    a.legend(fontsize=7, loc="upper right")
    # F: per-patient
    a = ax[1, 2]
    c11 = trial["c11"]
    a.plot(c11["clinical_ttp_months"], c11["model_ttp_months"], "o", color="tab:blue")
    for n, x, y in zip(c11["patients"], c11["clinical_ttp_months"], c11["model_ttp_months"]):
        a.annotate(n[1:], (x, y), fontsize=6, xytext=(2, 2), textcoords="offset points")
    a.set_xlabel("clinical time to progression, months (measured)"); a.set_ylabel("model TTP under continuous dosing, months (simulated)")
    a.set_yscale("log")
    a.set_title(f"F  Continuous cohort, per patient (in-sample).\nSpearman rho = {c11['spearman']:.2f}, n = {c11['n']}", fontsize=10)
    fig.suptitle("zhang-adaptive-abiraterone: Lotka-Volterra competition model of adaptive abiraterone against the papers' numbers.\n"
                 "Agreement cannot show that competitive suppression is why the trial's patients did better.", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def build_params(args):
    v3 = dict(COMMON3, **VARIANTS3[args.variant3])
    v2 = dict(COMMON2, **VARIANTS2[args.variant2])
    p3 = SimpleNamespace(**{k: (getattr(args, k) if getattr(args, k) is not None else v) for k, v in v3.items()})
    q = SimpleNamespace(**{k: (getattr(args, k) if getattr(args, k) is not None else v) for k, v in v2.items()})
    overridden = sorted(k for k in list(v3) + list(v2) if getattr(args, k) is not None)
    if args.variant3 != "as-coded":
        overridden.append("variant3")
    if args.variant2 != "as-coded":
        overridden.append("variant2")
    for k, v in LEANTEST.items():
        if getattr(args, k) != v:
            overridden.append(k)
    return p3, q, overridden


def variant_params(kind, name):
    if kind == 3:
        return SimpleNamespace(**dict(COMMON3, **VARIANTS3[name]))
    return SimpleNamespace(**dict(COMMON2, **VARIANTS2[name]))


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def run(args):
    p3, q, overridden = build_params(args)
    ref = load_reference()
    data = load_trial_data()
    dpm = q.days_per_month
    print("three-population model ...", flush=True)
    three, three_runs = analyse_three_population(p3, ref)
    c1 = criterion_c1(three["table1"], ref)
    print("two-population model ...", flush=True)
    pats = analyse_two_population(q, data, ref)
    trial = analyse_trial(q, data, ref, pats)
    c10 = analyse_c10(q, data, ref)
    recount = recount_clinical(ref, dpm)
    print("Lean-pinned rules ...", flush=True)
    lean = lean_tests(args, three)
    lean_status = None
    if args.lean_dry_run:
        lj = json.loads(Path(args.lean_dry_run).read_text())
        lean_status = dict(law_id=lj.get("law_id"), status=lj.get("status"), reasons=lj.get("reasons"), checked_at=lj.get("checked_at"),
                           mutants_rejected=sum(1 for m in lj["steps"]["mutants"]["results"] if m["rejected"]),
                           mutants=len(lj["steps"]["mutants"]["results"]), axioms=lj["steps"]["axioms"].get("printed"))
    # sensitivities (no criterion)
    print("sensitivity variants ...", flush=True)
    sens = {}
    pub3 = variant_params(3, "as-published")
    sens["three_population_as_published_one_step_per_unit_time"] = table1_only(pub3, ref)
    pub3fine = variant_params(3, "as-published"); pub3fine.substeps3 = 20
    sens["three_population_as_published_20_substeps"] = table1_only(pub3fine, ref)
    scan = {}
    for f in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):    # the nearest variant, as the pre-registration asks when C1 fails; nothing is re-tuned
        pv = SimpleNamespace(**vars(p3)); pv.init_frac = f
        t = table1_only(pv, ref)
        cc = criterion_c1(t, ref)
        scan[f"{f:.2f}"] = dict(worst_relative_error_finite_times=cc["worst_relative_error_finite_times"], finite_times_within_2pct=cc["finite_times_within_2pct"],
                                indefinite_reproduced=cc["indefinite_reproduced"],
                                table={tag: {n: [v["t5"], v["t90"], v["dose_pct"]] for n, v in t[tag].items()} for tag in t})
    sens["three_population_initial_fraction_scan"] = scan
    pub2 = variant_params(2, "as-published")
    pats_pub = analyse_two_population(pub2, data, ref)
    tp = analyse_trial(pub2, data, ref, pats_pub)
    sens["two_population_as_published"] = {k: {kk: tp[k][kk] for kk in ("n", "events", "median_months", "largest_time_months")}
                                           for k in ("soc_continuous", "adaptive_recorded", "adaptive_ideal_rule")}
    sens["two_population_as_published"]["off_fraction_simulated_mean"] = tp["off_fraction"]["simulated_mean"]
    sens["two_population_as_published"]["c9_rule_not_earlier"] = [tp["c9"]["rule_not_earlier"], tp["c9"]["n"]]
    q1750 = SimpleNamespace(**vars(q)); q1750.horizon2_days = 1750
    t1750 = analyse_trial(q1750, data, ref, analyse_two_population(q1750, data, ref))
    sens["two_population_as_coded_horizon_1750_days"] = {k: {kk: t1750[k][kk] for kk in ("n", "events", "median_months")}
                                                         for k in ("soc_continuous", "adaptive_ideal_rule")}
    fit0 = data[FIT_ORDER[0]]
    regions = region_report(p3, q, q.beta if q.beta is not None else fit0["beta"], q.alpha_RS if q.alpha_RS is not None else fit0["alpha_RS"])

    # ---------------- criteria, exactly as pre-registered ----------------
    C = {}
    C["C1"] = dict(c1, interpretation="I3")
    oc = ref["model_2017"]["orderings"]
    C["C2"] = dict(interpretation="I3", outcome="pass" if three["n_orderings"] == oc["value"] and three["class_counts"] == oc["classes"] else "fail",
                   simulated=dict(orderings=three["n_orderings"], classes=three["class_counts"]), reference=dict(orderings=oc["value"], classes=oc["classes"]),
                   descriptive_other_threshold=three["class_counts_if_any_Tminus_above_floor_counts_as_low"])
    C["C3"] = dict(interpretation="I3", outcome="pass" if three["responder_violations"] == 0 and three["responders"] > 0 else "fail",
                   responders=three["responders"], matrices=three["n_orderings"], violations=three["responder_violations"])
    a, b, c = lean["a_suppression"], lean["b_comparison"], lean["c_broken"]
    part_a = a["not_decreasing"] == 0 and a["worst_relative_exact"] <= 1e-12
    part_b = b["worst_S"] <= 1e-9 and b["worst_R"] <= 1e-9 and b["earlier_crossings"] == 0 and b["sampled_inside_region"] == b["sets"]
    part_c = c["reported"] and not c["inside_region"]
    part_d = None if lean_status is None else lean_status["status"] == "candidate"
    C["C4"] = dict(interpretation="I1, I2", parts=dict(a=part_a, b=part_b, c=part_c, d=part_d),
                   outcome="pass" if (part_a and part_b and part_c and part_d) else ("not-evaluated (d: no propose.mjs output given)" if part_d is None and part_a and part_b and part_c else "fail"),
                   a=a, b=b, c=c, d=lean_status, extra_random_schedules=lean["b_random_schedules"])
    soc, adr = trial["soc_continuous"], trial["adaptive_recorded"]
    ref_ratio = ref["clinical_2022"]["ttp_ratio"]["value"]
    if soc["median_days"] is None or adr["median_days"] is None:
        bound = None
        if soc["median_days"] is not None:
            bound = adr["largest_time_days"] / soc["median_days"]
        C["C5"] = dict(interpretation="I4", outcome="inconclusive", reason="a Kaplan-Meier median is not reached",
                       adaptive_median_months=adr["median_months"], soc_median_months=soc["median_months"],
                       ratio_bound_from_largest_adaptive_time=bound, reference=ref_ratio, band=[1.56, 3.51])
    else:
        ratio = adr["median_days"] / soc["median_days"]
        C["C5"] = dict(interpretation="I4", outcome="pass" if 1.56 <= ratio <= 3.51 else "fail", simulated=ratio, reference=ref_ratio,
                       residual=ratio - ref_ratio, band=[1.56, 3.51], wrong_direction=bool(ratio <= 1))
    def band(v, lo, hi):
        return "inconclusive" if v is None else ("pass" if lo <= v <= hi else "fail")
    o_soc, o_ad = band(soc["median_months"], 10.7, 17.9), band(adr["median_months"], 25.1, 41.9)
    C["C6"] = dict(interpretation="I4", outcome="pass" if (o_soc, o_ad) == ("pass", "pass") else "inconclusive" if "inconclusive" in (o_soc, o_ad) and "fail" not in (o_soc, o_ad) else "fail",
                   soc=dict(outcome=o_soc, simulated_months=soc["median_months"], reference=14.3, band=[10.7, 17.9], events=soc["events"], n=soc["n"]),
                   adaptive=dict(outcome=o_ad, simulated_months=adr["median_months"], reference=33.5, band=[25.1, 41.9], events=adr["events"], n=adr["n"],
                                 largest_time_months=adr["largest_time_months"]))
    off = trial["off_fraction"]
    C["C7"] = dict(interpretation="I4", outcome="pass" if 0.36 <= off["simulated_mean"] <= 0.64 else "fail", simulated_mean=off["simulated_mean"],
                   n=off["simulated_n"], band=[0.36, 0.64], reference_A=0.46, reference_B=0.54,
                   measured_from_deposited_record_mean_of_patients=off["measured_mean_of_patients"], measured_pooled_days=off["measured_pooled"],
                   measured_nearer_to="0.46 (lines 19, 75)" if abs(off["measured_mean_of_patients"] - 0.46) < abs(off["measured_mean_of_patients"] - 0.54) else "0.54 (line 102)",
                   three_population_rule_off_fraction=[1 - three["table1"][t]["Adaptive"]["dose_pct"] / 100 for t in ("patient1", "patient2")])
    cy = trial["cycles"]
    n_eval = len(ADAPTIVE)
    if cy["measured_median"] in (None, 0):
        part1 = "inconclusive"
    else:
        part1 = "pass" if 0.5 <= cy["simulated_median"] / cy["measured_median"] <= 2 else "fail"
    part2 = "inconclusive" if cy["simulated_cycle_length_median_days"] is None else ("pass" if cy["simulated_cycle_length_median_days"] >= 91 else "fail")
    C["C8"] = dict(interpretation="I4", outcome="pass" if (part1, part2) == ("pass", "pass") else "inconclusive" if n_eval < 5 else "fail" if "fail" in (part1, part2) else "inconclusive",
                   count_part=part1, length_part=part2, **cy)
    C["C9"] = dict(interpretation="I3, I4", outcome="pass" if trial["c9"]["rule_not_earlier"] == trial["c9"]["n"] else "fail", **trial["c9"])
    C["C10"] = dict(interpretation="I3", outcome="inconclusive" if c10["evaluable"] < 5 else ("pass" if c10["both_hold"] > c10["evaluable"] / 2 else "fail"),
                    **{k: v for k, v in c10.items() if k != "per_patient"})
    rho = trial["c11"]["spearman"]
    C["C11"] = dict(interpretation="I4 (in-sample)", outcome="inconclusive" if trial["c11"]["n"] < 8 or rho is None or 0 < rho < 0.5 else ("pass" if rho >= 0.5 else "fail"),
                    spearman=rho, n=trial["c11"]["n"])
    C["C12"] = dict(interpretation="I5 (descriptive)", outcome="descriptive", **recount)

    # ---------------- status, by the pre-registered rule ----------------
    i12 = "proved" if C["C4"]["outcome"] == "pass" else "stated and numerically tested, not proved" if part_a and part_b and part_c else "failed"
    i3 = "supported" if all(C[k]["outcome"] == "pass" for k in ("C1", "C2", "C3")) else "refuted" if "fail" in (C["C1"]["outcome"], C["C3"]["outcome"]) else "mixed"
    four = [C[k]["outcome"] for k in ("C5", "C6", "C7", "C8")]
    i4 = "supported" if all(o == "pass" for o in four) else "refuted" if sum(1 for o in four if o == "fail") >= 3 else "mixed"
    if i3 == "refuted":
        status = "refuted"
    elif i3 == "supported" and i12 == "proved":
        status = i4
    else:
        status = "mixed"
    scored = [k for k in C if C[k]["outcome"] in ("pass", "fail", "mixed", "inconclusive")]
    result = dict(
        model=SLUG, status=status, non_default_parameters=overridden,
        per_interpretation={"I1-suppression-rule": i12, "I2-comparison-in-a-two-population-reduction": i12,
                            "I3-model-consequence-in-the-published-model": i3, "I4-model-reproduces-the-trial-numbers": i4,
                            "I5-the-trial-patients-did-better": "measured by the trial, not tested by this model",
                            "I6-they-did-better-because-of-competitive-suppression": "not established"},
        criteria=C,
        pass_rate=dict(passed=sum(1 for k in scored if C[k]["outcome"] == "pass"), failed=sum(1 for k in scored if C[k]["outcome"] == "fail"),
                       mixed=sum(1 for k in scored if C[k]["outcome"] == "mixed"), inconclusive=sum(1 for k in scored if C[k]["outcome"] == "inconclusive"),
                       scored=len(scored), descriptive=["C12"]),
        three_population=dict(n_orderings=three["n_orderings"], class_counts=three["class_counts"], responders=three["responders"],
                              responder_violations=three["responder_violations"], table1=three["table1"], matrices=three["matrices"]),
        two_population={k: trial[k] for k in trial},
        c10_per_patient=c10["per_patient"],
        sensitivity=sens, hypothesis_region=regions,
        parameters=dict(three_population=vars(p3), two_population=vars(q), lean_tests=dict(n_random=args.n_random, n_steps_random=args.n_steps_random)),
        provenance=dict(script="models/2017-zhang-adaptive-abiraterone.py", script_sha256=sha256_bytes(Path(__file__).read_bytes()),
                        morpholib_commit=git_commit(), command_line=" ".join(["python"] + sys.argv), seed=args.seed,
                        reference_sha256=EXPECTED_SHA256["reference.json"], numpy=np.__version__, python=sys.version.split()[0]),
    )
    if not args.no_write:
        out_dir = Path(args.out_dir) if args.out_dir else DATA
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
        write_metrics(out_dir / "metrics.csv", C, trial, three)
        if not args.no_figure:
            make_figure(Path(args.figure) if args.figure else FIGURE, three_runs, three, pats, trial, ref, data, q)
    print_summary(result)
    return result


def write_metrics(path, C, trial, three):
    rows = []
    add = lambda crit, quantity, reference, simulated, residual, unit, outcome: rows.append(
        [crit, quantity, fmt(reference), fmt(simulated), fmt(residual), unit, outcome])
    for r in C["C1"]["rows"]:
        add("C1", r["quantity"], r["reference"], r["simulated"], r.get("residual"), "steps or %", "pass" if r["ok"] else "outside the pass band")
    add("C1", "overall", "", "", "", "", C["C1"]["outcome"])
    add("C2", "orderings satisfying the six inequalities", 22, three["n_orderings"], three["n_orderings"] - 22, "count", C["C2"]["outcome"])
    for k, refv in (("no_Tminus", 12), ("low_Tminus", 4), ("Tminus_at_least_20pct", 6)):
        add("C2", f"class {k}", refv, three["class_counts"][k], three["class_counts"][k] - refv, "count", C["C2"]["outcome"])
    add("C3", "responder matrices with t5 or t90 earlier under the rule", 0, C["C3"]["violations"], C["C3"]["violations"], f"count of {C['C3']['responders']} responders", C["C3"]["outcome"])
    add("C4a", "T- per-capita growth: relative deviation from -r3 a/K3 per added cell (exact arithmetic)", 0, C["C4"]["a"]["worst_relative_exact"], C["C4"]["a"]["worst_relative_exact"], f"relative, {C['C4']['a']['states']} states", "pass" if C["C4"]["parts"]["a"] else "fail")
    add("C4a", "the same in float64 (round-off)", 0, C["C4"]["a"]["worst_relative_float64"], C["C4"]["a"]["worst_relative_float64"], "relative", "reported")
    add("C4b", "largest violation of R(rule) <= R(continuous)", 0, C["C4"]["b"]["worst_R"], C["C4"]["b"]["worst_R"], f"relative to KR, {C['C4']['b']['sets']} sets", "pass" if C["C4"]["parts"]["b"] else "fail")
    add("C4b", "largest violation of S(rule) >= S(continuous)", 0, C["C4"]["b"]["worst_S"], C["C4"]["b"]["worst_S"], "relative to Koff", "pass" if C["C4"]["parts"]["b"] else "fail")
    add("C4b", "threshold crossings earlier under the rule", 0, C["C4"]["b"]["earlier_crossings"], C["C4"]["b"]["earlier_crossings"], "count", "pass" if C["C4"]["parts"]["b"] else "fail")
    add("C4c", "broken variant (b < 0): violation of R(rule) <= R(continuous)", "> 1e-9", C["C4"]["c"]["violation_R"], "", "relative to KR", "pass" if C["C4"]["parts"]["c"] else "fail")
    add("C4d", "propose.mjs status", "candidate", (C["C4"]["d"] or {}).get("status"), "", "", "not evaluated" if C["C4"]["parts"]["d"] is None else "pass" if C["C4"]["parts"]["d"] else "fail")
    add("C5", "ratio of median TTP, adaptive (recorded schedule) / continuous", C["C5"]["reference"], C["C5"].get("simulated"), C["C5"].get("residual"), "ratio", C["C5"]["outcome"])
    add("C6", "median TTP, continuous cohort under continuous dosing", 14.3, C["C6"]["soc"]["simulated_months"], None if C["C6"]["soc"]["simulated_months"] is None else C["C6"]["soc"]["simulated_months"] - 14.3, "months", C["C6"]["soc"]["outcome"])
    add("C6", "median TTP, adaptive cohort under its recorded schedule", 33.5, C["C6"]["adaptive"]["simulated_months"], None if C["C6"]["adaptive"]["simulated_months"] is None else C["C6"]["adaptive"]["simulated_months"] - 33.5, "months", C["C6"]["adaptive"]["outcome"])
    add("C7", "mean fraction of time off drug, ideal rule, against text value A", 0.46, C["C7"]["simulated_mean"], C["C7"]["simulated_mean"] - 0.46, "fraction", C["C7"]["outcome"])
    add("C7", "the same against text value B", 0.54, C["C7"]["simulated_mean"], C["C7"]["simulated_mean"] - 0.54, "fraction", C["C7"]["outcome"])
    add("C7", "measured from the deposited record (mean of patients) against text value A", 0.46, C["C7"]["measured_from_deposited_record_mean_of_patients"], C["C7"]["measured_from_deposited_record_mean_of_patients"] - 0.46, "fraction (measured, not simulated)", "descriptive")
    add("C7", "measured from the deposited record (mean of patients) against text value B", 0.54, C["C7"]["measured_from_deposited_record_mean_of_patients"], C["C7"]["measured_from_deposited_record_mean_of_patients"] - 0.54, "fraction (measured, not simulated)", "descriptive")
    add("C8", "median cycles per adaptive patient (reference = counted in the deposited record)", C["C8"]["measured_median"], C["C8"]["simulated_median"], None if C["C8"]["measured_median"] is None else C["C8"]["simulated_median"] - C["C8"]["measured_median"], "cycles", C["C8"]["count_part"])
    add("C8", "median simulated cycle length, resumption to resumption (reference = lower end of the reported range)", 91, C["C8"]["simulated_cycle_length_median_days"], None if C["C8"]["simulated_cycle_length_median_days"] is None else C["C8"]["simulated_cycle_length_median_days"] - 91, "days", C["C8"]["length_part"])
    add("C9", "fitted patients with TTP under the ideal rule no earlier than under continuous dosing", C["C9"]["n"], C["C9"]["rule_not_earlier"], C["C9"]["rule_not_earlier"] - C["C9"]["n"], "patients", C["C9"]["outcome"])
    add("C10", "patients for whom R falls over four ideal cycles at alpha_RS = 6 and rises at 2", f"> {C['C10']['evaluable'] / 2:g}", C["C10"]["both_hold"], "", f"of {C['C10']['evaluable']} evaluable", C["C10"]["outcome"])
    add("C11", "Spearman rho, model TTP (continuous) against clinical TTP, continuous cohort", ">= 0.5", C["C11"]["spearman"], "", f"n = {C['C11']['n']}", C["C11"]["outcome"])
    for cohort in ("adaptive", "control"):
        r = C["C12"][cohort]
        add("C12", f"recount of the median clinical TTP, {cohort} (measured; nearest of plain and Kaplan-Meier medians)", r["reported_median_months"], r["nearest_recount"], r["nearest_recount"] - r["reported_median_months"], "months (not a model output)", r["verdict"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "quantity", "reference", "simulated", "residual", "unit", "outcome"])
        w.writerows(rows)


def print_summary(result):
    C = result["criteria"]
    print(f"\nmodel {SLUG}: status {result['status']}")
    for k, v in result["per_interpretation"].items():
        print(f"  {k}: {v}")
    for k in C:
        print(f"  {k}: {C[k]['outcome']}")
    pr = result["pass_rate"]
    print(f"  criteria passed {pr['passed']}/{pr['scored']}, failed {pr['failed']}/{pr['scored']}, mixed {pr['mixed']}/{pr['scored']}, "
          f"inconclusive {pr['inconclusive']}/{pr['scored']}; C12 is descriptive")
    if result["non_default_parameters"]:
        print("  NOTE: non-default parameters " + ", ".join(result["non_default_parameters"]) + ": these are not the pre-registered criteria")
    print("  Not established: that competitive suppression is why the trial's patients did better (non-randomized comparison).")


# ----------------------------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------------------------
def self_test(args):
    n_ok = [0]
    def check(cond, what):
        if not cond:
            print(f"SELF-TEST FAILED: {what}")
            sys.exit(1)
        n_ok[0] += 1
    p3 = variant_params(3, "as-coded")
    q = variant_params(2, "as-coded"); q.alpha_RS = 6.0; q.beta = 8.0

    # 1. vendored files: checksums verified; a changed file is refused
    for name in EXPECTED_SHA256:
        check(check_sha(name, (DATA / name).read_bytes()) == EXPECTED_SHA256[name], f"checksum {name}")
    try:
        check_sha("reference.json", (DATA / "reference.json").read_bytes() + b" ")
        check(False, "a changed reference.json must be refused")
    except ValueError:
        check(True, "")
    ref = load_reference()

    # 2. reference.json agrees with a fresh parse of the vendored XML
    t1 = xml_table("sources/PMC5703947.xml", "Tab1")
    check(t1[2][1:3] == ["3950", "4621"] and ref["model_2017"]["table1"]["value"]["patient1"]["MTD"]["t5"] == 3950, "Table 1 parse")
    a4 = xml_table("sources/PMC9239688.xml", "app2table4")
    check(len(a4) - 1 == len(ref["model_2022"]["appendix2_table4"]["value"]) == 31, "Appendix 2-table 4 has 31 patients")
    check(all(abs(float(r[4]) - ref["model_2022"]["appendix2_table4"]["value"][r[0]]["ttp_months"]) < 1e-12 for r in a4[1:]), "Appendix 2-table 4 values")

    # 3. the six inequalities give 22 orderings, among them both Table 3 matrices
    mats = enumerate_matrices(p3.coeff_values)
    check(len(mats) == 22, "22 orderings")
    P1, P2 = ref["model_2017"]["table3_patient1"]["value"], ref["model_2017"]["table3_patient2"]["value"]
    check(P1 in mats and P2 in mats, "Table 3 matrices satisfy the inequalities")

    # 4. untreated equilibrium: a fixed point of Eq. 1; PSA = 2 x total (fixed point of Eq. 2);
    #    patient #1 has no T- before treatment (Table 1 footnote), patient #2 has some
    e1, e2 = equilibrium3([P1, P2], p3)
    for A, e in ((P1, e1), (P2, e2)):
        d = rhs3(e, A, False, [1.0, 1.0, 1.0], p3)
        check(all(abs(d[i]) <= 1e-6 * max(e[i], 1.0) for i in range(3)), "equilibrium is a fixed point")
        check(abs(e[3] - 2 * (e[0] + e[1] + e[2])) <= 1e-6 * e[3], "PSA = 2 x total at equilibrium")
    check(e1[2] == p3.floor and e2[2] > 1.0, "T- absent in patient #1, present in patient #2")

    # 5. limits with a known answer: one population alone is logistic
    S, R = 50.0, 0.0
    exact = lambda t, s0, rate, K: K / (1 + (K - s0) / s0 * math.exp(-rate * t))
    for day in range(300):
        S, R = day_step2(S, R, 0, q)
    check(R == 0.0, "no resistant cells: none appear")
    check(abs(S - exact(300 / 6, 50.0, q.beta * q.rS, q.k)) <= 1e-6 * S, "RK4 against the logistic solution, drug off")
    S = 5000.0
    for day in range(4000):
        S, R = day_step2(S, 0.0, 1, q)
    check(abs(S - q.k_on) <= 1e-6 * q.k_on, "sensitive cells alone settle at the on-drug capacity")
    Rr = 10.0
    for day in range(20000):
        _, Rr = day_step2(0.0, Rr, 1, q)
    check(abs(Rr - q.k) <= 1e-6 * q.k, "resistant cells alone settle at K whatever the drug")
    y = step3([1000.0, 2000.0, 0.0, 0.0], P1, False, [0.01, 0.01, 0.01], p3, None)
    check(y[2] == 0.0, "three-population model: no T- cells, none appear (without the floor)")
    psa = 0.0
    for _ in range(200):
        psa = psa + 300.0 - p3.psa_decay * psa
    check(abs(psa - 600.0) < 1e-9, "PSA settles at total / decay")

    # 6. statistics helpers on hand examples
    check(km_median([1, 2, 3, 4], [True] * 4) == 2, "KM median, no censoring")
    check(km_median([1, 2, 3, 4], [True, False, True, True]) == 3, "KM median with a censored time")
    check(km_median([1, 2, 3], [False, False, False]) is None, "KM median not reached")
    check(abs(spearman([1, 2, 3, 4], [10, 20, 30, 50]) - 1) < 1e-12 and abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12, "Spearman")
    check(expand_schedule([0, 2.5, 5], [0, 1, 1]) == [0, 0, 1, 1, 1], "schedule expansion")
    check(on_switches([1, 1, 0, 0, 1, 0, 1], 0, 7) == [0, 4, 6], "on-switches")

    # 7. the rule cycles and continuous dosing does not; TTP under the rule is no earlier (one synthetic start)
    rule = simulate2(5000.0, 50.0, "rule", q, 0, 3000)
    cont = simulate2(5000.0, 50.0, "continuous", q, 0, 3000)
    check(len(on_switches(rule["u"], 0, 3000)) >= 2 and len(on_switches(cont["u"], 0, 3000)) == 1, "rule cycles, continuous does not")
    check(ttp_base(rule, 3000)[0] >= ttp_base(cont, 3000)[0], "synthetic start: rule no earlier than continuous")
    check(ttp_base(cont, 3000)[1], "synthetic start: continuous dosing progresses within the horizon")

    # 8. Lean-pinned rules on this program's own output
    r1 = simulate3(P1, "rule", p3, e1)
    s = suppression_exact(r1["sol"][1::100], r1["r"][2], p3.k3, P1[2][0], P1[2][1])
    check(s["states"] == 100 and s["worst_relative_exact"] == 0.0 and s["not_decreasing"] == 0, "[LEAN] threePop_suppression, exact")
    grid = [0.0, 10.0, 500.0, 5000.0, 10000.0]
    check(all(growth_resistant(q, s2, r) < growth_resistant(q, s1, r) for r in grid for s1, s2 in zip(grid, grid[1:])), "[LEAN] part 1: growthR strictly decreasing in S")
    lt = lean_tests(args, None, quick=True)
    b = lt["b_comparison"]
    check(b["sampled_inside_region"] == b["sets"] == 200, "sampled parameter sets are inside the hypothesis region")
    check(b["worst_S"] <= 1e-9 and b["worst_R"] <= 1e-9, "[LEAN] part 2: S(rule) >= S(continuous), R(rule) <= R(continuous)")
    check(b["earlier_crossings"] == 0, "[LEAN] parts 3-4: no threshold crossed earlier under the rule")
    check(b["worst_box"] <= 1e-9, "[LEAN] step_inBox: trajectories stay in the box")
    check(b["sets_with_holiday"] >= 100, "the rule takes holidays in at least half of the sampled sets (the comparison is not empty)")
    rs = lt["b_random_schedules"]
    check(rs["worst_S"] <= 1e-9 and rs["worst_R"] <= 1e-9 and rs["earlier_crossings"] == 0 and rs["sets_with_holiday"] >= 150, "[LEAN] parts 2-4 under arbitrary schedules")
    check(lt["witness_inside_region"], "the Lean witness (2017 TP/T- pair as coded) is inside the region")
    reg = region_report(p3, q, 8.0, 6.0)
    check(not reg["2017 TP/T- pair, patient1, as-published"]["inside"], "the as-published scale is outside the region")

    # 9. a broken variant must fail: sensitive cells helping resistant cells violates the comparison
    c = lt["c_broken"]
    check(not c["inside_region"] and c["violation_R"] > 1e-3 and c["reported"], "broken variant (b < 0) is caught")

    # 10. determinism: same seed, same numbers; another seed, another sample
    lt2 = lean_tests(args, None, quick=True)
    check(json.dumps(lt, sort_keys=True) == json.dumps(lt2, sort_keys=True), "same seed gives the same result")
    a2 = argparse.Namespace(**vars(args)); a2.seed = args.seed + 1
    check(json.dumps(lean_tests(a2, None, quick=True)["b_comparison"], sort_keys=True) != json.dumps(lt["b_comparison"], sort_keys=True), "another seed gives another sample")
    digest = sha256_bytes(json.dumps([r1["t5"], r1["t90"], r1["dose_pct"], lt], sort_keys=True).encode())[:16]
    print(f"SELF-TEST PASSED: {n_ok[0]}/{n_ok[0]} assertions, seed {args.seed}, digest {digest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="run the deterministic assertions and exit")
    ap.add_argument("--variant3", choices=list(VARIANTS3), default="as-coded", help="settings of the three-population model")
    ap.add_argument("--variant2", choices=list(VARIANTS2), default="as-coded", help="settings of the two-population model")
    g = ap.add_argument_group("three-population model (default None = the variant's value)")
    g.add_argument("--r3pop", type=float, nargs=3, metavar=("R1", "R2", "R3"), help="growth rates of T+, TP, T- per day before scaling")
    g.add_argument("--scale", type=float, help="factor applied to the growth rates")
    g.add_argument("--init-frac", dest="init_frac", type=float, help="initial size as a fraction of the untreated equilibrium")
    g.add_argument("--zenith-frac", dest="zenith_frac", type=float, help="PSA at which treatment starts, as a fraction of the equilibrium PSA")
    g.add_argument("--nadir-ratio", dest="nadir_ratio", type=float, help="the rule stops the drug below this fraction of the starting PSA")
    g.add_argument("--k2-off", dest="k2_off", type=float, help="TP carrying capacity without drug")
    g.add_argument("--k2-on", dest="k2_on", type=float, help="TP carrying capacity with drug")
    g.add_argument("--k3", type=float, help="T- carrying capacity")
    g.add_argument("--k1-off-factor", dest="k1_off_factor", type=float, help="T+ cells supported per TP cell without drug")
    g.add_argument("--k1-on-factor", dest="k1_on_factor", type=float, help="T+ cells supported per TP cell with drug")
    g.add_argument("--psa-decay", dest="psa_decay", type=float, help="fraction of PSA lost per unit time")
    g.add_argument("--floor", type=float, help="populations below this are reset to it")
    g.add_argument("--horizon3", type=int, help="steps simulated")
    g.add_argument("--ess-steps", dest="ess_steps", type=int, help="steps used to reach the untreated equilibrium")
    g.add_argument("--substeps3", type=int, help="explicit steps per unit time")
    g.add_argument("--coeff-values", dest="coeff_values", type=float, nargs=6, help="the six off-diagonal competition values")
    g.add_argument("--metro-induction", dest="metro_induction", type=int)
    g.add_argument("--metro-offset", dest="metro_offset", type=int)
    g.add_argument("--metro-period", dest="metro_period", type=int)
    g.add_argument("--metro-on", dest="metro_on", type=int)
    g.add_argument("--metro-cycles", dest="metro_cycles", type=int)
    g = ap.add_argument_group("two-population model (default None = the variant's value or the deposited fit)")
    g.add_argument("--rS", type=float, help="growth rate of sensitive cells per day")
    g.add_argument("--rR", type=float, help="growth rate of resistant cells per day")
    g.add_argument("--alpha-SR", dest="alpha_SR", type=float, help="effect of resistant on sensitive cells")
    g.add_argument("--alpha-RS", dest="alpha_RS", type=float, help="effect of sensitive on resistant cells (default: deposited fit)")
    g.add_argument("--beta", type=float, help="scale factor of the growth rates (default: deposited fit)")
    g.add_argument("--k", type=float, help="carrying capacity")
    g.add_argument("--k-on", dest="k_on", type=float, help="carrying capacity of sensitive cells on drug")
    g.add_argument("--rk-h", dest="rk_h", type=float, help="Runge-Kutta step")
    g.add_argument("--rk-steps-per-day", dest="rk_steps_per_day", type=int, help="Runge-Kutta steps per day index")
    g.add_argument("--stop-frac", dest="stop_frac", type=float, help="the rule stops the drug below this fraction of the baseline total")
    g.add_argument("--horizon2-days", dest="horizon2_days", type=int, help="days simulated after first abiraterone")
    g.add_argument("--days-per-month", dest="days_per_month", type=float)
    g = ap.add_argument_group("tests of the Lean-pinned rules")
    g.add_argument("--n-random", dest="n_random", type=int, default=LEANTEST["n_random"], help="random parameter sets inside the hypothesis region")
    g.add_argument("--n-steps-random", dest="n_steps_random", type=int, default=LEANTEST["n_steps_random"], help="steps per random set")
    g.add_argument("--seed", type=int, default=LEANTEST["seed"], help="seed of the random parameter sets (the models themselves are deterministic)")
    g.add_argument("--lean-dry-run", dest="lean_dry_run", help="JSON printed by `node lean/registry/propose.mjs ... ` (dry run) for criterion C4(d)")
    g = ap.add_argument_group("output")
    g.add_argument("--out-dir", dest="out_dir", help=f"where run.json and metrics.csv go (default {DATA})")
    g.add_argument("--figure", help=f"figure path (default {FIGURE})")
    g.add_argument("--no-figure", dest="no_figure", action="store_true")
    g.add_argument("--no-write", dest="no_write", action="store_true", help="compute and print, write nothing")
    args = ap.parse_args()
    if args.self_test:
        self_test(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
