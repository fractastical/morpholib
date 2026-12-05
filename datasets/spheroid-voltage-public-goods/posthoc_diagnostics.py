"""Post hoc diagnostics for the model spheroid-voltage-public-goods.

NOT pre-registered. Written after the pre-registered run (13 of 17 criteria passed) to say, as
prereg.json asks for a failed G criterion, whether the failure is an implementation defect or an
effect of finite size or of the update rule, and to explain the tie behind the failed S3. Nothing
here changes a criterion or its outcome. Every number is simulated by the model script's own
functions, loaded unchanged from the MorphoLib clone.

Run:  <venv python> datasets/spheroid-voltage-public-goods/posthoc_diagnostics.py   (writes posthoc_diagnostics.json beside it;
about 28 minutes on a loaded machine). It was run once, as scratch/posthoc.py in the Delphi model folder, against the script
as it stood after its first complete run; the functions it calls were not changed afterwards.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

M = Path("/Users/jdietz/Documents/GitHub/dev/_cancer-refs/morpholib")
spec = importlib.util.spec_from_file_location("vpg", M / "models" / "2026-spheroid-voltage-public-goods.py")
vpg = importlib.util.module_from_spec(spec)
sys.modules["vpg"] = vpg
spec.loader.exec_module(vpg)

p = dict(vpg.DEFAULTS)
out: dict = dict(
    note="Post hoc, NOT pre-registered. Diagnostics for the failed criteria G1 and S3 and a recount for G4. "
         "All numbers simulated with the functions of models/2026-spheroid-voltage-public-goods.py.",
    seed=p["seed"],
)
t0 = time.time()

# ---- D1: G1 at the lowest ratio. Is the excess over the law a finite-population effect? -------
n = p["wm_group"]
brow = vpg.benefit_row(n, p["h"], p["s"], "sigmoid")
ratio = float(vpg.h_cost_ratio(np.array([p["v_low_mv"]]), p["c0"], p["hcost_fold"], p["hcost_sigma"],
                               p["v_low_mv"], p["v_high_mv"])[0])
law = vpg.stable_share_law(ratio, n, brow)["x_stable"]
d1: dict = dict(ratio=ratio, law_stable_share=law, group=n, generations=p["wm_generations"], window=p["wm_window"],
                populations=[])
# (a) the pre-registered population, the same seeds as the run: share before absorption
rows = []
for r in range(p["wm_runs"]):
    rng = np.random.default_rng([p["seed"], 100 + 0, r])
    res = vpg.run_well_mixed(p["n_cells"], n, brow, ratio, p["x0"], p["wm_generations"], p["f0"], rng)
    end = res["absorbed_at"] if res["absorbed_at"] is not None else p["wm_generations"]
    pre = res["share"][100:end] if end > 100 else np.array([])
    rows.append(dict(run=r, absorbed_at=res["absorbed_at"], final_share=float(res["share"][-1]),
                     window_share=float(res["share"][-p["wm_window"]:].mean()),
                     mean_share_generation_100_to_absorption=float(pre.mean()) if len(pre) else None,
                     generations_in_that_mean=int(len(pre))))
d1["population_859_same_seeds_as_the_run"] = rows
# (b) larger populations, new seeds
for factor, runs in ((10, 10), (100, 3)):
    pop = p["n_cells"] * factor
    vals, absorbed = [], []
    for r in range(runs):
        rng = np.random.default_rng([p["seed"], 900 + factor, r])
        res = vpg.run_well_mixed(pop, n, brow, ratio, p["x0"], p["wm_generations"], p["f0"], rng)
        vals.append(float(res["share"][-p["wm_window"]:].mean()))
        absorbed.append(res["absorbed_at"])
    vals_a = np.array(vals)
    d1["populations"].append(dict(population=pop, runs=runs, share=float(vals_a.mean()),
                                  se=float(vals_a.std(ddof=1) / np.sqrt(runs)), per_run=vals, absorbed=absorbed,
                                  residual_against_law=float(vals_a.mean() - law),
                                  finite_population_root=vpg.stable_share_finite(ratio, n, brow, pop)))
out["D1_G1_lowest_ratio"] = d1
print(f"D1 done ({time.time() - t0:.0f} s)", flush=True)

# ---- D2: S3. Are the volunteer trajectories identical for every range d >= 2? ------------------
tissue = vpg.build_tissue(p)
short = dict(p, generations=60, window=10)          # every run at d >= 2 absorbed by generation 36
cost = np.full(tissue["n"], p["c_volunteer"])
d2: dict = dict(generations=60, cost=p["c_volunteer"], seeds=[p["seed"] + 1 + r for r in range(p["runs"])], ranges={})
traj: dict[int, list] = {}
for d in (1, 2, 3, 5, tissue["diameter"]):
    jobs = vpg.make_jobs(tissue, short, f"volunteer:d={d}", "volunteer", d, cost)
    res = [vpg._spatial_job(j) for j in jobs]
    traj[d] = [r["trajectory"] for r in res]
    d2["ranges"][str(d)] = dict(mean_group=res[0]["mean_group"], absorbed_at=[r["absorbed_at"] for r in res],
                                final_share=[r["final_share"] for r in res])
d2["trajectory_identical_to_d2"] = {str(d): bool(traj[d] == traj[2]) for d in traj if d != 2}
d2["per_generation_points_compared_per_run"] = len(traj[2][0])
d2["reason"] = ("Volunteer benefit (1 if the group holds at least one producer). When a cell dies, a non-producer "
                "neighbour N and a producer neighbour P of it are at most two edges apart, so for d >= 2 N's group "
                "holds P and N's payoff is 1, while P's payoff is 1 - c. If the dying cell has no producer neighbour "
                "the replacement is a non-producer whatever the payoffs. So for every d >= 2 the chance that a "
                "producer fills the site is (1 - c) #P / ((1 - c) #P + #N): the producer dynamics do not depend on d, "
                "and with the same random numbers the trajectories coincide. Stated here and checked pathwise; not "
                "proved in Lean.")
out["D2_S3_range_tie"] = d2
print(f"D2 done ({time.time() - t0:.0f} s)", flush=True)

# ---- D3: G4. How many of the 100 random configurations were non-degenerate (actually evaluated)? --
rng = np.random.default_rng([p["seed"], 300])
evaluated = 0
for _ in range(100):
    s = (rng.random(tissue["n"]) < rng.random()).astype(np.int8)
    if s.sum() not in (0, tissue["n"]):
        evaluated += 1
out["D3_G4_configurations"] = dict(drawn=100, evaluated=evaluated,
                                   note="the script skips a configuration with no producer or no non-producer")

out["seconds"] = round(time.time() - t0, 1)
target = M / "datasets" / "spheroid-voltage-public-goods" / "posthoc_diagnostics.json"
target.write_text(json.dumps(out, indent=2) + "\n")
print("written", target)
