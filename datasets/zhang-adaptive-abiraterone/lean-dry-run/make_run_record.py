#!/usr/bin/env python3
"""Write the run record morphoeval/runs/2026-12-05-zhang-adaptive-abiraterone-loop.md in MorphoLib.

Every number in the record is read from result.json, run.json, SOURCES.json or the dry-run output; the
prose is the builder's.

    python scratch/make_run_record.py --morpholib /path/to/morpholib --self-test-line '<last line>' \
        --self-test-seconds 6.7 --run-seconds 30.7
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
SLUG = "zhang-adaptive-abiraterone"


def f(x, n=3):
    return "not reached" if x is None else f"{x:.{n}g}" if isinstance(x, float) else str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--morpholib", required=True)
    ap.add_argument("--self-test-line", required=True)
    ap.add_argument("--self-test-seconds", required=True)
    ap.add_argument("--run-seconds", required=True)
    a = ap.parse_args()
    M = Path(a.morpholib)
    res = json.loads((MODEL_DIR / "result.json").read_text())
    prereg = json.loads((MODEL_DIR / "prereg.json").read_text())
    src = json.loads((M / "datasets" / SLUG / "SOURCES.json").read_text())
    searches = (MODEL_DIR.parent.parent / "searches" / f"model-{SLUG}.jsonl").read_text().strip().splitlines()
    first_search, last_search = json.loads(searches[0])["time"], json.loads(searches[-1])["time"]
    C = res["numbers"]["criteria"]
    N = res["numbers"]
    P = res["provenance"]
    L = res["lean"][0]
    pr = N["pass_rate"]
    coh = N["two_population_cohorts"]
    app = N["descriptive_not_registered"]["reproduction_of_appendix2_table4"]
    scan = N["three_population_initial_fraction_scan"]
    sens = N["sensitivity"]
    reg = N["hypothesis_region_of_the_theorem"]
    c1 = C["C1"]
    bad = N["C1_rows_outside_the_pass_band"]
    stored = src.get("stored", src.get("files", []))
    n_stored = len(stored) if isinstance(stored, (list, dict)) else "?"
    n_read = len(src.get("read_not_stored", []))

    def crit(k, text):
        return f"| {k} | {text} | **{C[k]['outcome']}** |"

    lines = []
    w = lines.append
    w(f"# zhang-adaptive-abiraterone: Lotka–Volterra competition model of adaptive abiraterone (steps 1–6 of the loop)")
    w("")
    w("**Date:** 2026-12-05  ")
    w("**Builder:** claude-fable-5-2 (Anthropic), builder only; nothing here is assessed, scored, signed or published  ")
    w(f"**Script:** `{P['script']}` (SHA-256 `{P['script_sha256']}`; untracked file on top of commit `{P['morpholib_commit'][:12]}` of `{P['morpholib_branch']}`)  ")
    w("**Model statement, pre-registration, result:** Delphi worktree, `claim-sources/cancer-cell-cooperation/models/zhang-adaptive-abiraterone/` "
      f"(`model.md`, `prereg.json`, `result.json`); pre-registration commit `{P['preregistration']['commit']}` ({P['preregistration']['committed_at']})  ")
    w(f"**Lean:** `{L['file']}` with `{L['meta']}` (Delphi worktree); law id `{L['law_id']}`, dry run only  ")
    w(f"**Status by the pre-registered rule:** `{res['status']}`. {res['status_reason']}")
    w("")
    w("Four words are kept apart: **measured** (a number in a paper or deposit), **assumed** (a value or definition chosen by the "
      "authors or by the builder), **simulated** (output of this script), **proved** (accepted by Lean under stated hypotheses).")
    w("")
    w("Agreement between this model and the trial cannot establish that the model's mechanism is why the trial's patients did "
      "better: the comparison was not randomized, no resistant population was measured, and the two-population parameters were "
      "fitted to the same patients.")
    w("")
    w("## The twelve steps")
    w("")
    w("| step | what was done | time |")
    w("| --- | --- | --- |")
    w(f"| 1 Scout | {len(prereg['claims'])} claim ids from the `therapy` slice of the cancer and cell-cooperation extraction (listed in `prereg.json`); the later "
      f"slices' notes were checked after the restart and hold nothing this model uses. Every outside request is logged in "
      f"`searches/model-{SLUG}.jsonl` ({len(searches)} requests). | first request {first_search}, last {last_search} |")
    w("| 2 Paper | Equations, tables and parameter values taken from the PMC XML of Zhang et al. 2017 (PMC5703947) and Zhang et al. 2022 "
      "(PMC9239688), both CC BY, and from the authors' programs (2017 repository at commit `c40d71f`, no licence, read only; 2022 deposit "
      "at commit `ffa835c`, MIT code, CC0 data). `model.md` has a table of every place where a paper and its program differ. "
      "Viossat & Noble 2021 and Strobl et al. 2021 were read for the comparison statement and are not stored. | not measured |")
    w(f"| 3 Formal source | `datasets/{SLUG}/`: {n_stored} stored files and {n_read} files read but not stored, each with URL, licence, "
      f"retrieval time, bytes and SHA-256 in `SOURCES.json`. `build_reference.py` parses the stored XML into `reference.json` "
      f"(SHA-256 `{P['reference_sha256'][:16]}…`, embedded in the script, which refuses a changed file). The deposited patient data were "
      f"downloaded after the pre-registration commit. | not measured |")
    w(f"| 4 Pin the rules | New Lean 4 module (no `sorry`; axioms `propext`, `Classical.choice`, `Quot.sound`). `suppression_and_comparison`: "
      f"in the explicit one-step two-population map, inside a stated step-size region, (1) resistant per-capita growth falls strictly as "
      f"the sensitive population rises; (2) under any on/off schedule the resistant population is never above its value under continuous "
      f"dosing; (3), (4) a resistant burden or share is reached no earlier. `threePop_suppression`: the first rule for T− in the "
      f"three-population model. `propose.mjs` without `--write`: status `{L['propose_dry_run']['status']}`, reasons "
      f"`{json.dumps(L['propose_dry_run']['reasons'])}`, {L['propose_dry_run']['mutants_rejected']}/{L['propose_dry_run']['mutants']} "
      f"statement mutants rejected; the {L['extra_statement_mutants']['compiled']} relations it does not reach were flipped by hand, "
      f"{L['extra_statement_mutants']['rejected']}/{L['extra_statement_mutants']['compiled']} rejected. Nothing was written to the registry. "
      f"| dry run checked at {L['propose_dry_run']['checked_at']} |")
    w(f"| 5 Script | One self-contained program: both models, three policies, Kaplan–Meier medians, the Lean-pinned rules tested on its own "
      f"output, every parameter on the command line. `--self-test`: `{a.self_test_line}` | self-test {a.self_test_seconds} s |")
    w(f"| 6 Output and compare | `docs/media/{SLUG}_comparison.png` (six panels), `datasets/{SLUG}/metrics.csv`, `datasets/{SLUG}/run.json`; "
      f"`result.json` in the Delphi worktree. Command: `{P['command_line'].split(' --lean-dry-run')[0]} --lean-dry-run <Delphi>/…/scratch/propose-dry-run.json`, "
      f"seed {P['seed']}. | full run {a.run_seconds} s |")
    for n, name in ((7, "Dual-agent audit"), (8, "Measure"), (9, "Write as claims"), (10, "Sign and publish"), (11, "Public record"), (12, "Remediate")):
        w(f"| {n} {name} | not run: needs two assessors from providers other than the builder's | — |")
    w("")
    w("Wall-clock per step was not measured: the run was interrupted by a machine restart between steps 4 and 5, and the times above "
      "are the timestamps the files carry.")
    w("")
    w("## Pre-registered criteria and outcomes")
    w("")
    w(f"Passed {pr['passed']}, failed {pr['failed']}, mixed {pr['mixed']}, inconclusive {pr['inconclusive']}; C12 is descriptive and not scored.")
    w("")
    w("| criterion | what came out | outcome |")
    w("| --- | --- | --- |")
    w(crit("C1", f"Paper's Table 1 (simulated by the authors) against this program under the settings of the authors' program: "
                 f"{c1['finite_times_within_2pct']}/{c1['finite_times']} finite times within 2%, worst relative error "
                 f"{c1['worst_relative_error_finite_times']:.3f} (fail bound 0.10); both 'Indefinite' entries reproduced; "
                 f"{len(bad)} rows outside the pass band (patient #2's times and the metronomic dose of both patients)"))
    c2 = C["C2"]
    w(crit("C2", f"{c2['simulated']['orderings']} orderings (paper {c2['reference']['orderings']}); classes "
                 f"{'/'.join(str(v) for v in c2['simulated']['classes'].values())} against the paper's "
                 f"{'/'.join(str(v) for v in c2['reference']['classes'].values())}"))
    w(crit("C3", f"{C['C3']['responders']} responder matrices of {C['C3']['matrices']}; {C['C3']['violations']} with takeover earlier under the rule"))
    c4 = C["C4"]
    w(crit("C4", f"(a) {c4['a']['states']} states, exact deviation {c4['a']['worst_relative_exact']}; (b) {c4['b']['sets']} admissible sets, "
                 f"{c4['b']['sets_with_holiday']} with a holiday, largest violation {c4['b']['worst_R']}, {c4['b']['earlier_crossings']} "
                 f"earlier crossings; (c) broken variant violates by {c4['c']['violation_R']:.3f} and is reported; (d) `{c4['d']['status']}`"))
    w(crit("C5", f"ratio of median model times to progression {C['C5']['simulated']:.3f} (reported ratio {C['C5']['reference']}; band {C['C5']['band']})"))
    w(crit("C6", f"continuous cohort {C['C6']['soc']['simulated_months']:.2f} months ({C['C6']['soc']['events']}/{C['C6']['soc']['n']} events; "
                 f"reported {C['C6']['soc']['reference']}); adaptive cohort under its recorded schedule {C['C6']['adaptive']['simulated_months']:.2f} months "
                 f"({C['C6']['adaptive']['events']}/{C['C6']['adaptive']['n']} events; reported {C['C6']['adaptive']['reference']})"))
    c7 = C["C7"]
    w(crit("C7", f"simulated mean fraction of days off drug under the ideal rule {c7['simulated_mean']:.3f} (band {c7['band']}). The 2022 text "
                 f"gives {c7['reference_A']} (lines 19, 75) and {c7['reference_B']} (line 102); neither is chosen. Measured from the deposited "
                 f"treatment record: {c7['measured_from_deposited_record_mean_of_patients']:.3f} (mean of patients), "
                 f"{c7['measured_pooled_days']:.3f} (pooled days), nearer to {c7['measured_nearer_to']}"))
    c8 = C["C8"]
    w(crit("C8", f"median cycles per patient: simulated {f(c8['simulated_median'])}, counted in the deposited record {f(c8['measured_median'])}; "
                 f"median simulated cycle length {f(c8['simulated_cycle_length_median_days'])} days (bound: at least 91)"))
    w(crit("C9", f"{C['C9']['rule_not_earlier']}/{C['C9']['n']} fitted patients progress no earlier under the ideal rule than under continuous dosing"))
    w(crit("C10", f"{C['C10']['both_hold']} of {C['C10']['evaluable']} evaluable patients show the resistant population falling over four cycles at "
                  f"α_RS = 6 and rising at 2"))
    w(crit("C11", f"Spearman ρ = {C['C11']['spearman']:.3f}, n = {C['C11']['n']}, model against clinical time to progression, continuous cohort (in-sample)"))
    c12 = C["C12"]
    w(f"| C12 | recount of the reported medians from the deposit (measured, not a model output): adaptive "
      f"{c12['adaptive']['nearest_recount']} against {c12['adaptive']['reported_median_months']} months: **{c12['adaptive']['verdict']}**; "
      f"control {c12['control']['nearest_recount']} against {c12['control']['reported_median_months']}: **{c12['control']['verdict']}** | descriptive |")
    w("")
    w("Per interpretation: " + "; ".join(f"{k}: {v}" for k, v in res["per_interpretation"].items()) + ".")
    w("")
    w("## Deviations from the pre-registration")
    w("")
    for d in res["deviations"]:
        w(f"- **{d['id']}** ({d['affects']}): {d['what']} *Why:* {d['why']}")
    w("")
    w("## Defects the builder already knows about")
    w("")
    best = min(scan.items(), key=lambda kv: kv[1]["worst_relative_error_finite_times"])
    pub3 = sens["three_population_as_published_one_step_per_unit_time"]["patient1"]["MTD"]
    pub2 = sens["two_population_as_published"]
    met = [r for r in c1["rows"] if "Metronomic dose" in r["quantity"]]
    tm = min(m["tminus_share_pct"] for m in json.loads((M / "datasets" / SLUG / "run.json").read_text())["three_population"]["matrices"]
             if m["equilibrium"][2] > 1e-6)
    defects = [
        f"**The paper's Table 1 is not reproduced** (C1). Patient #1's times agree within 2%; patient #2's time to 5% T− is off by "
        f"{c1['worst_relative_error_finite_times']:.1%}, and the metronomic dose is {met[0]['simulated']:.1f}% and {met[1]['simulated']:.1f}% where the table says {met[0]['reference']}%. A scan of the "
        f"starting fraction (0.25 to 0.50) finds no setting that fits both patients; the smallest worst error is "
        f"{best[1]['worst_relative_error_finite_times']:.1%} at {best[0]}. With the paper's prose settings (growth rates scaled to 10%, "
        f"start at 25%) and one explicit step per unit time the table is not approached at all (patient #1 reaches 5% T− at step "
        f"{pub3['t5']}). Either the table was made with settings that are neither the prose nor the program at commit `c40d71f`, or this "
        f"re-implementation differs from that program in a way the builder did not find. The authors' MATLAB program was read, not "
        f"executed (no MATLAB or Octave here), so this run cannot say which.",
        "**The model time to progression is the builder's definition** (assumed): first day on drug with total burden at or above its value at "
        "first abiraterone and not falling. The 2022 paper gives none. C5, C6, C9 and C11 depend on it.",
        f"**In-sample.** The per-patient values were fitted by the authors to the PSA series the outcomes come from; C5, C6 and C11 "
        f"are not predictions. The deposited fits equal the paper's Appendix 2—table 3 for only "
        f"{app['deposited_fits_equal_to_appendix2_table3']} of {app['deposited_fits_equal_to_appendix2_table3'] + len(app['deposited_fits_differ'])} "
        f"patients; the deposit is used. (This re-implementation reproduces Appendix 2—table 4 for {app['within_1pct']}/{app['patients']} patients, "
        f"so the difference is between the deposit and the paper, not in this program.)",
        f"**The agreement on medians rests on a setting the paper does not state.** Under the program's settings (sensitive capacity on "
        f"drug 500, one Runge–Kutta step of 1/6 per day) the continuous cohort's median is {coh['soc_continuous']['median_months']:.2f} "
        f"months; under the paper's stated values (capacity 1,000, time in days) it is "
        f"{pub2['soc_continuous']['median_months']:.1f} months.",
        f"**The model does not describe how the rule played out** (C7, C8): with immediate response and no delay it cycles about every "
        f"{f(c8['simulated_cycle_length_median_days'])} days and is off drug {c7['simulated_mean']:.0%} of the time; under the ideal rule only "
        f"{coh['adaptive_ideal_rule']['events']} of {coh['adaptive_ideal_rule']['n']} adaptive patients progress within the 3,650-day horizon "
        f"(assumed), where the deposit's plotting program records {c12['adaptive']['kmplot_n'] - c12['adaptive']['kmplot_censored']} "
        f"progressions among {c12['adaptive']['kmplot_n']} adaptive patients.",
        "**Scope of the Lean statement.** It covers the explicit one-step two-population map inside a step-size region, and only the "
        "resistant population and the resistant share. It says nothing about total burden or PSA, which is how the trial defined "
        "progression, nor about the three-population model (only the suppression rule is pinned there), nor about the Runge–Kutta "
        f"scheme of the 2022 program, which lies outside the region ({reg['2022 model, as-coded, one explicit step per day']['stepS_lhs']:g} "
        f"against {reg['2022 model, as-coded, one explicit step per day']['stepS_rhs']:g}). Outside the theorem the ordering was only observed "
        "in simulation. Flipping a hypothesis makes the proof fail to compile; that shows the proof uses the hypothesis, not that the "
        "statement is false without it.",
        f"**Cohorts.** {coh['adaptive_recorded']['n']} fitted adaptive patients (including P1002) and {coh['soc_continuous']['n']} "
        "continuous patients with deposited fits; the paper compares 17 with 16 (2022 text lines 19 and 74). Censoring flags for the clinical recount come from the authors' plotting program, not from a data table.",
        f"**C12.** The adaptive median recounted from the deposit is {c12['adaptive']['kmplot_kaplan_meier_median']} months (Kaplan–Meier "
        f"with the deposited flags; plain median {c12['adaptive']['kmplot_plain_median']}), not the reported "
        f"{c12['adaptive']['reported_median_months']}; the control median is confirmed only with the {c12['control']['kmplot_n']} values of "
        f"the plotting program and a plain median ({c12['control']['kmplot_plain_median']}), not with the {c12['control']['table4_n']} "
        f"patients of Appendix 2—table 4 ({c12['control']['table4_plain_median']}). The reason for the adaptive difference is not known "
        f"to the builder.",
        "**Not fetched or parsed.** The 2017 paper's supplementary PDF; `TrialPatientData.xlsx` is stored with its checksum but not "
        "parsed (`openpyxl` is not installed; the `.mat` file was used).",
        "**Literature grounding.** No OpenResearch run was made for this model (role A2); the claims carry the extraction's sources only.",
        "**No animation.** Step 6 of the loop also names a `.gif`; only the static figure and the tables were made.",
        f"**C2 threshold.** The registered 0.1% threshold puts one matrix (T− at {tm:.4f}% of the untreated equilibrium) in a different class from the paper's. "
        "The criterion is reported as failed and not edited.",
    ]
    for d in defects:
        w(f"- {d}")
    w("")
    w("## Not established")
    w("")
    for s in res["not_established"]:
        w(f"- {s}")
    w("")
    out = M / "morphoeval" / "runs" / f"2026-12-05-{SLUG}-loop.md"
    out.write_text("\n".join(lines), encoding="utf8")
    print(out, len(lines), "lines")


if __name__ == "__main__":
    main()
