#!/usr/bin/env python3
"""Assemble models/zhang-adaptive-abiraterone/result.json from the files the run wrote.

No number is typed here: every number is read from run.json (written by the MorphoLib script), from the
dry-run output of propose.mjs, from extra-mutants.json or from prereg.json. The text of the deviations is
the builder's.

    python scratch/make_result.py --morpholib /path/to/morpholib
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
SLUG = "zhang-adaptive-abiraterone"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--morpholib", required=True)
    a = ap.parse_args()
    M = Path(a.morpholib)
    run = json.loads((M / "datasets" / SLUG / "run.json").read_text())
    prereg = json.loads((MODEL_DIR / "prereg.json").read_text())
    dry = json.loads((HERE / "propose-dry-run.json").read_text())
    extra = json.loads((HERE / "extra-mutants.json").read_text())
    C = run["criteria"]
    two, three, sens = run["two_population"], run["three_population"], run["sensitivity"]
    scan = sens["three_population_initial_fraction_scan"]
    pr = run["pass_rate"]
    prereg_commit = git(MODEL_DIR, "log", "-1", "--format=%H", "--", str(MODEL_DIR / "prereg.json"))
    prereg_date = git(MODEL_DIR, "log", "-1", "--format=%cI", "--", str(MODEL_DIR / "prereg.json"))
    assert git(MODEL_DIR, "status", "--porcelain", "--", str(MODEL_DIR / "prereg.json"), str(MODEL_DIR / "model.md")) == "", \
        "the committed pre-registration has been changed"
    script_tracked = git(M, "ls-files", "models/2017-zhang-adaptive-abiraterone.py") != ""

    c1bad = [r for r in C["C1"]["rows"] if not r["ok"]]
    app = two["appendix_check"]
    c4 = C["C4"]
    outcomes = {k: v["outcome"] for k, v in C.items()}

    deviations = [
        dict(id="D1", affects="C4(b)", what="The pre-registration fixed 1,000 random admissible parameter sets but not their sampling "
             "distribution. A first choice of ranges gave sets in which the rule almost never stopped the drug, so the comparison "
             "was nearly empty. The ranges were then set (on-drug capacity 0.5% to 30% of the off-drug capacity, sensitive start at "
             "30% to 100% of capacity, resistant start between 1e-4 and 5% of its capacity) so that the rule takes holidays, and a "
             "second test with arbitrary random on/off schedules was added.",
             why="A comparison in which both arms are continuous dosing tests nothing. The ranges were changed after seeing how "
             "many sets took a holiday, not after seeing a violation: no violation occurred with either choice.",
             numbers=dict(sets=c4["b"]["sets"], sets_with_holiday=c4["b"]["sets_with_holiday"], worst_R=c4["b"]["worst_R"],
                          random_schedule_sets=c4["extra_random_schedules"]["sets"],
                          random_schedule_worst_R=c4["extra_random_schedules"]["worst_R"])),
        dict(id="D2", affects="C4(a)", what="The tolerance 1e-12 is applied to the rule evaluated in exact rational arithmetic "
             "(deviation exactly 0). The same check in float64 gives a round-off above the tolerance and is reported beside it.",
             why="The registered tolerance is tighter than float64 round-off for a finite difference of this size; the rule "
             "itself is linear, so exact arithmetic is the faithful test.",
             numbers=dict(states=c4["a"]["states"], exact=c4["a"]["worst_relative_exact"], float64=c4["a"]["worst_relative_float64"])),
        dict(id="D3", affects="C12", what="The authors' plotting program KMPlotTrial.m (MIT licence) was found in the deposit "
             "after registration and is stored in datasets/. It lists 16 times per arm and the censoring flags of the adaptive "
             "arm, which Appendix 2-table 4 does not carry. C12 uses it for the Kaplan-Meier recount, beside the table.",
             why="A recount of a Kaplan-Meier median needs censoring flags. C12 is descriptive and decides no status.",
             numbers=C["C12"]),
        dict(id="D4", affects="C5-C11", what="The deposited fits (optimizedModelFits.mat) are used as registered, but they equal "
             "Appendix 2-table 3 of the paper for only some patients. A check not in the pre-registration was added: the state "
             "at first abiraterone computed here from the deposited fits is compared with Appendix 2-table 4.",
             why="To separate a fault of this re-implementation from a difference between the deposit and the paper. The check "
             "is descriptive.",
             numbers=dict(deposited_fits_equal_to_table3=app["deposited_fits_equal_to_appendix2_table3"],
                          deposited_fits_differ=app["deposited_fits_differ"], table4_patients=app["patients"],
                          table4_within_1pct=app["within_1pct"], table4_worst_relative_difference=app["worst_relative_difference_to_table4"])),
        dict(id="D5", affects="C5, C6, C7, C8", what="Cohort sizes. The adaptive cohort simulated is the 17 fitted patients, "
             "including P1002; the continuous cohort is the 15 patients with deposited fits and series, where the paper reports 16.",
             why="That is what the deposit contains. The median without P1002 is reported beside the registered one.",
             numbers=dict(adaptive_n=two["adaptive_recorded"]["n"], adaptive_median_months=two["adaptive_recorded"]["median_months"],
                          adaptive_without_P1002_n=two["adaptive_recorded_without_P1002"]["n"],
                          adaptive_without_P1002_median_months=two["adaptive_recorded_without_P1002"]["median_months"],
                          soc_n=two["soc_continuous"]["n"])),
        dict(id="D6", affects="C2", what="Under the registered threshold (T- below 0.1% of the untreated equilibrium counts as "
             "'no T-') the classes come out 13/3/6, not the paper's 12/4/6. If any T- above the numerical floor counted as "
             "present they would be 12/4/6. The second count was made after seeing the first.",
             why="Reported so a reader sees where the one-matrix difference comes from. The outcome of C2 stays 'fail': the "
             "criterion is not edited.",
             numbers=dict(registered=C["C2"]["simulated"]["classes"], reference=C["C2"]["reference"]["classes"],
                          other_threshold=C["C2"]["descriptive_other_threshold"])),
        dict(id="D7", affects="C1", what="After C1 failed, the fraction of the untreated equilibrium at which the simulation "
             "starts was scanned from 0.25 (the paper's prose) to 0.50, to describe the nearest variant as the pre-registration "
             "asks. No setting reproduces both patients; none is adopted, and the registered as-coded setting (0.40) decides C1.",
             why="The pre-registration says a failed C1 is reported with the nearest variant and is not re-tuned.",
             numbers={f: dict(worst_relative_error_finite_times=v["worst_relative_error_finite_times"],
                              finite_times_within_2pct=v["finite_times_within_2pct"], indefinite_reproduced=v["indefinite_reproduced"])
                      for f, v in scan.items()}),
        dict(id="D8", affects="C8", what="The pre-registration defines a cycle but not the length of one. Two definitions are "
             "computed (resumption to resumption; start of drug to start of drug); both fail the 91-day bound.",
             why="An unregistered definition is disclosed rather than chosen silently.",
             numbers=dict(resumption_to_resumption_days=C["C8"]["simulated_cycle_length_median_days"],
                          start_to_start_days=C["C8"]["simulated_cycle_length_start_to_start_median_days"],
                          measured_start_to_start_days=C["C8"]["measured_cycle_length_start_to_start_median_days"])),
        dict(id="D9", affects="none (process)", what="The run was interrupted by a machine restart after the Lean file was written "
             "and before the comparison. Files kept under /tmp were lost: the first output of the propose.mjs dry run (re-run; "
             "the output used here is scratch/propose-dry-run.json) and read-only copies of two papers without a reuse licence "
             "(their checksums had been recorded and are in SOURCES.json).",
             why="Process record. No criterion or number depends on a lost file."),
        dict(id="D10", affects="C4(d)", what="propose.mjs flips the first 8 order relations of the theorem statement. The "
             "relations of the statement's fourth part that it does not reach were flipped by hand and compiled; each was rejected.",
             why="A part of a statement whose mutants were never compiled has not been tested for vacuity.",
             numbers=dict(extra_mutants=len(extra["results"]), extra_mutants_rejected=sum(1 for m in extra["results"] if m["rejected"]))),
    ]

    numbers = dict(
        pass_rate=dict(passed=f'{pr["passed"]}/{pr["scored"]}', failed=f'{pr["failed"]}/{pr["scored"]}', mixed=f'{pr["mixed"]}/{pr["scored"]}',
                       inconclusive=f'{pr["inconclusive"]}/{pr["scored"]}', descriptive_not_scored=pr["descriptive"]),
        criteria=C,
        C1_rows_outside_the_pass_band=[dict(quantity=r["quantity"], reference=r["reference"], simulated=r["simulated"],
                                            relative_error=r.get("relative_error")) for r in c1bad],
        off_drug_fraction=dict(
            text_value_A=dict(value=C["C7"]["reference_A"], where="inputs/text/therapy-2022-abiraterone-pilot.txt lines 19 and 75"),
            text_value_B=dict(value=C["C7"]["reference_B"], where="inputs/text/therapy-2022-abiraterone-pilot.txt line 102"),
            chosen="neither; the two contradict each other in the same text and both are reported",
            measured_from_deposited_record_mean_of_patients=C["C7"]["measured_from_deposited_record_mean_of_patients"],
            measured_from_deposited_record_pooled_days=C["C7"]["measured_pooled_days"],
            nearer_text_value=C["C7"]["measured_nearer_to"],
            simulated_two_population_ideal_rule=C["C7"]["simulated_mean"],
            simulated_three_population_rule=C["C7"]["three_population_rule_off_fraction"]),
        two_population_cohorts={k: {f: two[k].get(f) for f in ("n", "events", "median_months", "largest_time_months")}
                                for k in ("soc_continuous", "adaptive_recorded", "adaptive_recorded_without_P1002", "adaptive_ideal_rule",
                                          "adaptive_continuous", "soc_ideal_rule", "soc_recorded")},
        descriptive_not_registered=dict(
            resistant_never_larger_under_rule_than_continuous=two["resistant_never_larger_under_rule"],
            adaptive_cohort_spearman=two["adaptive_rank_descriptive"],
            reproduction_of_appendix2_table4={k: v for k, v in app.items() if k != "rows"}),
        sensitivity={k: v for k, v in sens.items() if k != "three_population_initial_fraction_scan"},
        three_population_initial_fraction_scan=scan,
        hypothesis_region_of_the_theorem=run["hypothesis_region"],
        parameters=run["parameters"],
        full_output="datasets/zhang-adaptive-abiraterone/run.json and metrics.csv in MorphoLib (per-patient and per-matrix values)",
    )

    lean_tests_pass = all(c4["parts"].values())
    result = dict(
        model=SLUG,
        status=run["status"],
        status_reason="By the pre-registered rule: I3 fails (C1 fails), so the overall status is 'refuted' for model fidelity and I4 "
                      "is reported for information only. What is refuted is that this independent implementation, under the settings "
                      "of the authors' program, reproduces the paper's Table 1 within the registered tolerance. It is not a "
                      "statement about patients or about adaptive therapy.",
        per_interpretation=run["per_interpretation"],
        criteria_outcomes=outcomes,
        numbers=numbers,
        deviations=deviations,
        provenance=dict(
            script=run["provenance"]["script"], script_sha256=run["provenance"]["script_sha256"],
            script_committed=script_tracked,
            morpholib_branch=git(M, "branch", "--show-current"),
            morpholib_commit=run["provenance"]["morpholib_commit"],
            morpholib_commit_note="HEAD of the branch when the script ran. The script and datasets/ folder are untracked files on "
                                  "top of it (the builder may not commit in MorphoLib), so the commit does not contain them; the "
                                  "script's SHA-256 identifies the version that ran.",
            command_line=run["provenance"]["command_line"], seed=run["provenance"]["seed"],
            python=run["provenance"]["python"], numpy=run["provenance"]["numpy"],
            reference_sha256=run["provenance"]["reference_sha256"],
            run_json_sha256=sha(M / "datasets" / SLUG / "run.json"),
            metrics_csv_sha256=sha(M / "datasets" / SLUG / "metrics.csv"),
            figure="docs/media/zhang-adaptive-abiraterone_comparison.png",
            figure_sha256=sha(M / "docs" / "media" / f"{SLUG}_comparison.png"),
            preregistration=dict(file="claim-sources/cancer-cell-cooperation/models/zhang-adaptive-abiraterone/prereg.json",
                                 commit=prereg_commit, committed_at=prereg_date, prereg_sha256=sha(MODEL_DIR / "prereg.json"),
                                 model_md_sha256=sha(MODEL_DIR / "model.md")),
            datasets="datasets/zhang-adaptive-abiraterone/SOURCES.json in MorphoLib: URL, licence, retrieval time, bytes and SHA-256 "
                     "of every file stored or read",
            assembled_by="scratch/make_result.py (scratch/ is git-ignored in this project; copies of the two assembly scripts are in MorphoLib "
                         "datasets/zhang-adaptive-abiraterone/lean-dry-run/) from run.json, propose-dry-run.json, extra-mutants.json and prereg.json"),
        lean=[dict(
            law_id=dry["law_id"], new_or_reused="newly proposed (dry run only; not registered, nothing written to lean/registry)",
            file="claim-sources/cancer-cell-cooperation/lean/AdaptiveSuppression.lean",
            meta="claim-sources/cancer-cell-cooperation/lean/adaptive-suppression.meta.json",
            file_sha256=sha(MODEL_DIR.parent.parent / "lean" / "AdaptiveSuppression.lean"),
            propose_dry_run=dict(status=dry["status"], reasons=dry["reasons"], checked_at=dry.get("checked_at"),
                                 mutants_rejected=c4["d"]["mutants_rejected"], mutants=c4["d"]["mutants"], axioms=c4["d"]["axioms"],
                                 output="scratch/propose-dry-run.json (git-ignored; copy in MorphoLib datasets/zhang-adaptive-abiraterone/lean-dry-run/)",
                                 lawset=dry.get("lawset"), steps={k: v for k, v in dry["steps"].items() if k != "build"},
                                 build_ok=dry["steps"]["build"]["ok"]),
            extra_statement_mutants=dict(compiled=len(extra["results"]), rejected=sum(1 for m in extra["results"] if m["rejected"]),
                                         results=extra["results"], note=extra["note"],
                                         output="scratch/extra-mutants.json (git-ignored; copy in MorphoLib datasets/zhang-adaptive-abiraterone/lean-dry-run/)"),
            script_tests="pass" if lean_tests_pass else "fail",
            script_tests_detail=dict(
                suppression_rule_on_sampled_states="pass" if c4["parts"]["a"] else "fail",
                comparison_on_random_admissible_sets="pass" if c4["parts"]["b"] else "fail",
                broken_variant_gives_a_reported_violation="pass" if c4["parts"]["c"] else "fail",
                propose_status_is_candidate="pass" if c4["parts"]["d"] else "fail"),
            scope="The explicit one-step two-population map inside the stated step-size region; the resistant population and the "
                  "resistant share only. The 2017 TP/T- pair under the settings of the authors' program lies inside the region; the "
                  "paper's prose settings and the 2022 model with one explicit step per day lie outside (numbers.hypothesis_region_"
                  "of_the_theorem). The three-population part pins the suppression rule only.")],
        not_established=prereg["not_established"] + [
            "That the published Table 1 can be reproduced from the paper's prose or from the settings of the authors' program: this "
            "implementation of the 2017 model does not reproduce it within the registered tolerance, and the authors' MATLAB program "
            "was not executed here, so a difference between this implementation and that program is not excluded.",
            "That the two-population model with the deposited fits describes how the rule plays out in patients: it gives medians "
            "near the reported ones with parameters fitted to the same patients (in-sample) and fails on the off-drug fraction and "
            "on the number and length of cycles.",
        ],
        labels="measured = a number in a paper or deposit; assumed = a value or definition chosen by the authors or the builder; "
               "simulated = output of this script; proved = accepted by Lean under stated hypotheses. The fields above say which.",
        assessed=False,
        assessment_note="Built by the builder only. Steps 7-12 of the loop need two assessors from providers other than the builder's.",
    )
    out = MODEL_DIR / "result.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print(out, out.stat().st_size, "bytes; status", result["status"])


if __name__ == "__main__":
    main()
