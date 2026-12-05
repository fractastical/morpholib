# zhang-adaptive-abiraterone: Lotka–Volterra competition model of adaptive abiraterone (steps 1–6 of the loop)

**Date:** 2026-12-05  
**Builder:** claude-fable-5-2 (Anthropic), builder only; nothing here is assessed, scored, signed or published  
**Script:** `models/2017-zhang-adaptive-abiraterone.py` (SHA-256 `767ffde0c1e6c62ce62dbbaeab11ffebd7511970b8d3b630f72097424a5f4c22`; untracked file on top of commit `d699b9617a29` of `feat/cancer-cell-cooperation-models`)  
**Model statement, pre-registration, result:** Delphi worktree, `claim-sources/cancer-cell-cooperation/models/zhang-adaptive-abiraterone/` (`model.md`, `prereg.json`, `result.json`); pre-registration commit `eeabf47fc75fe0c0425e8900ff3035b5bae75f64` (2026-12-05T15:56:10+01:00)  
**Lean:** `claim-sources/cancer-cell-cooperation/lean/AdaptiveSuppression.lean` with `claim-sources/cancer-cell-cooperation/lean/adaptive-suppression.meta.json` (Delphi worktree); law id `adaptive-therapy-competitive-suppression`, dry run only  
**Status by the pre-registered rule:** `refuted`. By the pre-registered rule: I3 fails (C1 fails), so the overall status is 'refuted' for model fidelity and I4 is reported for information only. What is refuted is that this independent implementation, under the settings of the authors' program, reproduces the paper's Table 1 within the registered tolerance. It is not a statement about patients or about adaptive therapy.

Four words are kept apart: **measured** (a number in a paper or deposit), **assumed** (a value or definition chosen by the authors or by the builder), **simulated** (output of this script), **proved** (accepted by Lean under stated hypotheses).

Agreement between this model and the trial cannot establish that the model's mechanism is why the trial's patients did better: the comparison was not randomized, no resistant population was measured, and the two-population parameters were fitted to the same patients.

## The twelve steps

| step | what was done | time |
| --- | --- | --- |
| 1 Scout | 36 claim ids from the `therapy` slice of the cancer and cell-cooperation extraction (listed in `prereg.json`); the later slices' notes were checked after the restart and hold nothing this model uses. Every outside request is logged in `searches/model-zhang-adaptive-abiraterone.jsonl` (64 requests). | first request 2026-12-05T14:42:39Z, last 2026-12-05T15:59:56Z |
| 2 Paper | Equations, tables and parameter values taken from the PMC XML of Zhang et al. 2017 (PMC5703947) and Zhang et al. 2022 (PMC9239688), both CC BY, and from the authors' programs (2017 repository at commit `c40d71f`, no licence, read only; 2022 deposit at commit `ffa835c`, MIT code, CC0 data). `model.md` has a table of every place where a paper and its program differ. Viossat & Noble 2021 and Strobl et al. 2021 were read for the comparison statement and are not stored. | not measured |
| 3 Formal source | `datasets/zhang-adaptive-abiraterone/`: 8 stored files and 18 files read but not stored, each with URL, licence, retrieval time, bytes and SHA-256 in `SOURCES.json`. `build_reference.py` parses the stored XML into `reference.json` (SHA-256 `f8d191e28adeb755…`, embedded in the script, which refuses a changed file). The deposited patient data were downloaded after the pre-registration commit. | not measured |
| 4 Pin the rules | New Lean 4 module (no `sorry`; axioms `propext`, `Classical.choice`, `Quot.sound`). `suppression_and_comparison`: in the explicit one-step two-population map, inside a stated step-size region, (1) resistant per-capita growth falls strictly as the sensitive population rises; (2) under any on/off schedule the resistant population is never above its value under continuous dosing; (3), (4) a resistant burden or share is reached no earlier. `threePop_suppression`: the first rule for T− in the three-population model. `propose.mjs` without `--write`: status `candidate`, reasons `[]`, 8/8 statement mutants rejected; the 4 relations it does not reach were flipped by hand, 4/4 rejected. Nothing was written to the registry. | dry run checked at 2026-12-05T16:02:06.028Z |
| 5 Script | One self-contained program: both models, three policies, Kaplan–Meier medians, the Lean-pinned rules tested on its own output, every parameter on the command line. `--self-test`: `SELF-TEST PASSED: 45/45 assertions, seed 20171128, digest 2a38672e83167216` | self-test 6.7 s |
| 6 Output and compare | `docs/media/zhang-adaptive-abiraterone_comparison.png` (six panels), `datasets/zhang-adaptive-abiraterone/metrics.csv`, `datasets/zhang-adaptive-abiraterone/run.json`; `result.json` in the Delphi worktree. Command: `python models/2017-zhang-adaptive-abiraterone.py --lean-dry-run <Delphi>/…/scratch/propose-dry-run.json`, seed 20171128. | full run 30.7 s |
| 7 Dual-agent audit | not run: needs two assessors from providers other than the builder's | — |
| 8 Measure | not run: needs two assessors from providers other than the builder's | — |
| 9 Write as claims | not run: needs two assessors from providers other than the builder's | — |
| 10 Sign and publish | not run: needs two assessors from providers other than the builder's | — |
| 11 Public record | not run: needs two assessors from providers other than the builder's | — |
| 12 Remediate | not run: needs two assessors from providers other than the builder's | — |

Wall-clock per step was not measured: the run was interrupted by a machine restart between steps 4 and 5, and the times above are the timestamps the files carry.

## Pre-registered criteria and outcomes

Passed 7/11, failed 4/11, mixed 0/11, inconclusive 0/11; C12 is descriptive and not scored.

| criterion | what came out | outcome |
| --- | --- | --- |
| C1 | Paper's Table 1 (simulated by the authors) against this program under the settings of the authors' program: 5/10 finite times within 2%, worst relative error 0.180 (fail bound 0.10); both 'Indefinite' entries reproduced; 7 rows outside the pass band (patient #2's times and the metronomic dose of both patients) | **fail** |
| C2 | 22 orderings (paper 22); classes 13/3/6 against the paper's 12/4/6 | **fail** |
| C3 | 19 responder matrices of 22; 0 with takeover earlier under the rule | **pass** |
| C4 | (a) 8800 states, exact deviation 0.0; (b) 1000 admissible sets, 575 with a holiday, largest violation 0.0, 0 earlier crossings; (c) broken variant violates by 0.156 and is reported; (d) `candidate` | **pass** |
| C5 | ratio of median model times to progression 2.236 (reported ratio 2.3427; band [1.56, 3.51]) | **pass** |
| C6 | continuous cohort 12.65 months (15/15 events; reported 14.3); adaptive cohort under its recorded schedule 28.29 months (9/17 events; reported 33.5) | **pass** |
| C7 | simulated mean fraction of days off drug under the ideal rule 0.774 (band [0.36, 0.64]). The 2022 text gives 0.46 (lines 19, 75) and 0.54 (line 102); neither is chosen. Measured from the deposited treatment record: 0.470 (mean of patients), 0.472 (pooled days), nearer to 0.46 (lines 19, 75) | **fail** |
| C8 | median cycles per patient: simulated 11, counted in the deposited record 2; median simulated cycle length 59 days (bound: at least 91) | **fail** |
| C9 | 32/32 fitted patients progress no earlier under the ideal rule than under continuous dosing | **pass** |
| C10 | 6 of 9 evaluable patients show the resistant population falling over four cycles at α_RS = 6 and rising at 2 | **pass** |
| C11 | Spearman ρ = 0.988, n = 15, model against clinical time to progression, continuous cohort (in-sample) | **pass** |
| C12 | recount of the reported medians from the deposit (measured, not a model output): adaptive 30.6 against 33.5 months: **differs**; control 14.3 against 14.3: **confirmed** | descriptive |

Per interpretation: I1-suppression-rule: proved; I2-comparison-in-a-two-population-reduction: proved; I3-model-consequence-in-the-published-model: refuted; I4-model-reproduces-the-trial-numbers: mixed; I5-the-trial-patients-did-better: measured by the trial, not tested by this model; I6-they-did-better-because-of-competitive-suppression: not established.

## Deviations from the pre-registration

- **D1** (C4(b)): The pre-registration fixed 1,000 random admissible parameter sets but not their sampling distribution. A first choice of ranges gave sets in which the rule almost never stopped the drug, so the comparison was nearly empty. The ranges were then set (on-drug capacity 0.5% to 30% of the off-drug capacity, sensitive start at 30% to 100% of capacity, resistant start between 1e-4 and 5% of its capacity) so that the rule takes holidays, and a second test with arbitrary random on/off schedules was added. *Why:* A comparison in which both arms are continuous dosing tests nothing. The ranges were changed after seeing how many sets took a holiday, not after seeing a violation: no violation occurred with either choice.
- **D2** (C4(a)): The tolerance 1e-12 is applied to the rule evaluated in exact rational arithmetic (deviation exactly 0). The same check in float64 gives a round-off above the tolerance and is reported beside it. *Why:* The registered tolerance is tighter than float64 round-off for a finite difference of this size; the rule itself is linear, so exact arithmetic is the faithful test.
- **D3** (C12): The authors' plotting program KMPlotTrial.m (MIT licence) was found in the deposit after registration and is stored in datasets/. It lists 16 times per arm and the censoring flags of the adaptive arm, which Appendix 2-table 4 does not carry. C12 uses it for the Kaplan-Meier recount, beside the table. *Why:* A recount of a Kaplan-Meier median needs censoring flags. C12 is descriptive and decides no status.
- **D4** (C5-C11): The deposited fits (optimizedModelFits.mat) are used as registered, but they equal Appendix 2-table 3 of the paper for only some patients. A check not in the pre-registration was added: the state at first abiraterone computed here from the deposited fits is compared with Appendix 2-table 4. *Why:* To separate a fault of this re-implementation from a difference between the deposit and the paper. The check is descriptive.
- **D5** (C5, C6, C7, C8): Cohort sizes. The adaptive cohort simulated is the 17 fitted patients, including P1002; the continuous cohort is the 15 patients with deposited fits and series, where the paper reports 16. *Why:* That is what the deposit contains. The median without P1002 is reported beside the registered one.
- **D6** (C2): Under the registered threshold (T- below 0.1% of the untreated equilibrium counts as 'no T-') the classes come out 13/3/6, not the paper's 12/4/6. If any T- above the numerical floor counted as present they would be 12/4/6. The second count was made after seeing the first. *Why:* Reported so a reader sees where the one-matrix difference comes from. The outcome of C2 stays 'fail': the criterion is not edited.
- **D7** (C1): After C1 failed, the fraction of the untreated equilibrium at which the simulation starts was scanned from 0.25 (the paper's prose) to 0.50, to describe the nearest variant as the pre-registration asks. No setting reproduces both patients; none is adopted, and the registered as-coded setting (0.40) decides C1. *Why:* The pre-registration says a failed C1 is reported with the nearest variant and is not re-tuned.
- **D8** (C8): The pre-registration defines a cycle but not the length of one. Two definitions are computed (resumption to resumption; start of drug to start of drug); both fail the 91-day bound. *Why:* An unregistered definition is disclosed rather than chosen silently.
- **D9** (none (process)): The run was interrupted by a machine restart after the Lean file was written and before the comparison. Files kept under /tmp were lost: the first output of the propose.mjs dry run (re-run; the output used here is scratch/propose-dry-run.json) and read-only copies of two papers without a reuse licence (their checksums had been recorded and are in SOURCES.json). *Why:* Process record. No criterion or number depends on a lost file.
- **D10** (C4(d)): propose.mjs flips the first 8 order relations of the theorem statement. The relations of the statement's fourth part that it does not reach were flipped by hand and compiled; each was rejected. *Why:* A part of a statement whose mutants were never compiled has not been tested for vacuity.

## Defects the builder already knows about

- **The paper's Table 1 is not reproduced** (C1). Patient #1's times agree within 2%; patient #2's time to 5% T− is off by 18.0%, and the metronomic dose is 26.1% and 26.0% where the table says 24.1%. A scan of the starting fraction (0.25 to 0.50) finds no setting that fits both patients; the smallest worst error is 11.1% at 0.35. With the paper's prose settings (growth rates scaled to 10%, start at 25%) and one explicit step per unit time the table is not approached at all (patient #1 reaches 5% T− at step 105). Either the table was made with settings that are neither the prose nor the program at commit `c40d71f`, or this re-implementation differs from that program in a way the builder did not find. The authors' MATLAB program was read, not executed (no MATLAB or Octave here), so this run cannot say which.
- **The model time to progression is the builder's definition** (assumed): first day on drug with total burden at or above its value at first abiraterone and not falling. The 2022 paper gives none. C5, C6, C9 and C11 depend on it.
- **In-sample.** The per-patient values were fitted by the authors to the PSA series the outcomes come from; C5, C6 and C11 are not predictions. The deposited fits equal the paper's Appendix 2—table 3 for only 18 of 32 patients; the deposit is used. (This re-implementation reproduces Appendix 2—table 4 for 31/31 patients, so the difference is between the deposit and the paper, not in this program.)
- **The agreement on medians rests on a setting the paper does not state.** Under the program's settings (sensitive capacity on drug 500, one Runge–Kutta step of 1/6 per day) the continuous cohort's median is 12.65 months; under the paper's stated values (capacity 1,000, time in days) it is 49.7 months.
- **The model does not describe how the rule played out** (C7, C8): with immediate response and no delay it cycles about every 59 days and is off drug 77% of the time; under the ideal rule only 3 of 17 adaptive patients progress within the 3,650-day horizon (assumed), where the deposit's plotting program records 12 progressions among 16 adaptive patients.
- **Scope of the Lean statement.** It covers the explicit one-step two-population map inside a step-size region, and only the resistant population and the resistant share. It says nothing about total burden or PSA, which is how the trial defined progression, nor about the three-population model (only the suppression rule is pinned there), nor about the Runge–Kutta scheme of the 2022 program, which lies outside the region (624 against 500). Outside the theorem the ordering was only observed in simulation. Flipping a hypothesis makes the proof fail to compile; that shows the proof uses the hypothesis, not that the statement is false without it.
- **Cohorts.** 17 fitted adaptive patients (including P1002) and 15 continuous patients with deposited fits; the paper compares 17 with 16 (2022 text lines 19 and 74). Censoring flags for the clinical recount come from the authors' plotting program, not from a data table.
- **C12.** The adaptive median recounted from the deposit is 30.6 months (Kaplan–Meier with the deposited flags; plain median 30.35), not the reported 33.5; the control median is confirmed only with the 16 values of the plotting program and a plain median (14.3), not with the 15 patients of Appendix 2—table 4 (13.8). The reason for the adaptive difference is not known to the builder.
- **Not fetched or parsed.** The 2017 paper's supplementary PDF; `TrialPatientData.xlsx` is stored with its checksum but not parsed (`openpyxl` is not installed; the `.mat` file was used).
- **Literature grounding.** No OpenResearch run was made for this model (role A2); the claims carry the extraction's sources only.
- **No animation.** Step 6 of the loop also names a `.gif`; only the static figure and the tables were made.
- **C2 threshold.** The registered 0.1% threshold puts one matrix (T− at 0.0058% of the untreated equilibrium) in a different class from the paper's. The criterion is reported as failed and not edited.

## Not established

- That competitive suppression is why the trial's patients progressed later. The comparison was not randomized; agreement between this model and the trial cannot establish the mechanism, and disagreement cannot refute the measured difference.
- That tumours contain the model's three (or two) populations, that they compete with the assumed coefficients, or that resistance to abiraterone carries a cost: none was measured (claim cancer-therapy-2022-abiraterone-pilot-03 is the paper's own statement that there are no data).
- Anything about progression by total burden or PSA from the Lean statement, which concerns the resistant population only.
- Out-of-sample prediction: the per-patient values were fitted by the authors to the same PSA series the trial's outcomes come from.
- Anything about overall survival, toxicity, cost or quality of life.
- That the published Table 1 can be reproduced from the paper's prose or from the settings of the authors' program: this implementation of the 2017 model does not reproduce it within the registered tolerance, and the authors' MATLAB program was not executed here, so a difference between this implementation and that program is not excluded.
- That the two-population model with the deposited fits describes how the rule plays out in patients: it gives medians near the reported ones with parameters fitted to the same patients (in-sample) and fails on the off-drug fraction and on the number and length of cycles.
