# spheroid-voltage-public-goods: a public goods game on a 3D spheroid whose cost or sharing range is assumed to depend on voltage or coupling (steps 1–6 of the loop)

**Date:** 2026-12-05  
**Builder:** claude-fable-5-2 (Anthropic), builder only; nothing here is assessed, scored, signed or published  
**Script:** `models/2026-spheroid-voltage-public-goods.py` (SHA-256 `ca32e9e5c2f84004a302959d85df2efa88d07932a00b28e21997285d8e55aa3a`; untracked file on top of commit `d699b9617a29` of `feat/cancer-cell-cooperation-models`)  
**Model statement, pre-registration, result:** Delphi worktree, `claim-sources/cancer-cell-cooperation/models/spheroid-voltage-public-goods/` (`model.md`, `prereg.json`, `result.json`); pre-registration commit `28d93962295f2bf6b11d73948c83100c74a2a112` (2026-12-05T14:54:02Z)  
**Lean:** four registered laws reused; one new module, `claim-sources/cancer-cell-cooperation/lean/VoltagePublicGoods.lean` with `voltage-public-goods.meta.json` (Delphi worktree), law id `voltage-memory-public-goods`, dry run only  
**Sources:** game: Archetti, Ferraro & Christofori (2015) PNAS, doi:10.1073/pnas.1414653112, PMC4330744 (no reuse licence: read and restated) and Archetti (2013) Evol. Appl., doi:10.1111/eva.12092 (CC BY). Voltage: MesmerPrism/anatomical-compiler (private), branch `handoff`, commit `50fbfb13eb9a27e01b14547c4613d8ed47e811eb`, `review/visualisation-tools/spheroid/`: equations and parameter values reused with attribution; none of its files, cell positions or text is in either repository.  
**Status by the pre-registered rule:** `inconclusive` on the biology (no specimen). Internal checks, reported separately: 13 of 17 pre-registered criteria passed, 4 failed.

![comparison figure](../../docs/media/spheroid-voltage-public-goods_comparison.png)

**The dependence of the game on voltage or coupling is an assumption.** No source held by the project measures the cost or the benefit of producing a growth factor against membrane voltage, or a sharing range against junctional coupling. H-cost and H-range are named functions that can be switched off; the null has neither. Four words are kept apart: **measured** (only the context numbers in `reference.json`), **assumed** (H-cost, H-range, every voltage parameter, the geometry, several game settings), **simulated** (every output of the script), **proved** (accepted by Lean under a named hypothesis, which says nothing about whether cells satisfy it).

There is no specimen. `datasets/spheroid-voltage-public-goods/reference.json` says `"specimens": "none found"` and lists where the builder looked (twelve extraction notes, the `candidate_data` fields of five slices, the private library's handoff). A keyword screen of the `candidate_data` fields of all 39 extraction slices (3,109 claims) found none that names voltage or coupling together with producers (`result.json`, `specimen_search`); a screen can miss a dataset described in other words. The comparison is against theorems and limits. The specimen dimensions of the rubric are not applicable.

## The twelve steps

| step | what was done | time |
| --- | --- | --- |
| 1 Scout | Fifteen claim ids from the `game`, `voltage` and `coupling` slices and four registered laws, listed in `prereg.json`. No specimen-level dataset joining voltage, coupling and producer frequency was found, then or at step 3. | not measured |
| 2 Paper | `model.md`: six readings (three provable, three empirical or numerical), every equation with its source, every parameter labelled paper, library or assumed, a falsifier per reading. The game was read from the free PMC page of the 2015 paper (fetched 14:43Z); its supplement, which defines fitness in the death-birth rule, was not on the page. Pre-registration committed at 14:54:02Z, before the script existed. | not measured |
| 3 Formal source | `datasets/spheroid-voltage-public-goods/reference.json` (law references, six reported resting-potential ranges, qualitative coupling claims, model results from the literature, and parameter context added after the pre-registration from slices that finished later) and `SOURCES.json` (the PMC page with retrieval time, bytes and SHA-256; 17 texts of the Delphi worktree with bytes and SHA-256; the six private-library files by path, commit and blob, not copied). No data file is vendored, because none exists. The script checks the SHA-256 of `reference.json` and refuses a changed file. | not measured |
| 4 Pin the rules | Reused: `passive-rc-network`, `bioelectric-bistable-memory`, `public-goods-cost-benefit-ratio`, `public-goods-sharing-range`. New: `voltage-memory-public-goods` (`memory_state_orders_producer_share`): if the cost-to-benefit ratio rises strictly with voltage, the depolarized memory state of the bistable tissue holds strictly fewer producers at equilibrium than the hyperpolarized one, and flipping the memory can flip the game; plus `whole_population_group_no_gain` (sharing with the whole population costs each producer exactly its cost). `propose.mjs` without `--write`: status `candidate`, no reasons, standard axioms only, witness accepted, 8 of 8 mutated statements rejected. Not registered. | file compiled in about 1 min 45 s; dry run about 6 min (15:56Z to 16:02:07Z, machine loaded) |
| 5 Script | One self-contained program (1,385 lines): generated geometry, contact graph, passive RC by matrix exponential, cubic bistable by BDF with analytic Jacobian, the game with death-birth update on the graph and a well-mixed mode, H-cost, H-range and the null as named functions, the 17 criteria, command-line overrides for every parameter, seed 20261205. `--self-test`: 42 deterministic checks, 5 of them broken variants that must be rejected. | self-test 5 s |
| 6 Output and compare | `docs/media/spheroid-voltage-public-goods_comparison.png` (eight panels), `datasets/spheroid-voltage-public-goods/metrics.csv` (59 rows), `run_output.json`, `run.log`; `result.json` in the Delphi worktree. Not pre-registered, in the same folder: `posthoc_diagnostics.py` with its output `posthoc_diagnostics.json`, and `sensitivity_f0_1_run_output.json`. Command: `python models/2026-spheroid-voltage-public-goods.py` (default arguments). | 66 s on an idle machine, 77 s for the final run |
| 7 Dual-agent audit | run 2026-12-06, blind, by two assessors from other providers: `morphoeval/audits/2026-12-06-spheroid-voltage-public-goods-gpt-audit.yaml` (status inconclusive, partly-representative) and `morphoeval/audits/2026-12-06-spheroid-voltage-public-goods-gemini-audit.yaml` (status inconclusive, partly-representative); builder status inconclusive. Defects found are listed in the audits and are not fixed | — |
| 8 Measure | not run: needs two assessors from providers other than the builder's | — |
| 9 Write as claims | not run: needs two assessors from providers other than the builder's | — |
| 10 Sign and publish | not run: needs two assessors from providers other than the builder's | — |
| 11 Public record | not run: needs two assessors from providers other than the builder's | — |
| 12 Remediate | not run: needs two assessors from providers other than the builder's | — |

The step numbers are those of `models/README.md` in the Delphi worktree folded onto the loop's first six. The run was interrupted by a machine restart after the script was written and before it had produced any file; `/tmp` was wiped and the first Lean dry run's output was lost and redone.

## Pre-registered criteria and outcomes

13 pass, 4 fail, of 17. Every number below is simulated or a law prediction computed by the script.

| criterion | what came out | outcome |
| --- | --- | --- |
| V1 RC1 envelope | largest exit from [−70, −38] mV: 0 mV | **pass** |
| V2 RC2 mean decay | largest residual 1.4e-14 mV on the full graph, half the edges, and uncoupled | **pass** |
| V3 RC3 uncoupled rest | largest departure 0 mV over 825 cells | **pass** |
| V4 two cells | largest error against the closed form 1.4e-14 mV | **pass** |
| V5 bistable, same side | smallest distance kept from the threshold 3.0 mV over four cases | **pass** |
| V6 uniform states are rest states | largest drift 0 mV/s | **pass** |
| V7 broken variants flagged | one-directional coupling moves the mean off the RC2 curve by 0.0091 mV; the pre-registered margin was 0.01 mV. The injected current was flagged. | **fail** |
| G1 ratio law, location | well mixed, n = 30, N = 859. r = 0.005: simulated 0.977, law 0.806; r = 0.02: 0.753 against 0.727; r = 0.08: 0.591 against 0.595. Tolerance 0.05. | **fail** |
| G2 ratio law, order | gaps +0.224 and +0.162 (each needed 0.03) | **pass** |
| G3 volunteer, well mixed | n = 5: 0.2940 against 0.2929; n = 30: 0.0465 against 0.0467 | **pass** |
| G4 whole-graph identity | largest deviation 1.7e-17 over 100 configurations; producers lost in 3 of 3 runs | **pass** |
| S1 uniform voltage shifts the share | hyperpolarized 1.000, null 1.000, depolarized 0.720 (SE 0.014) | **pass** |
| S2 radial signature | rim-minus-core shift against the null: depolarized core +0.054 (needed +0.05; SE 0.007); depolarized rim −0.005 (needed −0.05) | **fail** |
| S3 range lowers the share on the graph | volunteer game: d = 1: 0.177; d = 2: 0; d = 3: 0. No fall from d = 2 to d = 3. | **fail** |
| S4 H-range dose response | κ = 0, 0.001, 0.01, 0.1, 1 gives d = 0, 0, 0, 1, 5 and shares 1, 1, 1, 0.177, 0 | **pass** |
| S5 pattern persistence | coupling off: no change in 20 s; κ = 1: every cell hyperpolarized from 0.1 s on | **pass** |
| S6 switches are clean | all four checks true | **pass** |

What the four failures are, as the pre-registration asks:

- **V7.** The pre-registered margin (0.01 mV) was set before anything was run and is missed by 0.0009 mV. The residual is about 9,000 times the 1e-6 mV tolerance of V2, so the RC2 check does reject this variant at its own tolerance; the self-test asserts that on a 260-cell spheroid. Reported as a fail.
- **G1.** Finite size, not an implementation defect found. At r = 0.005 the producers' disadvantage above the equilibrium is at most 0.005 in payoff, the population is 859 and there is no mutation: 9 of 10 runs lost every non-producer, 8 of them before the averaging window. Post hoc (not pre-registered): with 8,590 cells the share is 0.814 (residual +0.008, no run absorbed, 10 runs), with 85,900 cells 0.807 (+0.001, 3 runs).
- **S2.** The model does not make the two-sided radial prediction. With a depolarized rim, producers from the cheap core take over the rim as well (share 0.979; 4 of 5 runs lose every non-producer). The one side that passes does so by 0.004 with a standard error of 0.007. The radial signature is withdrawn as a consequence of H-cost at the pre-registered strength.
- **S3.** Shares at d = 2 and d = 3 are both exactly 0. Post hoc: at d = 2, 3, 5 and 13 the trajectories are identical in every run. The reason holds on any graph under this update rule: when a cell dies, a non-producer neighbour and a producer neighbour of it are at most two edges apart, so for d ≥ 2 the non-producer's group contains that producer and its payoff is 1 against the producer's 1 − c; the producer dynamics cannot depend on d. Stated and checked pathwise, not proved in Lean. "A longer range lowers the share further" is withdrawn beyond d = 2.

Per reading (`result.json`, `per_interpretation`; "model check" is against the criteria, never against cells): I-law mixed (G2 pass, G1 fail); I-range mixed (G3 pass, S3 fail); I-whole-graph supported; I-spatial-cost mixed (S1 pass, S2 fail); I-spatial-range supported; I-pattern supported. The biological status of every empirical reading is inconclusive.

## Deviations from the pre-registration

`prereg.json` and `model.md` are byte-identical to their commit. `result.json` lists six deviations:

1. Five line numbers cited in the committed `model.md` are off by one: three because the game texts were re-fetched (39, 43, 72 instead of 40, 44, 73 in `game-2013-monolayer-voronoi.txt`), two that were wrong when written (`generate_replay.py` line 156, `README.md` line 426 of the private library). The script and the reference files carry the correct numbers.
2. `reference.json` grew at step 3 with numbers from slices that finished after the pre-registration. None feeds a criterion.
3. The machine restart. The builder has no record of a run of the script before it.
4. The script was edited after its first complete run: the whole-graph check had evaluated 98 configurations while reporting 100 (now 100 evaluated, 102 drawn); figure layout; the pinned hash of the reference file. Every criterion and every simulated number of the final run equals the first run's (compared field by field against a copy of the first run's output kept in the Delphi model folder's `scratch/`, which that project's `.gitignore` excludes; the comparison's result is in `result.json`, deviation 4).
5. Post hoc diagnostics and one sensitivity run (f0 = 1) were added; they change no outcome.
6. Four defects of the pre-registration itself: V7's margin, the drift clause and the tie allowed in S1 (defects 7, 9 and 5 below), and the strict fall S3 expected beyond d = 2 (see S3 above).

## Defects the builder already knows about

1. **No specimen, and none of the two hypotheses has a measurement behind it.** Nothing here is evidence about a tumour.
2. **Absorbing states are reported as shares.** There is no mutation and the population is 859. In the null and in the hyperpolarized H-cost scenario producers take over in 5 of 5 runs (generations 104 to 414); in the volunteer game at d ≥ 2 they are lost in 5 of 5 runs by generation 36. Those numbers are end states of a finite stochastic process, not equilibria.
3. **The update rule is the builder's reading.** The paper's supplement was not available; fitness = payoff with baseline f0 = 0 and replacement by a neighbour in proportion to fitness are assumed. The paper reports coexistence on its network at the parameters of the null used here; this script's null loses every non-producer. Another builder's run record (`2026-12-05-archetti-igf2-public-goods-loop.md`, quoted, not re-verified) reports the same takeover for its death-birth variant. With f0 = 1 (one sensitivity run, not pre-registered) the same four criteria fail, the radial shifts shrink to +0.009 and 0.000, and the well-mixed depolarized share falls to 0.349 because five of ten runs lose their producers.
4. **Two update schemes.** The well-mixed mode replaces cells in one batch per generation with fitness from the start of the generation; the spatial mode updates one cell at a time.
5. **S1 passes through a tie.** Hyperpolarized and null are both 1.000; the criterion allowed equality. The model does not separate "hyperpolarized under H-cost" from "no voltage dependence" at these parameters.
6. **S4 passes on three points.** The response is d = 0 → 1 → at least 2; the fifth coupling factor's d = 5 is equivalent to d = 2 by the argument under S3.
7. **V7's margin** was guessed.
8. **Geometry.** Equal spheres relaxed from random points; residual overlap up to 10.4 % of a diameter; minimum degree 3; 34 cells in the seeded patch against 42 in the library's fixture; core and rim are halves of the cells by radius. Only one geometry and one seed family were run, with 5 runs per spatial scenario (the paper uses 10).
9. **The drift clause of the pre-registration** covers lost producers, not lost non-producers, so G1 is a fail as written; read symmetrically it would be inconclusive (13 pass, 3 fail, 1 inconclusive).
10. **The new Lean law is a join, not new mathematics**: part 4 of `public-goods-cost-benefit-ratio` applied to the two rest states of the cubic of `bioelectric-bistable-memory`. Existence of the equilibria is assumed in the statement (one instance is exhibited). The 8 mutants the dry run generated all sit on lines 158 to 160 of the file (the two drift conjuncts and the hypotheses of the third); the conclusion `xd < xh` and the fourth conjunct were not mutated. The English statement and the Lean statement were written by the same agent. No OpenResearch grounding run was made for this rule.
11. **H-range concerns junction-permeant goods only.** The growth factor of the source paper is a secreted protein and does not pass junctions. The measured cases of junctional sharing in spheroids found at step 3 are bicarbonate and lactate.
12. **The voltage states are illustrative.** −65 and −20 mV are the private library's values; both lie outside the −53 to −29 mV range of cell-line means measured by lifetime imaging (`cancer-vimaging-2019-lifetime-absolute-voltage-11`). Voltage is static in the game runs; the game never feeds back on voltage.
13. **`metrics.csv`** gives the outcome of the whole criterion on each row, so a row that meets its own part carries "fail" when another part of the same criterion fails (the injected-current row of V7, the two higher ratios of G1, the depolarized-core row of S2).
14. **The figure is ignored by this repository's `.gitignore`** (`*.png`, line 48); it needs `git add -f` to be committed.
15. **Post hoc diagnostics** ran once, on a loaded machine (1,653 s), with 3 runs at the largest population.

## Not established

That voltage changes the cost or the benefit of producing any growth factor; that coupling changes the sharing range of any growth factor; the sign or size of either; that the RC or the bistable model describes any tumour; that the update rule is the paper's; the equilibrium on the graph in general; that the Lean statement says what the English says; anything about a growing spheroid or a real tumour.
