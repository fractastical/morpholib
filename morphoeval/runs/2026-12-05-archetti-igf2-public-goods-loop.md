# archetti-igf2-public-goods: the IGF-II public goods game, well-mixed and on a Voronoi graph (steps 1–6 of the loop)

**Date:** 2026-12-05  
**Builder:** claude-fable-5-2 (Anthropic), builder only; nothing here is assessed, scored, signed or published  
**Script:** `models/2015-archetti-igf2-public-goods.py` (SHA-256 `513058d94089b97f66e5e71fb1f2d3ce6407e1f618198a7b7d93e9d9ee53f8dc`; untracked file on top of commit `d699b9617a29` of `feat/cancer-cell-cooperation-models`)  
**Model statement, pre-registration, result:** Delphi worktree, `claim-sources/cancer-cell-cooperation/models/archetti-igf2-public-goods/` (`model.md`, `prereg.json`, `result.json`); pre-registration commit `6fa7979449e59d47ea9a92eb75a87e99440a533f` (2026-12-05T14:52:14Z)  
**Lean:** four registered laws reused; one new module, `claim-sources/cancer-cell-cooperation/lean/PublicGoodsGrowthPeak.lean` with `public-goods-growth-peak.meta.json` (Delphi worktree), law id `public-goods-growth-peak`, dry run only  
**Source:** Archetti, Ferraro & Christofori (2015) PNAS 112(6):1833–1838, doi:10.1073/pnas.1414653112, PMC4330744. No reuse licence: read and restated; none of its text or figures is in either repository.  
**Status by the pre-registered rule:** `mixed` (reading A `supported`, reading B `mixed`, reading C `mixed`).

Four words are kept apart: **measured** (here only as values the builder read off the paper's figures, each with an assumed reading error), **assumed** (a value or rule chosen by the authors for a figure, or by the builder), **simulated** / **computed** (output of this script), **proved** (accepted by Lean under a named hypothesis).

Two statements are kept apart throughout. "The game has these equilibria" follows from the definitions and is what the Lean laws and reading A are about. "These cells play this game" is empirical and is what reading B is about; it rests on figure readings, because no raw data are deposited.

## The twelve steps

| step | what was done | time |
| --- | --- | --- |
| 1 Scout | Ten claim ids from the `game` slice (four of the 2015 paper, six of Archetti 2013), listed in `prereg.json`. `notes/game.md` sections 5 and 7 were read; the other slices' notes named after the restart (`vmodels`, `voltage`, `coupling`, `spheroid`, `growthlaws`, `invasionmodels`, `mechanics`, `calcium`, `acid`, `nanotubes`) were searched for this paper and hold no number this model uses. Line numbers cited from `inputs/text/game-2013-monolayer-voronoi.txt` were rechecked after the re-fetch (39 and 43, not 40 and 44). Nine outside requests are logged in `searches/model-archetti-igf-public-goods.jsonl`; page, supplement and figure downloads are in `SOURCES.json`. | first request 14:42:40Z |
| 2 Paper | `model.md`: three readings (A the game's equilibria, B the cells, C the spatial simulation), every equation with its place in the paper or SI, every parameter labelled paper or assumed, falsifiers. The paper prints no dynamical equation; the replicator form is a modelling statement made here. Main text and SI describe different update rules; the SI's rule is the pre-registered primary one. `prereg.json` committed before any figure was opened. | commit 14:52:14Z |
| 3 Formal source | `datasets/archetti-igf2-public-goods/`: `SOURCES.json` (PMC page, PMC XML, SI PDF and five figure bitmaps with URL, retrieval time, bytes, SHA-256; the raw-data check and its answer, "None found"), `digitise.py` (reads Fig. S1, 1A, 2, 3B, 3C, 4A, 4C, 5C, 5D from the cached files after checking each SHA-256), `reference.json` (SHA-256 `5d38e2a8729adc2a…`; every reading with pixel coordinates and reading error), `render.swift` (renders the SI pages with PDFKit). The cached paper files are in `cache/`, git-ignored, never to be committed. No specimen exists for this model. | — |
| 4 Pin the rules | Reused: `public-goods-invasion-conditions`, `public-goods-threshold-coexistence`, `public-goods-cost-benefit-ratio`, `public-goods-sharing-range`. New, because none of the four says anything about the level of mean fitness: `public-goods-growth-peak` (`growth_peaks_at_mixed_frequency`). Under the named hypothesis `CostlySaturatingGood` ((m+1)(b(m+1) − b(m)) < c and c < b(m+1) − b(0)) there is a producer frequency strictly between 0 and 1 where mean fitness is at least as high as at every frequency and strictly higher than with producers only and than with non-producers only. No `sorry`; axioms `propext`, `Classical.choice`, `Quot.sound`. `propose.mjs` without `--write`: `candidate`, reasons `[]`, 7 of 7 mutants rejected, witness `theorem witness : Nonempty Instance`. Output kept in `models/archetti-igf2-public-goods/scratch/propose-dry-run.json`. Nothing was written to `lean/registry/`. | Lean build 53.6 s (4 min 6 s on a second build with the machine loaded); dry run 3 min 31 s |
| 5 Script | One self-contained program: benefit function, binomial fitnesses, rest points and stability for any parameters (`--mode wellmixed`), finite-population gradient, mean fitness, the graph on a sphere, three update rules (`--mode spatial`), each of the five laws tested on the script's own output, a deliberately broken variant that the tests must reject, SHA-256 guard on `reference.json`. `--self-test`: `SELF-TEST PASSED: 25/25 checks passed` | self-test 5.3 s of CPU |
| 6 Output and compare | `docs/media/archetti-igf2-public-goods_comparison.png` (six panels), `datasets/archetti-igf2-public-goods/metrics.csv` (62 rows), `datasets/archetti-igf2-public-goods/spatial_runs.json` (170 runs); `result.json` in the Delphi worktree. Command: `python models/2015-archetti-igf2-public-goods.py --mode compare --result <Delphi>/…/result.json`, seed 20151833. | 189.9 s (law tests 13.5 s, figure comparisons 124.1 s, 170 spatial runs 48.6 s on 4 workers) |
| 7 Dual-agent audit | run 2026-12-06, blind, by two assessors from other providers: `morphoeval/audits/2026-12-06-archetti-igf2-public-goods-gpt-audit.yaml` (status mixed, partly-representative) and `morphoeval/audits/2026-12-06-archetti-igf2-public-goods-gemini-audit.yaml` (status mixed, partly-representative); builder status mixed. Defects found are listed in the audits and are not fixed | — |
| 8 Measure | not run: needs two assessors from providers other than the builder's | — |
| 9 Write as claims | not run: needs two assessors from providers other than the builder's | — |
| 10 Sign and publish | not run: needs two assessors from providers other than the builder's | — |
| 11 Public record | not run: needs two assessors from providers other than the builder's | — |
| 12 Remediate | not run: needs two assessors from providers other than the builder's | — |

Wall-clock per step was measured only where a time is given. The run was interrupted by a machine restart during step 3; the first downloads and digitising scripts, kept in `/tmp`, were lost and redone (same SHA-256 for every downloaded file).

## Pre-registered criteria and outcomes

Counted criteria: 10 pass, 2 fail, 1 inconclusive, of 13. B7 is a calibration that the pre-registration excludes from the status; it came out inconclusive.

| criterion | what came out | outcome |
| --- | --- | --- |
| A1 | Law tests on the script's output at the 13 legend parameter sets: invasion 60/60, coexistence 10/10, cost–benefit ratio 29/29, sharing range 54/54. (New law, not part of A1: 26/26.) | **pass** |
| A2 | At h = 0.2, s = 30, c = 0.2, n = 10: one unstable and one stable interior rest point, computed 0.0533 and 0.3061; read off the circles of Fig. 4A 0.068 and 0.311; residuals −0.015 and −0.005 (tolerance 0.03) | **pass** |
| A3 | Computed mean-fitness peak at x = 0.578; read off Fig. 4A 0.574 (centre of a flat top, 0.517 to 0.631; single highest pixel 0.543); residual 0.004 (tolerance 0.05) | **pass** |
| B1 | Fig. 3C, 110 conditions: no serum level shows +, −, + or more than two sign changes; 9 of 10 serum levels have three or more clearly signed conditions. At 0 of 10 serum levels are a clear rise and a clear fall both read. | **pass** |
| B2 | 0 violating pairs of 495; 103 pairs clearly positive at the lower serum and clearly negative at the higher. The set of initial frequencies where +/+ clearly rises shrinks from 9 of 11 (1 % and 2 % FBS) to 4 of 11 (5 %) to none (6 % to 10 %). | **pass** |
| B3 | Fig. 2. The pre-registered inconclusive clause applies: single trajectories cannot be told apart (26 end runs resolved, 18 assigned to a seeding ratio by colour). On what can be read, 5 % FBS meets the three conditions (ends 0.347 to 0.727 from starts 0.123 to 0.907; ratio of ranges 0.485, interval from the reading error 0.41 to 0.56, threshold 0.5); at 10 % all fall, at 1 % all rise. | **inconclusive** |
| B4 | Hill exponent of −/− growth against IGF-II concentration (Fig. S1, 7 points): best fit 0.70; bootstrap 2.5 % to 97.5 %: 0.34 to 8.37; 33 % of 2,000 resamples above 1. Both the fail clause (best fit at or below 1) and the inconclusive clause (interval contains 1) hold; see deviation 5. | **fail** |
| B5 | Fig. 1A medians: +/+ minus −/− without IGF-II 4.32; −/− minus +/+ at 50 ng/mL 4.62; reading error 0.33 | **pass** |
| B6 | Fig. 4C: highest mean growth rate 4.68 at a +/+ fraction of 0.41 (11 fractions); 0.99 at the lowest fraction, 1.84 at the highest; reading error 0.16 | **pass** |
| B7 (not counted) | Calibration at h = 0.2, s = 10, n = 30: fitted costs non-decreasing with serum but four of ten at the lower bound, so not strictly increasing; RMSE 0.064 against a limit of 0.04. "Ordered, poor fit". | **inconclusive** |
| C1 | d = 3, c = 0.02, h = 0.5, s = 20: both types present in 10 of 10 runs; mean producer fraction 0.619 | **pass** |
| C2 | Producer fraction falls with d at all four costs, no reversal; at c = 0.02, d = 1 minus d = 3 is 0.231 (two standard errors 0.012) | **pass** |
| C3 | Producer fraction falls with c at all three ranges, no rise | **pass** |
| C4 | 4 of 13 simulated means within 0.10 of the value read off Fig. 5C or 5D. The simulated fraction is higher than the paper's at d = 2 and d = 3 (by 0.09 to 0.50). The paper states parameters only for panel B, so each comparison assumes panel B's parameters. | **fail** |

Per reading: A `supported` (3 pass of 3); B `mixed` (4 pass, 1 fail, 1 inconclusive, of 6); C `mixed` (3 pass, 1 fail, of 4). Overall `mixed`. If B4 were read as inconclusive instead of fail, reading B would be `inconclusive` and the overall status still `mixed`.

Reported but not criteria:

- The gain curve drawn in Fig. 3B is not the curve of the Fig. 3 legend values (h = 0.2, s = 10, n = 30): RMSE 0.154 against a reading error of 0.008, legend maximum 0.085 against a drawn maximum of 0.326. It is close to s = 30, n = 10 (RMSE 0.025; best on a grid n = 9, s = 31, RMSE 0.011), as if s and n were exchanged in the legend. This is a reading of a drawing, not a statement about the authors' code.
- Spatial sensitivity at d = 3, c = 0.02 (10 runs each): imitation rule 0.435; death-birth rule as implemented here 1.000, producers fix in 10 of 10 runs; 1 % non-producers at the start 0.727; 50 % at the start 0.617; 80 % at the start 0.000, producers lost in 10 of 10 runs.

## Deviations from the pre-registration

`prereg.json` is unchanged since its commit. `result.json` lists 14 deviations; the ones that bear on an outcome:

1. Analysis A says Fig. 3 gives no cost. Fig. 3B draws three cost levels. No effect on A1 to A3.
2. Added, not pre-registered: the Fig. 3B curve against the legend parameters (the finding above).
3. A3: the read peak is the centre of the flat top of the drawn curve, with its half-width as reading error. The reading was recorded in `reference.json` before the comparison was run; the residual against the single highest pixel (0.035) is given beside it and is also inside the tolerance.
4. B3: evaluated on runs of line pixels, not single trajectories, and for that reason reported as inconclusive under the pre-registered clause.
5. B4: the fail clause and the inconclusive clause of the pre-registration can both hold and it does not say which wins. The script reports fail. This is a defect of the pre-registration.
6. B4: the drawn SD is used as the uncertainty of each mean, since the number of replicates is not stated.
7. C4: the caption gives no parameters for panels C and D of Fig. 5; panel B's are assumed, and columns 2, 5 and 9 of the nine columns of panel D stand for c = 0.02, 0.05 and 0.1. Reading error of a colour cell 0.05.
8. `model.md` was edited after the commit in one place (the two line numbers above); not committed.
9. The search log is `searches/model-archetti-igf-public-goods.jsonl`: `build/q.py` rejects a slice name with a digit.

## Defects the builder already knows about

1. **Every measured value is a figure reading by the builder.** No second reader checked `reference.json`. The raw competition data are not deposited (checked: PMC page, SI, Europe PMC data links, DataCite, Dryad, Zenodo; Kimmel et al. 2019 reuse the data without an accession).
2. **B1 is weaker than the game's prediction.** The game predicts a fall at both ends and a rise between. As registered, B1 only rules out the opposite pattern, and at no serum level were a clear rise and a clear fall both read. The evidence for the threshold at low producer frequency is therefore not in Fig. 3C as read here.
3. **B4 tests sigmoidality on a linear concentration axis and assumes concentration proportional to producer fraction.** The paper plots a log axis. The fit has 7 points and 4 parameters, and its interval is wide.
4. **A2 and A3 compare the script with the paper's own drawings.** They show the script reproduces the authors' curves at the Fig. 4A legend values, nothing about cells. The computed growth peak (0.578, at illustrative parameters) is not compared with the measured one (highest mean at 0.41); B6 tests only that the measured peak is interior.
5. **The spatial simulation does not reproduce the paper's numbers** (C4: 4 of 13). The starting number of non-producers, the choice of neighbour, the constant M = 1 + c and the normalisation of the benefit on groups of unequal size are assumed.
6. **Death-birth updating, as the main text names it, gives fixation of producers here**, not coexistence. The pre-registered primary rule is the SI's stochastic replacement rule. Either the builder's reading of death-birth (fitness = payoff + c) differs from the authors', or the authors' figures come from the SI rule. Not resolved.
7. **B7 does not fit.** At 1 % to 4 % FBS the fitted cost goes to the lower bound: producers rise there at high frequencies too, where the model's gain is close to zero.
8. **The new law is an existence statement.** It does not say where the peak lies, that it is unique, or that any dynamics reach it. Its witness is a step game, not the logistic. Its hypothesis holds at all 13 legend parameter sets (computed), and was not measured in cells. It is a dry-run candidate: not in the registry, the MCP tools or the static API.
9. **The law tests in the script are numerical checks** of its own output against the theorems' conclusions at sampled frequencies. They are not proofs.
10. **Reproducing the readings needs the cached files.** An assessor must download the five figures and the SI PDF again (URLs and SHA-256 in `SOURCES.json`) into `datasets/archetti-igf2-public-goods/cache/`; `render.swift` needs macOS. `python models/2015-archetti-igf2-public-goods.py --mode compare` needs only `reference.json`.
11. `docs/media/archetti-igf2-public-goods_comparison.png` is matched by `*.png` in MorphoLib's `.gitignore`; it needs `git add -f` to be committed.
12. The simulation loop is plain Python (no numba in the environment). One run of 1,000,000 rounds takes about 1 s for the stochastic rule and about 2 s for death-birth.

## What this does not establish

- That IGF-II producers and non-producers coexist in a tumour in an animal or a patient: the measurements are two cell lines in a dish in one laboratory.
- The values of c, h, s and n for these cells: none was measured.
- That serum changes only the cost-to-benefit ratio.
- That any criterion passed on figure readings would survive a re-analysis of the raw data.
- That the spatial simulation is the authors' implementation.
- Convergence of any dynamics: the Lean laws are about the sign of the fitness difference and the level of mean fitness.
- Anything about therapy or relapse (claim `cancer-game-2015-igf2-public-goods-04` is not tested).
- That the new Lean statement says what its English says: no assessor from another provider has read it.
