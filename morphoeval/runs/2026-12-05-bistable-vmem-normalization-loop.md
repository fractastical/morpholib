# MorphoEval loop record: `2026-12-05-bistable-vmem-normalization-loop`

- **Target simulation:** `bistable-vmem-normalization` (`models/2016-chernet-bistable-vmem-normalization.py`)
- **Question:** can electrical coupling to polarized neighbours pull a depolarized patch of cells back to the
  polarized state (normalization without killing), and when does the patch recruit its neighbours instead?
- **Primary sources:** Chernet et al. 2016 (optogenetic suppression and normalization of KRAS-induced tumour-like
  structures in *Xenopus*, doi:10.18632/oncotarget.8036, CC BY, vendored); Chernet et al. 2014 (long-range gap
  junctional signalling, vendored, CC BY); Chernet and Levin 2013 (doi:10.1242/dmm.010835, read and cited, not
  copied); Law and Levin 2015 (doi:10.1186/s12976-015-0019-9). Parameter values of the cubic are the illustration
  of the private anatomical-compiler library (commit `50fbfb13eb9a27e01b14547c4613d8ed47e811eb`), method reuse
  only, nothing copied.
- **Builder:** one agent (Anthropic model). **Assessors:** none yet.
- **Completed steps:** `6 / 12` (Tier A only). Tier B is not the builder's.
- **Pre-registration:** `delphisci-cancer` commit `f6fe803179351927db368edc37178a2e0955336d`
  (2026-12-05T15:55:31+01:00), before any simulation ran.
- **Status by the pre-registered rule:** `mixed`. Empirical criteria: 3 of 7 pass (E1 pass, E2 inconclusive,
  E3 pass, E4 fail, E5 fail, E6 fail, E7 pass). Verification criteria: 8 of 9 pass (V10 fails). Other: O1 and X1
  pass (2 of 2); D1 recorded.
- **Telemetry:** token counts were not measured. Times are file modification times (CET) and the durations the
  script printed; a machine restart interrupted the run between 16:02 and 16:56.

## The twelve steps

| # | Tier | Step | Status | What was done | Time |
|---:|:---:|---|---|---|---|
| 1 | A | Scout | done | 13 claims of the extraction chosen (2016 optogenetics, 2014 gap junctions, 2013 hyperpolarization, 2011 depolarization); 10 logged lookups through `build/q.py` (`searches/model-bistable-vmem-normalization.jsonl`); specimens looked for and **none found** (no per-embryo counts, no images with a reuse licence carrying voltages). | lookups 15:48 to 15:50; one refetch 16:59 |
| 2 | A | Paper | done | `model.md`: six readings (I1 to I6), the cubic on a graph, rules R0 to R3, stated bounds S1 to S4, front theory T1 to T4, the intervention, two voltage calibrations, what is not established. Then `prereg.json` and its commit. | `model.md` 15:53; commit 15:55:31 |
| 3 | A | Formal source | done | `datasets/bistable-vmem-normalization/reference.json` (every compared number with value, unit, n, source line and kind), `SOURCES.json` (URL, retrieval time, bytes, SHA-256, licence), two CC BY texts vendored under `sources/` and checked by SHA-256 in the script. `"specimens": "none found"`. No synthetic series is presented as data. | 17:04 to 17:10 |
| 4 | A | Pin the rules | done | Reused: registry law `bioelectric-bistable-memory` (basin invariance, R0). New: `claim-sources/cancer-cell-cooperation/lean/BistableNormalization.lean` (491 lines, Mathlib only, 18 theorems including the headline `neighbour_normalization_law` and the witness; no `sorry`), law id `bistable-vmem-neighbour-normalization`. Dry run of `lean/registry/propose.mjs` **without `--write`**: status `candidate`, reasons `[]`, axioms `propext`, `Classical.choice`, `Quot.sound`, 8 of 8 mutants rejected. Nothing was written to the registry. | Lean file 15:57 to 16:00; dry run 17:19:05 to 17:27:54 (529 s) |
| 5 | A | Script | done | One self-contained program, 2073 lines, every parameter a command-line option with its status (`--params`), seed 20261205. `--self-test`: 21 of 21 checks, including the Lean-pinned rules and a broken variant (coupling with the wrong sign) that fails 4 of 6 rule tests as required. | written by 17:13; self-test first passed 17:16 |
| 6 | A | Output and compare | done | Eight stages (`--stage`), then `--report`: `datasets/bistable-vmem-normalization/metrics.csv`, `study.json`, `stages/*.json`, `docs/media/bistable-vmem-normalization_comparison.png`, and `result.json` in the Delphi worktree. | stages: v4ball 167 s, drive 571 s, posthoc 748 s, ensemble 1092 s (3 processes), verify 1437 s, run side by side 17:19 to 17:43; reach, precedent and document a few seconds each at 17:16; report 5 s |
| 7 | B | Dual-agent audit | run 2026-12-06, blind, by two assessors from other providers: `morphoeval/audits/2026-12-06-bistable-vmem-normalization-gpt-audit.yaml` (status mixed, partly-representative) and `morphoeval/audits/2026-12-06-bistable-vmem-normalization-gemini-audit.yaml` (status mixed, partly-representative); builder status mixed. Defects found are listed in the audits and are not fixed | | |
| 8 | B | Measure | not run: needs two assessors from providers other than the builder's | | |
| 9 | B | Write as claims | not run: needs two assessors from providers other than the builder's | | |
| 10 | B | Sign and publish | not run: needs two assessors from providers other than the builder's | | |
| 11 | B | Public record | not run: needs two assessors from providers other than the builder's | | |
| 12 | B | Remediate | not run: needs two assessors from providers other than the builder's | | |

## Outcome of every pre-registered criterion

All simulated values are outputs of the script; all references are theory, proved rules, or numbers from the texts.

| criterion | what | reference | simulated | outcome |
|---|---|---|---|---|
| V1 | front speed on the ring, d = 16, a = 0.30, 0.40, 0.60, 0.70 | `sqrt(d/2)(1-2a)`, within 5% | worst relative error 0.0008 | pass |
| V2 | fronts that advance the shallower well, 30 cases | 0 | 0 (30 moving, 0 pinned) | pass |
| V4 | critical patch radius, 4 sheet and 2 ball cases; slope of log n_c on log d | eikonal estimate within 30%; slope in [0.8, 1.2] | ratios 1.151, 1.153, 1.037, 1.038, 1.017, 0.943; slope 1.001 | pass |
| V5 | n_c/N at 64 times the base coupling | a within 0.02 | 0.3005, 0.5112, 0.7005 | pass |
| V6 | sampled states leaving a basin (rule R0) | 0 | 0 of 11344 locked samples (17062 samples) | pass |
| V7 | smallest normalizing drive along the coupling grid; uncoupled limit | non-increasing; 1.00 j_sn within 2% | 1.0, then 0 at the seven larger couplings; 1.008 | pass |
| V8 | clamp thresholds 2% either side, 12 cases | proved rule R1 | 12 of 12 | pass |
| V9 | all-to-all coupling above the bound: only uniform states (9 settings, 50 starts each); 3 two-cell checks | proved rule R3 | 9 of 9 and 3 of 3 | pass |
| V10 | single depolarized cell 'persists' at 0.99 of the pinning bound, 9 cases | all 9 | 8 of 9 in the class 'persists'; the cell is not normalized in 9 of 9; ring, a = 0.30 ends 'spread' | **fail** |
| O1 | relapse boundary under a lasting depolarizing drive | `-f(u_minus)` within 2% | off by 0.10% in each of 3 | pass |
| X1 | 258 seeded cells at the library's coupling, cells above threshold at 0.8 s | 0 (the private library's simulation) | 0 (N = 935 here, 859 there) | pass |
| E1 | stimulus never raises the share of surviving patches; lowers it somewhere at j_B | measured direction | 0 raised; lowered at 19 of 19 evaluable grid points (of 64) | pass |
| E2 | relative reduction of incidence at j_B, median | 0.32 (band 0.16 to 0.48) and 32/35 (band 0.457 to 1.0) | 1.0: inside the second band, outside the first | inconclusive |
| E3 | some established patch normalized at j_B; monotone in amplitude | measured direction | 18 grid points; 0 non-monotone patches | pass |
| E4 | share of established patches normalized at j_B, median | 0.31 (band 0.155 to 0.465) | 1.0 (96 of 110 patches over the grid) | **fail** |
| E5 | less coupling gives fewer surviving patches (48 interior grid points) | measured direction (2014) | agrees 0, opposes 19, flat 29 | **fail** |
| E6 | distance at which a depolarized source is felt (below 1 mV) | at least 98 cell diameters | 42 | **fail** |
| E7 | suppression at j_B at lowest coupling against the library's coupling | difference at most 0.05 | 1.000 (n = 10) against 1.000 (n = 1), after the pre-registered substitution | pass |
| D1 | what the 2016 text says on persistence and cell death | project's reading: silent on both | 0 lines with a cell-death term; 0 with a persistence term | recorded |

## Defects the builder already knows about

1. **No specimen.** There is no per-embryo table and no voltage image to compare with. Every empirical comparison is
   with a percentage or a distance stated in a text. The 2016 text gives no sample sizes for its three comparisons.
2. **Every absolute parameter is assumed.** The cubic, the three voltages (−65, −42, −20 mV), the conductance, the
   coupling, the time scale and the stimulus amplitude have no measurement behind them in these cells. The only
   measured voltages are two differences (11 mV and 19.4 mV, n = 5 each, 2013 paper), and the 19.4 mV was measured
   for a different protein (GlyR-F99A) than the two opsins of 2016. The list is in `reference.json`
   (`assumed_because_no_measured_value_exists`) and in `--params`.
3. **V10 failed, and the fault is in the stated theory S2, not in the tolerance.** The bound was derived for the
   depolarized cell alone and applied to the whole state. On the ring at a = 0.30 the single cell recruits its
   neighbours and the tissue ends depolarized. The sentence in `model.md` ("then, by monotonicity, no patch is
   normalized") still holds in all 9 cases; the coded check asked for more.
4. **E1 and E3 are weak.** A hyperpolarizing drive cannot raise a cell's voltage in a cooperative system, so the
   measured direction is reproduced by construction and would be by a model with no coupling at all.
5. **E2 and E4 have no predictive content at j_B.** The drive that reproduces 19.4 mV in calibration B is about
   240 times the saddle-node drive, so every stimulated cell flips on its own and the simulated share is 1. The
   patch-size ensemble (ten sizes, equal weights) is an assumption, so a simulated "incidence" is a share of an
   arbitrary list, not a rate in embryos.
6. **E7 passes trivially and after substitution.** At the library's coupling no control patch survives at
   a = 23/45, so the comparison is between `d_base 4^-6` and `d_base 4^-5` (a factor of 4, one surviving patch).
7. **At the library's assumed point (a = 23/45, d = d_base) no patch of the ensemble survives without a stimulus**,
   up to 256 of 935 cells. E1 to E4 are evaluable at 19 of 64 grid points only, all at weak coupling or a < 1/2.
   A model that makes a tumour-like patch impossible at its own default values cannot explain why the measured
   structures exist; a lasting drive from the oncogene (reported as O1 and `lasting_drive_in_patch`) is the
   untested alternative.
8. **Geometry.** The spheroid is a close-packed ball of 935 cells; an embryo is not. The radius-16 ball of V4 has a
   free boundary a few front widths from the largest patch. E6 is one-dimensional, where a perturbation reaches
   further than in two or three dimensions, so the failure of E6 is if anything understated.
9. **D1 is a text search with fixed terms plus a reading by the builder.** One fixed term ("stage 45") missed the
   text's "stages 45–47"; terms were added and are labelled as added.
10. **The Lean statement and its English statement were written by the same agent.** The proofs compile and the
    mutants are rejected, but nobody from another provider has checked that the theorem says what the English
    says (role A9). R3 is about existence of mixed equilibria under all-to-all coupling, not about lattices and not
    about convergence.
11. **Report code was edited after the stages ran** (notes, the E7 substitution wording, the summary of the Lean dry
    run, two figure labels); the stage code was not. Both script hashes are in `result.json`, and the first report
    is kept in the Delphi `scratch/` folder: outcomes and numbers are identical.
12. **P1 is post hoc** (comparison with Carvalho 2021, a different model) and enters nothing.
13. **Numerics.** Outcomes are classified from the final state of a stiff integration with a stationarity
    tolerance of 1e-7; 0 of 1357 ensemble runs were unresolved. The V4 bisection on the ball stops at 1% in n.
14. **Nothing was committed in MorphoLib** (the builder may not), so the provenance is a SHA-256 of the script, not
    a commit of the script.

## What the run does not establish

That these cells are bistable; that the measured suppression and normalization act through coupling to neighbours
(the model's coupling predictions fail E5 and E6); any effect size; that the normalized state lasted in the embryos
(the model's durability is a theorem about the model; the 2016 text reports scoring at stages 45–47 and nothing
about the tissue between the end of the light and scoring); whether cells died (no cell is removed in the model, so
it cannot speak to selective killing, and the text reports no cell-death measurement); anything about mammals.
