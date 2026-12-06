# nowak-linear-process: the linear process of somatic evolution (steps 1–6 of the loop)

**Date:** 2026-12-05  
**Builder:** claude-fable-5-2 (Anthropic), builder only; nothing here is assessed, scored, signed or published  
**Script:** `models/2003-nowak-linear-process.py` (SHA-256 `27db9f277033166fd24252fa22be3e2a9be622d3a8de0e6f7b2cab105707663b`; untracked file on top of commit `d699b9617a29` of `feat/cancer-cell-cooperation-models`)  
**Source:** Nowak, Michor & Iwasa (2003) PNAS 100(25):14966–14969, doi:10.1073/pnas.2535419100 (no reuse licence: read, restated, not stored)  
**Model statement, pre-registration, result:** Delphi worktree, `claim-sources/cancer-cell-cooperation/models/nowak-linear-process/` (`model.md`, `prereg.json`, `result.json`); pre-registration commit `ad0b1e39909a208f6e3bb1070f0359a4f7b9e3bf` (2026-12-05T15:59:16+01:00)  
**Lean:** Delphi worktree, `claim-sources/cancer-cell-cooperation/lean/MoranFixation.lean` and `LinearProcess.lean` with their meta files; law ids `moran-fixation-probability` and `linear-process-cancels-selection`; dry run only, both `candidate`  
**Status:** `mixed`, and not by a clean application of the registered rule: see "Status" below.

Four words are kept apart: **measured** (a number printed in a source as its measurement or its inference from data), **assumed** (chosen by the paper or by the builder), **simulated** (output of this script), **proved** (accepted by Lean under stated hypotheses).

Three statements are kept apart. *A line with one stem cell cancels selection* is a theorem (I2), proved here as a finite-state statement. *Epithelial tissues are organized this way* is empirical (I4), and on the numbers found it is not true of colonic or small-intestinal crypts as stated. *This is why they are organized this way* is an evolutionary claim (I6) on which nothing in this model bears.

## The twelve steps

| step | what was done | time |
| --- | --- | --- |
| 1 Scout | Claims `cancer-policing-2003-linear-process-01/-02` and twelve related claim ids from the `policing`, `tissue` and `coop` slices (listed in `prereg.json`). Four open sources of measured crypt numbers were found by logged PubMed title queries (Baker 2014, Nicholson 2018, Ritsma 2014, Snippert 2014). The slices that finished later were checked after the restart: `clonal` gives one context number; there is no `niche` extraction; the other notes hold no crypt number. | first request 14:42:28Z, last scouting request 14:56:45Z |
| 2 Paper | The extraction holds the abstract only. The full text was read on the free PMC page and its four display equations from their images; Eqs. 1–4, the Moran and linear rules and Tables 1–3 are restated in `model.md` in the builder's words. Six interpretations (I1–I6). | not measured |
| (pre-registration) | `model.md` and `prereg.json` committed before any comparison: 17 criteria (A1–A10 simulation against formulas, B1–B3 the paper's tables, E1–E4 what the single-line premise requires of tissues). B1–B3 and E4 were declared not blind. | commit 14:59:16Z |
| 3 Formal source | `datasets/nowak-linear-process/`: `reference.json` (the paper's three tables as numbers; 17 measured or reported values each with n, kind and a locating phrase; context values; candidates), `SOURCES.json` (URL, time, bytes, SHA-256, licence of every file), two CC BY files stored under `sources/`, three files without a redistribution licence loaded from an untracked `cache/`. The script refuses a stored file whose SHA-256 has changed. `"specimens": "none found"`: every comparison is with a summary number stated in a paper. The four sources for E1–E3 were read after the commit (requests 14:59:31Z–14:59:51Z, repeated 15:56:46Z–15:56:55Z after the restart). | not measured |
| 4 Pin the rules | Two new Lean 4 modules, no `sorry`, axioms `propext`, `Classical.choice`, `Quot.sound`. `moran_fixation`: the recurrence with `x 0 = 0`, `x N = 1` has the closed form as its only solution on `0..N`; `(1 − r^-i)/(1 − r^-N)` for `r ≠ 1`, `i/N` for `r = 1`; above `1/N` for `r > 1`, below for `r < 1` (`N ≥ 2`); the limit `r → 1` as a separate lemma. `linear_process_cancels_selection`: for every sequence of dividing positions the stem's type never changes and after `N − 1` stem divisions the whole line carries it; for any division law in which the stem divides with positive probability the first-step equations have one solution, the stem indicator; a random mutant has value at most `1/N`, strictly below the Moran value for `r > 1`, `N > 1`. Dry run of `propose.mjs` without `--write`: both `candidate`, reasons `[]` and `[]`, mutants rejected 8/8 and 8/8. The script tests the pinned rules on its own output: 6/6 and 6/6 pass. | dry runs checked at 2026-12-05T16:07:54.119Z and 2026-12-05T16:09:32.428Z; each compile took minutes on a loaded machine (not timed) |
| 5 Script | One self-contained program (numpy, scipy, matplotlib; no import from another model): exact values, vectorised simulations of the Moran chain, the line, the line with premature death, both with mutation, the two-hit processes and the stem-pool variant; an exact enumeration of 4-cell compartments that uses the same step functions as the simulators; every parameter on the command line; seed 2003. `--self-test`: `[self-test] All 26 checks passed (seed 2003; Lean-pinned rules of moran-fixation-probability and linear-process-cancels-selection tested; 2 broken variants failed as they must)` | self-test about 4 s |
| 6 Output and compare | `docs/media/nowak-linear-process_comparison.png` (six panels), `datasets/nowak-linear-process/metrics.csv` (126 rows), `run_output.json`, `run.log`; `result.json` in the Delphi worktree. Command: `python models/2003-nowak-linear-process.py`, no options. | full run 542 s (A6 183 s, A9 285 s); an earlier identical run took about twice as long on the loaded machine |
| 7 Dual-agent audit | run 2026-12-06, blind, by two assessors from other providers: `morphoeval/audits/2026-12-06-nowak-linear-process-gpt-audit.yaml` (status inconclusive, partly-representative) and `morphoeval/audits/2026-12-06-nowak-linear-process-gemini-audit.yaml` (status mixed, partly-representative); builder status mixed. Defects found are listed in the audits and are not fixed | — |
| 8 Measure | not run: needs two assessors from providers other than the builder's | — |
| 9 Write as claims | not run: needs two assessors from providers other than the builder's | — |
| 10 Sign and publish | not run: needs two assessors from providers other than the builder's | — |
| 11 Public record | not run: needs two assessors from providers other than the builder's | — |
| 12 Remediate | not run: needs two assessors from providers other than the builder's | — |

The run was interrupted by a machine restart between the pre-registration and the end of step 4; working copies kept under `/tmp` were lost and the sources were fetched again. Per-step wall-clock was therefore not measured; the times above are those of the request log, the commit, the dry-run output and the script.

## Pre-registered criteria and outcomes

Internal and table criteria (A1–B3): 12/13 passed. Premise criteria (E1–E4): 0/4 supported, 4/4 refuted (the builder's registered hypothesis H-emp expected these to be refuted).

| criterion | what came out | cells | outcome |
| --- | --- | --- | --- |
| A1 | Moran fixation probability, 200000 runs per cell, against the proved closed form; smallest binomial p 0.0241 | 10/10 cells | **pass** |
| A2 | Moran mean steps to fixation within 4 SE of the exact value; not evaluated (fewer than 100 fixations): [{'r': 0.5, 'N': 20, 'fixations': 0}] | 9/9 cells | **pass** |
| A3 | linear process: 24000/24000 runs from the stem position fixed, 0/336000 from any other position (360000 runs, r from 0.5 to 100) | 12/12 cells | **pass** |
| A4 | linear mean steps to fixation from the stem within 4 SE of the sum formula | 12/12 cells | **pass** |
| A5 | linear, uniformly random start: r=0.5, N=10: 0.10002 (1/N = 0.1); r=1, N=10: 0.09902 (1/N = 0.1); r=2, N=10: 0.09935 (1/N = 0.1); r=0.5, N=20: 0.04968 (1/N = 0.05); r=1, N=20: 0.04918 (1/N = 0.05); r=2, N=20: 0.04979 (1/N = 0.05) | 6/6 cells | **pass** |
| A6 | one-hit accumulation factor (u assumed): linear r=0.8: 0.489 vs 0.500; moran r=0.8: 0.293 vs 0.301; linear r=1: 0.511 vs 0.500; moran r=1: 1.015 vs 1.000; linear r=1.2: 0.502 vs 0.500; moran r=1.2: 1.919 vs 1.988; linear r=2: 0.499 vs 0.500; moran r=2: 4.886 vs 5.005 | 8/8 cells | **pass** |
| A7 | Eq. 1 (premature death of mutants) against configuration-level simulation: N=10, a2N=0.2: 0.9110 vs 0.9110; N=10, a2N=1: 0.5847 vs 0.5822; N=10, a2N=2: 0.2740 vs 0.2732; N=20, a2N=0.2: 0.9076 vs 0.9055; N=20, a2N=1: 0.5482 vs 0.5445; N=20, a2N=2: 0.1905 vs 0.1889 | 6/6 cells | **pass** |
| A8 | high-death limit: simulated 0.50346 vs Moran 0.50049 (tolerance 0.02502) | 1/1 cells | **pass** |
| A9 | two hits, enlarged rates (assumed): linear: 0.1525 vs Eq. 4 0.1548 (tolerance 0.0155); moran: 0.0944 vs Eq. 3, first branch 0.0909 (tolerance 0.0091) | 2/2 cells | **pass** |
| A10 | stem-pool variant (assumed rule): r=1: 0/30000 fixations from line positions, pool 0.19926 vs 0.20000; r=2: 0/30000 fixations from line positions, pool 0.51456 vs 0.51613 | 2/2 cells | **pass** |
| B1 | Table 1 recomputed to the printed digits (not blind); the cell r = 0.5, N = 20, rendered '10' on the page, is reported separately and not counted | 11/11 cells | **pass** |
| B2 | Table 2 recomputed to the printed digits | 16/16 cells | **pass** |
| B3 | Table 3 within 1 percent (not blind); outside: 'linear tau0=10', printed 1, computed 0.8167 (it rounds to the printed digit) | 4/5 cells | **fail** |
| E1 | stem cells per crypt; premise needs fewer than 2: baker2014-stem-number 5 to 6; nicholson2018-stem-number 7 to 7; ritsma2014-stem-number 8 to 16; listed, not counted: snippert2014-stem-number | 0/3 counted items compatible with the premise | **premise refuted** |
| E2 | clone fates: K-ras clone survival 0.65 against a derived 0.13 to 0.1625 for wild type (loss 0.8375 to 0.87); STAG2 replacement probability 0.99 (interval 0.8 to 0.99) against 0.5 if neutral | 0/2 counted items compatible with the premise | **premise refuted** |
| E3 | time for a clone to fill a human colonic crypt: the line gives 7.48 to 8.87 days (tau from the paper); measured median 2301 days (259 times the upper end). A value of 21 days, stated by one source as the implication of another's rate, lies inside the supported band; it is not a measured time and is not counted | 0/1 counted items compatible with the premise | **premise refuted** |
| E4 | single-gene clone share in normal oesophagus against the bound u t/(2 tau_0) = 0.00128 (threshold 0.0128; u from the paper): TP53 0.05 to 0.1 (reported by a review); TP53 0.15 to 0.3 (reported by a review); NOTCH1 0.81 to 0.81 (measured) | 0/3 counted items compatible with the premise | **premise refuted** |

Exploratory, **not registered and not counted** (X1): with the mutation rate of a neutral mark measured in human colon (4.44e-06 per mitosis, Nicholson 2018) and the paper's `tau_0` = 1 day, the line's rate `u/(2 tau_0)` is 0.000811 per crypt per year; the measured rate at which crypts become wholly marked is 5.85e-06, a factor 139 lower. `tau_0` has not been measured in human colon, so this number says how far the paper's parameter is from what a line would need, not that the crypt is or is not a line.

## Status

By interpretation: I1 `supported`, I2 `supported`, I3 `mixed` (simulations pass; one table entry fails as registered), I4 `refuted` (the premise, on all four criteria), I5 `supported` (the simulation follows the builder's own formula; no evidence about crypts), I6 not testable.

Reported as 'mixed'. The registered rule does not cover what happened: I1 and I2 are supported and I4 is refuted on all four of its criteria, which is the registered case for 'mixed'; but I3 is not cleanly supported, because one of its seven criteria (B3) failed on one table entry. The registered rule makes I3 'refuted' only through a failure of A6 to A9 (none failed) and says of B1 to B3 only that a failed entry fails its criterion. A stricter reading, in which any failed criterion of I3 makes I3 refuted, gives the overall status 'refuted'. The builder does not choose between them beyond reporting 'mixed' and recording the gap as a deviation; this is for the assessors. Script's own wording: NOT covered by the registered rule (I1 to I3 are neither all supported nor any refuted): reported as mixed, and recorded as a deviation

## What several stem cells replacing each other do to the premise (I5)

With N_s stem cells replacing each other in a pool that feeds the lines, mutants in the lines are still washed out (A10: no fixation from any line position), but a mutant in the pool fixes with the Moran probability for a population of N_s. Selection is no longer cancelled: it is confined to a population of N_s instead of N. A random mutant among the N cells fixes with probability (N_s/N) rho_Moran(r, N_s), which exceeds 1/N for r > 1 and is below the well-mixed value for N cells only while N_s < N. The paper's rate u/(2 tau_0), independent of fitness, becomes a rate that rises with fitness up to N_s times the neutral one. 'supported' here means only that the simulation follows the formula derived from the assumed rule; it is not evidence about crypts.

## Defects the builder already knows about

1. **B3 was registered with a tolerance it could not meet.** A 1 percent criterion was set on an entry the paper prints as one digit ('1', computed 0.8167). The builder had what was needed to see this at registration and did not. Reported as failed, not rescued.
2. **The registered status rule has a gap** (I3 neither supported nor refuted). `mixed` is the builder's reading; the stricter reading gives `refuted`.
3. **Hand values in `prereg.json` differ from the script's in the last digits:** T3-moran-N1000: stated 23539, recomputed 23539.56; T3-moran-N10000-1-exp: stated 179167, recomputed 179165.09. The first means that Eq. 3 with a 365.25-day year does not round to the printed Table 3 entry for N = 1000 (one unit off); the paper's own convention for a year is not stated.
4. **`prereg.json` says no full text of the E1–E3 sources had been fetched at registration.** The lookup tool requested the complete PMC XML of the four papers before the commit to read identifiers and licence; only those, the title and a word count of the abstract were shown to the builder. Read: no. Fetched as bytes: yes.
5. **B1–B3 and E4 were not blind**, and the E thresholds were chosen by a builder who expected the premise to fail (stated as hypothesis H-emp in `prereg.json`). E1–E4 are tests of a premise the builder expected to be false; passing a bar set by someone who knows roughly where the numbers lie is weak evidence.
6. **E1–E3 rest on the sources' model-based inferences.** A number of functional stem cells is inferred from clone data under a drift model with several stem cells; no raw clone counts were re-analysed (none are in the PMC XML). Snippert 2014 takes its stem-cell number from Ritsma 2014 and is not counted.
7. **E2's 'loss of wild-type clones' is derived** (K-ras clone survival divided by the stated factor of advantage), not printed by the source as one number.
8. **E3 compares a flush time built on `tau` = 1 day (the paper's value) with human data**, and a context value (about 3 weeks, an implication one paper draws from another's rate) points the other way. Mouse was not evaluated.
9. **E4 treats a share of tissue (TP53) and a share of samples (NOTCH1, 70 of 86) as a share of compartments**, and uses the paper's `u`; oesophageal epithelium is not made of crypts, so what a 'compartment' is there is an assumption. The TP53 shares are stated with citations in the introduction of the claim's source paper; they were not measured there.
10. **Lean:** the statements are a recurrence and a path-wise lemma, not statements about a probability measure on trajectories; that the unique solution of the first-step equations is the fixation probability of the chain is standard and is not proved here. Times to fixation, premature death (Eqs. 1, 2) and the two-hit formulas (Eqs. 3, 4) are not in Lean. The registry's mutation test flips at most 8 relations. No assessor has checked that the Lean says what the English says.
11. **The simulations of rates use enlarged mutation rates** (A6, A9); they test the form of the formulas, not their values at 1e-7. Eq. 3's tunnelling branch is evaluated, not simulated. `model.md` section 4 describes these rates as '1e-3 to 1e-2' while the registered values are those of `prereg.json`.
12. **A1 is one test per cell at p ≥ 0.001 over 10 cells**; the smallest p was 0.0241. No correction for multiple cells was registered.
13. **Figure:** in panel (e) the marker of a source that gives a range is drawn at the middle of the range, which is not a reported value; panel (f) mixes a time and three shares on one logarithmic axis.
14. **Sources:** Baker 2014 (CC BY-NC-ND), Ritsma 2014 (author manuscript) and the Nowak 2003 page are not stored; the PMC page of the paper is generated on request and its SHA-256 changed between two fetches of the same length, so a reader's fresh copy will be reported as 'not used' and the recorded table values used instead.
15. **Not done:** OpenResearch grounding of the claims (role A2); any assessment; any commit in MorphoLib. MorphoLib's `.gitignore` ignores `*.png`, so the figure needs `git add -f` when these files are committed.

## Files

- MorphoLib (untracked): `models/2003-nowak-linear-process.py`; `datasets/nowak-linear-process/` (`reference.json`, `SOURCES.json`, `sources/` 2 files, `cache/` not in git, `metrics.csv`, `run_output.json`, `run.log`); `docs/media/nowak-linear-process_comparison.png`; this file.
- Delphi worktree: `claim-sources/cancer-cell-cooperation/models/nowak-linear-process/` (`model.md` and `prereg.json` committed; `result.json`; `scratch/` not in git); `claim-sources/cancer-cell-cooperation/lean/MoranFixation.lean`, `LinearProcess.lean`, `moran-fixation.meta.json`, `linear-process.meta.json`.
