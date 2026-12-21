# Towards an Operational Test of Agency

[Paper](Dietz-Fields.pdf) · [Selective investigation protocol](https://github.com/fractastical/morpholib/blob/0930838e10b3febd1373ef857465e40fd456b0e1/agency-test/Acquisition.md) · [Paired results](effects.csv)

Can a system learn which source is worth consulting? Offer a free cue, two priced sources and optional verification. Reverse their reliability without warning. Test source choice, verification and net value separately. The experiment validates behavioral contrasts in known programs, not an agency detector for arbitrary systems. Four Lights motivates the problem; the autonomous sorting comparator is one application.

## Primary experiment

Run `python3 investigate.py` then `python3 test_investigate.py` in this directory with NumPy installed (see below). No live API is used. `investigation.csv` has 64 seeds per policy and task, `effects.csv` gives means, matched differences and percentile intervals, `investigation-trace.csv` gives the first lamp seed. Prices in traces are hundredths of one point. Channel 0 is A, 1 is B, blank is no inquiry; code 2 denotes an exact Bubble read, not a noisy source. Early and late are fractions of purchases on trials 257–320 and 449–512 that used the useful source. Undefined rates are blank. Costs apply to reads and checks, not movements. The test harness reconstructs the hidden bit from correctness only after a choice. The informed reference receives the reliable channel index, never the target bit before purchase. `probes.csv` toggles price and flips the report with history fixed. `frozen.csv` is an exploratory post-reversal comparison, produced by the test script: mean net return and useful-channel fraction over the second half with and without continuing updates. This control was not in the prospective design. Simulation seeds use offsets 100000 (lamp), 200000 (sorting) and 300000 (shuffling); paired bootstrap generator seed 158.

## Supplementary pilot: Dietz–Fields Four Lights

[Study PDF](Dietz-Fields.pdf) · [Four Lights](https://bioelectricity.net/great-debates#four-lights) · [Frozen protocol and Lean proofs](https://github.com/fractastical/morpholib/tree/927cd4f36ab9a2c8f09c1ac6412820e445831a04/agency-test)

What can a blinking lamp tell us about its source? This module combines a constructive non-identifiability result, a small signal pilot, controlled simulations and an exact four-state calculation. It does not score minds or test live humans. The direct-wire control succeeds perfectly at transmitting fresh external bits. A fixed tracker also transmits nearly a bit per trial even when it is wrong about half the time on a new task.

## Reproduce the archived run

From this directory in a clean copy (CSV files are overwritten), use Python 3.11, NumPy 2.4.6, Lean 4.19.0 (Std), and optionally Tectonic. Keep assertions enabled. No network needed for the simulations once dependencies and Lean are installed. The included archive preserves the repository-relative path to the Bubble actor implementation. Check its SHA-256 before use.

```sh
sha256sum -c SHA256SUMS
lean Replay.lean > /tmp/df-axioms && diff -u axioms.txt /tmp/df-axioms
python3 passive.py
python3 active.py
python3 causal.py
python3 checks.py
python3 investigate.py
python3 test_investigate.py
sha256sum -c SHA256SUMS
tectonic Dietz-Fields.tex # optional, fixed manuscript; PDF metadata can vary
```

## Connect to Four Lights

`python3 collect.py fresh.jsonl` calls the public [documented API](https://bioelectricity.net/api/openapi.yaml), not a leaderboard. It creates a new file exclusively. Allow at most one batch per minute (eight requests plus up to two physical-provider retries on 503). Errors other than 503 stop collection. Check that every category has two records before comparing. The API is not deterministic; an unavailable source stays missing. No synthetic quantum fallback. Use `python3 passive.py fresh.jsonl` in a scratch copy, since this replaces the passive and guess tables. The checks intentionally target the archived data, not future network calls. `collect.samples` also accepts individual labeled API JSON responses with the same sampling settings. No recording IDs, score submissions, or personal metadata are required.

`signals.jsonl` is the sampled public API output from 20 December 2026: binary strings at 0,200,...,119800 ms and method descriptions, without recording IDs or raw press timings. The two human requests returned the exact same sampled sequence. The quantum labels are provider provenance, not independent hardware validation. Respect the source site's terms for reuse of recordings; the software license does not relicense third-party material.

## Tables and implementation choices

* `passive.csv`: source, replicate (seed 0 reference / 1 query, not an API seed), stride, exact sampled repeat and hash, then marginal entropy H, first-order conditional entropy H1, adjacent mutual information MI and scaled LZ76 phrase count LZ. The hash covers one byte per bit. Each stride starts at sample zero. Synthetic sources use one output per tick. Rule 30 uses the central cell of a 101-cell periodic line. Bubble uses the swap indicator from 600 random position/side activations on 48 shuffled keys. Fixed and adaptive see fair cue pairs and an identity-to-XOR switch halfway. `guesses.csv` gives independent nearest labels, not a permutation-constrained assignment. Ties split credit. No fitted thresholds. Use API and all scopes separately.
* `active.csv`: seed, policy, phase, first 16 / last 64 / overall mean correctness, one-step restoration conditional on a correct output being flipped (opportunities), fraction of actions changing when each cue is toggled separately, and cue-to-action transfer in bits. A blank is not applicable. Outputs are binary commands that overwrite the actuator. The identity feedback command simplifies to copying x. No claim of identifying feedback from this behavior. The adaptive table is keyed by (x,z), begins with x and updates only from correctness. All policies see the same cue sequence. Random and replay recovery probes use the next tape entry without advancing the main clock; probes are not independent. No active experiment uses a recorded visitor as a live agent.
* `hidden.csv`: one independent reset per policy, access and seed. Uniform hidden target bits, informative versus independent sensor, no target disclosure before action except via that channel. The wire simply copies the sensor. `intervals.csv`: marginal percentile intervals on per-seed means and paired differences (seed indices resampled together). Python Random offsets 1000 through 5000 for x, z, noise, replay and disturbances; 6000 through 9000 for hidden bits, sham, noise and replay. Replay is a stored independent identity response, distribution-matched to the target stream but not aligned with it. Cues are pseudorandom; novelty means unavailable to the policy, not unknowable to the experimenter.
* `causal.csv`: exact normalized effectiveness for four intervention kernels and two projections. No inference from the downloaded traces. `Replay.lean` proves finite replay and opposite continuations, not the Python programs or the existence of agency. `checks.py` exercises sampling, replay, complexity, information, interventions, projection and summary checks.
