# The Cost of Agency · Morpholib locality experiment

[Paper](Cost-of-Agency.pdf) · [Protocol frozen before main trials](https://github.com/fractastical/morpholib/blob/cf3f9f7c07df35250571ebabec19e03bc294bed5/sorting-morphogenesis/locality/PROTOCOL.md) · [Results](summary.csv) · [Paired intervals](contrasts.csv)

The question: which behavior requires long-range information, and which depends on the time scale used to score it? This is a controlled scheduling experiment, not a reproduction of OS timing. In 720 input/schedule combinations, A/B/C commit digests agreed and D agreed with the coordinate control E. For distinct 48-key Selection without freezes the C:B mean packet ratio was 20.28. Observe the very same C runs after each primitive rather than after each transaction and mean DG changes from 3.672 to 0.024. D changes Selection, not just its transport.

## Reproduce in this directory

Use a clean copy to avoid overwriting the reference CSVs. Tested CPython 3.11.14, NumPy 2.4.6, Linux, Lean 4.19.0 (Std only). Python assertions must be enabled. Dependencies are declared in requirements.txt. Fetch needs internet; upstream sources are not redistributed. Review the upstream revision in fetch.py before running it. No project server or credentials needed.

```sh
python3 fetch.py                  # verify pinned upstream SHA-256 digests
python3 verify.py                 # checks included tables + replays seed 0
python3 run.py                    # six workers, produces runs.csv
python3 analyse.py                # summary.csv, contrasts.csv
OPENBLAS_NUM_THREADS=1 python3 supplementary.py # native.csv, ce.csv
python3 replay.py                 # independently reduce all 90 S0 C traces; example.csv
python3 verify.py
lean Locality.lean                # compare output to axioms.txt
tectonic Cost-of-Agency.tex        # typeset the fixed manuscript
```

## Inspect a run

`python3 -c "from run import *; print(paired((48,0,'S0')))"` prints all five modes. The corresponding example.csv has the initial state then every elementary C exchange. Keep row zero and rows marked commit to get the coarse trace. Seed 0 gives 231 transpositions, 5,417 elementary swaps and 60,514 frames. DG is 2.66667 on commits and 0.02551 on primitives. `trace` hashes activation position, post-activation cursor at that position and swap flag, plus all (key, kind, frozen, cursor) fields after each committed swap. Identical duplicate occupants aren't distinguished. CPU-dependent elapsed seconds are not part of the digest. Use the same Python and NumPy versions for replay; the supplementary OS threads are intentionally nondeterministic. The paper is a fixed account of the archived outputs, not rewritten on rerun.

## Data dictionary

- B/I/S followed by 0 or 2 = homogeneous Bubble/Insertion/Selection with that many frozen identities. M1/M4 = balanced Bubble/Selection with key multiplicity 1/4. All 30 seeds per size and case retained. Keys start at 1. Values, labels, freezes, activations and side draws use separate Python Random streams with offsets 0,1000,2000,3000,4000. Values and labels use independent shuffles. No new random side is drawn by the actors. The harness supplies a fair side each activation, including idle ones.
- A = unchanged upstream move methods with controlled activation, instrumentation, disabled visualization and a supplied Bubble draw; no update hook. B = direct RPC. C = adjacent RPC and routed transposition. D = unindexed sites, local left compare-exchange replaces Selection. E = indexed control using D's policy and C's prefix logic. These are synchronous simulated actors, not concurrent processes. D has oriented ports and can detect missing neighbors; its immutable occupant has an unused zero cursor. The harness knows the length, stops the run, and never supplies the ordering or neighbor values to policies. Frozen sites relay normally; frozen occupants never initiate.
- `success` is sorted at commit or initialization. `residual` is final adjacent descents. `steps` includes no-ops. `commits` counts successful logical transpositions, `swaps` elementary exchanges. `reads/writes` count A indexed list operations (including built-in decision probes; not list iteration, snapshots or harness). `messages/bits` count B–E link frames and modeled bits; `max_span` is the longest single link used. Blank is inapplicable. `dg/micro_dg` use committed/elementary exchanges starting with initial error. `final/peak` are label aggregation divided by n, including initial state for peak; interpret for mixtures only. `seconds` includes Python observation overhead. summary.csv averages numeric outcomes by case, size and architecture. contrasts.csv uses seed-paired bootstrap resampling within size (generator seed 7101, same resample indices for every contrast); marginal intervals, not familywise tests.
- `ce.csv` is exhaustive permutation intervention, not estimated from trajectories. `native.csv` uses one bounded OS worker per identity, 12n activation slots each, a start barrier and yields, not the upstream infinite loop. It does not stop at first sort. Neither table is pooled with the main trials.

## Communication model

Each synchronous RPC costs two fixed 64-bit logical frames, including returns and empty acknowledgments. A sufficient padded layout is 4 opcode bits, 8 each for link source and destination (unused on unaddressed ports), 8 for a route target, 8 for key, 8 for cursor, 2 for kind, 1 for freeze and 1 for certificate validity, 16 reserved. Serialized calls need no transaction ID. This is an accounting model, not actual socket serialization. No telemetry, setup, global scheduling, termination detection, process memory or energy included. B's direct link has unit cost regardless of distance. C's Selection target probe at distance d takes 2d frames. A successful walk adds 2(2d−1) exchange frames and 2(d−1) relay frames. On each return the caller restores the intermediate occupant with an adjacent swap. C/D/E Insertion prefix costs 2p frames at index p plus two for the neighbor comparison if enabled and two for an exchange if taken. B can exit its scan early. No caching, compression, pipelining or parallel interleaving. This is not a lower bound.

Lean verifies the specified abstract rules only; it does not certify Python, the scheduler, the data or timing. See the paper for exact theorem scope and limitations.
