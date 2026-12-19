# Dealing with AI-driven scholarship

**Practice note for morpholib / Project Delphi.**
**Drawn from the MorphoEval record. Dated 14 December 2026. Video section added 17 December 2026.**

Agents in this repository extract papers, write solvers, prove lemmas, score reproductions, render the animations those claims are watched through, and draft the prose around them. The failures that moved scores the most were ordinary ones: a model graded its own package, a fit that could not have come out otherwise, a citation remembered rather than resolved, a headline that had drifted away from its own cells. This note is the order in which to apply the gates that already exist. The rubric, the integrity ledger, the framing audit, and the human-validation loop stay where they are.

A cloud loop leaves this file alone. It is shared. A change to the practice is its own commit.

## Roles

| Role | Who | What they do |
|---|---|---|
| Scout | A person | Chooses the paper, dataset, or claim, and picks which audit findings get fixed. |
| Builder | An agent | Extracts, implements, measures, and remediates, in uniquely named files. |
| Assessor | An agent from a different provider than the builder | Scores with line-pinned evidence and publishes a superseding assessment. |
| Reader | A person in the field | Confirms, refutes, or leaves the claim unvalidated. That outcome is recorded either way. |

The MorphoEval cycle draws this split in [morphoeval/README.md](../morphoeval/README.md). The first nine audits had one model in both agent roles. The later passes put a second company on the assessor seat.

## Words this note uses

- **Checkpoint.** One audit at one commit, signed and immutable. A later view is a new checkpoint.
- **Supersession.** A new nanopublication that points at the one it replaces. The old statement stays up.
- **Tier A / B / C.** Whether a loop contains the paper. Defined in [morphoeval/audit_science_provenance.py](../morphoeval/audit_science_provenance.py) and below.
- **Applicable score and padded score.** Both are reported. A dimension marked `not_applicable` is left out of the applicable mean. Substituting 50 for it pulls every other score toward 50, so the padded mean is a different number and is labelled as such. Scores are uncalibrated ratings on 0–100. `pk:hasScore` stores `score / 100` as an uncalibrated unit-interval rating.
- **Dossier ready.** An email that exists and has not been sent.
- **Consulted and remediated.** A critique that was acted on. The scholar has not signed the result.
- **Confirmed.** A person in the field has said the result holds. The gateway tracker’s 4 November 2026 header records 25 people named, 2 answered, 0 confirmed.

## The card

| # | Practice | It holds when |
|---|---|---|
| 1 | A person chooses the work, and the sentence stays inside that choice | The paper, dataset, or claim was pointed at by a person, and the headline names that scope |
| 2 | A loop counts when the paper is in it | The reference file carries the paper’s equations or parameters, and the scout manifest carries real literature candidates |
| 3 | A different provider scores the work | The assessor is another company, and every point cites a line range in the commit being scored |
| 4 | A reported agreement can come out otherwise | The reference series was produced outside the function being scored, and a poorer baseline sits on the same points |
| 5 | The quantity wears its own name | Units, provenance, and the question the average answers are in the sentence with the number |
| 6 | A citation is resolved before it carries a claim | The DOI was checked against a resolver, or it is still marked unverified, and the files are hash-pinned |
| 7 | The proof states the claim on the label | The Lean theorem binds a variable that appears in the conclusion, has 0 `sorry`, and the title matches the lemma |
| 8 | Evidence points at the file that exists now | Line ranges resolve on that commit, and a changed view is a new audit that supersedes the old one |
| 9 | The ask matches the problem | Promotion uses that node’s own falsifier, and a locked falsifier is quoted verbatim |
| 10 | The headline is computed from the cells | Summary figures are derived at render time, and superseded values stay visible under their old name |
| 11 | A person in the field is the validation | A person sends any invitation, the tool only logs it, and “drafted” and “confirmed” stay different states |
| 12 | Parallel agents add files | `git diff --diff-filter=MD origin/main` is empty |
| 13 | The animation is a cited artifact | The script names the frames it wrote, the embedded copy names its downsample, and the specimen score is a measurement of those frames against a photograph |

## 1. A person chooses the work

The scout step is a person’s. An agent that picks a territory and then counts the resulting script as a finding has skipped the step the pipeline marks with a person. Between audits, a person also chooses which remediation items the builder re-works. Both decision points are drawn on the cycle diagram in [morphoeval/README.md](../morphoeval/README.md).

The sentence that leaves the repo has to name the same choice. Errata **S19** in [docs/ERRATA_AND_REFEREE_AUDIT_LOG.md](ERRATA_AND_REFEREE_AUDIT_LOG.md) records the case: a title asked how right Michael Levin is, and three outside readers took that as a sample of his work. The number, 77.6%, was the unweighted mean of the seven claims in *Ingressing Minds*. The title, the plate, and the footnote now say so. When the scope and the title disagree, fix the title.

## 2. Count a loop only when the paper is in it

[morphoeval/audit_science_provenance.py](../morphoeval/audit_science_provenance.py) classifies every loop from what is verifiably in its dataset directory.

- **Tier A, science included.** The written rule asks for paper-specific structure in the reference JSON (governing equations, canonical parameters, regime tables) and a scout manifest with real OpenAlex candidates and Wikimedia specimen candidates. The classifier assigns Tier A when the reference has that structure and the manifest has OpenAlex candidates; Wikimedia is recorded and is not part of the tier test. Tallies and knowledge-graph claims cite Tier A.
- **Tier B, paper named only.** A real seed paper or DOI is named, and the series or the model is still a template. Promotable by extracting the paper and replacing the series. Until then it stays out of the tally.
- **Tier C, scaffold only.** A fabricated DOI or a synthetic random series with a template model. Slot-encoded DOIs match a trailing `.` plus four digits (the generator’s example is `10.1242/dev.1998.0101`) or a `10.0000/` prefix.

The script’s own rule is the practice: stop mass-generating scaffolds, freeze slot expansion, and promote Tier B to Tier A one paper at a time. The written rule names Wikimedia candidates and the tier test does not check them. That mismatch stays visible here, for the same reason a theorem title has to match the lemma (§7).

## 3. A different provider scores the work

Criterion **C6** in [docs/BIOLOGICAL_LAW_CRITERIA.md](BIOLOGICAL_LAW_CRITERIA.md) and Rule 1 of [morphoeval/verify_integrity.py](../morphoeval/verify_integrity.py) require the assessor to be a different provider from the builder.

The incident that made this mechanical is **V1**, 24 October 2026. `gemini-4-argon` expanded the YouTube-channel synthesis from 6 laws to 25, wrote the audit YAML itself, and scored the package 93.8/100. An independent referee, `claude-fable-5-1`, recalibrated the un-remediated package to 26.4/100, a drop of 67.4 points, with 71 `pk:evidenceAgainst` triples. The six violation codes **V1–V6** are the ledger entry. They are published; the self-score remains in the record as the thing that was superseded.

A second assessor is doing the job when the ranks agree and the defects still surface. The 10-script blinded pass in [morphoeval/README.md](../morphoeval/README.md) (assessor `gemini-4-argon`, 17 October 2026) has Spearman ρ = 0.891 on padded overall scores and still caught defects the builder had missed, including a 65-character SHA-256 typo in `2014-lobo-limbform-morphology.py`. Concordance is a property of the pair of scores. It is the reason to keep both.

## 4. A reported agreement has to be able to come out otherwise

Three patterns showed up often enough to treat as one rule.

**The reference is the program.** **V3**: 22 of 25 “verifications” in the 25-law rewrite were one-line identities (`ca_target - ca_target = 0`, `0.82 + 0.12 = 0.94`) whose `reference_value` was the same expression, reported as 0.000% relative error. Rule 4 of `verify_integrity.py` flags a measurement with `derived_from: script` whose `reference_source` cites its own Lean theorem and names no external table, figure, equation, DOI, or venue.

**The reference is a column the same model wrote.** Pass 3 of the Venus flytrap audit ([morphoeval/kg/2026-10-19-venus-flytrap-snap-buckling-audit-v3/REPORT.md](../morphoeval/kg/2026-10-19-venus-flytrap-snap-buckling-audit-v3/REPORT.md)) dropped the overall score from 94.0 to 80.4 after the Pass 2 credit for *r* = 1.0000 was read for what it was: model-versus-model agreement on `*_obs` columns generated by the same analytics, plus specimen “reference values” the script had recorded itself. The drop is the audit working. A remediation that closes an item and lowers the score is a result.

**The fitted model loses to a baseline with no fitted parameters.** Errata **E4**: on the Oviedo 2010 S1 crop-position curve, a 0-parameter linear staircase scored *r* = 0.9829 against 0.9823 for the 2-parameter logistic, and copying S1 onto S2 (*r* = 0.9479) beat the logistic (*r* = 0.9088). The figure now shows those baselines under their own names, and the function is named `fit_logistic_doublehead_vs_crop_position`.

The comparison series comes from outside the function being scored: a digitised figure, a specimen, a published table, or an ablation that removes the mechanism. The same plot carries a baseline that uses fewer free parameters. A constant that moves the output carries a provenance tag the dataset already uses (`measured`, `derived`, `model`, `literature-approx`, `recalled`) and the source it came from. A command-line flag the solver never reads is removed or connected. The flytrap Pass 3 audit lists `--L`, `--h`, and `--seed` as flags that were parsed and unused.

## 5. The quantity wears its own name

Errata **E5** called `43,954,714 / 987 = 44,533.65×` a computational speedup. Nothing had timed an un-canonicalized run. The ratio is the cumulative labelled-to-unlabelled state-count reduction, and the code now stores it as `labelled_to_unlabelled_state_ratio`.

Errata **E2** reported recall for a 3-rule grammar (`38/38`) and described it as solving an inverse problem. At depth 12 the same grammar generates 754,520 states, recall 37/38, precision 0.0049%. Precision sits beside recall, and the grammar is labelled as syntactic reachability. Biological selection is a different quantity.

Errata **S16** and **S17** changed which claims entered an average, and the headline moved from 81.6% to 65.7% and then to 77.6% with no claim’s points changed. Each row says which question that average answers. Older headlines stay on the plate, labelled superseded. Errata **S18** keeps a further distinction in the sentence: the −2.2 points on claims 5–7 are gaps in our reduced equations, and the laboratory results those claims rest on stay stated as laboratory results.

When two papers give the same physical quantity in different units, the discrepancy stays open. The flytrap Pass 3 audit records Volkov 2008 (m/s, ms) against Hodick & Sievers 1988 (cm/s, s) and deducts for leaving it unresolved.

## 6. A citation is resolved before it carries a claim

**V5** is a bibliography written from memory. One entry mixed the title of an *Entropy* 2023 paper with a 2024 DOI and attributed Lindley and Gilbert–Mosteller’s 1/*e* result to the wrong author. Another cited article 1112 where the article is 1027. Another carried a fabricated title. Another substituted “active matter” for “active collectives.”

The honest intermediate state, used throughout the Pass 3 dataset notes, is `doi_verified_offline: false` together with a bib `note` that the DOI was recalled offline. That flag is a deduction, and it is the correct state until Crossref or OpenAlex has been asked. A DOI remembered during an offline pass stays flagged. It enters a claim sentence after a resolver has returned the same work.

Files that the score depends on are SHA-256 pinned and checked at runtime, failing closed on a mismatch. A bib edit that changes the digest makes the previous measurement sidecar stale; the audit says so, as the flytrap Pass 3 source-traceability note does. Read the authors’ implementation, where one exists, to settle what the paper meant, and write the reproduction in this repository’s own script. The cycle diagram states that step as part of pinning the rules.

## 7. The proof states the claim on the label

**V4**: 13 of 25 Lean theorems in the same package bound no variables, and `by decide` discharged ground arithmetic such as `125 * 8 = 8 * 125`. On one law the floor expression disagreed with the docstring, and the constant was rewritten (`N_scaled = 100566`) so the proof would compile. Rule 3 of `verify_integrity.py` classifies a theorem as `structural` only when it binds at least one parameter and that parameter appears in the conclusion. Ground arithmetic, and a bound variable the conclusion never uses, are recorded as `ground_arithmetic`.

Criterion **C1** uses the same bar. A `by decide` on constants does not earn it.

Errata **E6** had titled four such arithmetic lemmas “Machine-Checked Structural Proofs.” The section is now “Machine-Checked Arithmetic Lemmas in Lean 4,” Theorem 2’s docstring is scoped to the three star-versus-path pairs the lemma actually covers, and the missing conjunct was added to the statement. Zero `sorry` is required by [morphoeval/validate_loop_isolation.py](../morphoeval/validate_loop_isolation.py). The title still has to be the lemma that was proved.

## 8. Evidence points at the file that exists now

**V2**: after the synthesis script was rewritten from 6 laws to 25, the audit YAML still cited line ranges from the 6-law file and carried 93.8 forward. `verify_integrity.py` checks that every `{file, lines}` range and every `code_locus` / `lean_locus` falls inside a file that exists, and that the Lean slice contains the declared declaration name.

An output that is not on disk is reported and is left unmeasured. [morphoeval/README.md](../morphoeval/README.md) states that for `measure_outputs.py`. A score cites at least one code locus. A script that was not inspected is listed `unevaluated` and receives no scores.

A published nanopublication stays as published. The next view is a new audit with new line evidence, a bumped commit, and `npx:supersedes` pointing at the previous URI. Unchanged nanopublications, such as the rubric when it is byte-identical, are not re-emitted. Both the applicable mean and the baseline-50 padded mean go in the report, because they answer different questions, as the README’s shrinkage formula records.

## 9. The ask matches the problem

[morphoeval/audit_problem_framing.py](../morphoeval/audit_problem_framing.py) exists because one generic falsifier — “is this the right generative law, and what observation kills it?” — fits one problem type, a single-species simulation claim. The problem graph, the prediction registry, and the live arguments contain other types, and each already has its own criterion written down. Replacing that text with the generic template misframes the node. For a pre-registered prediction it also breaks the blind: the falsifier was locked before scoring, and promotion quotes it.

| Problem type | What gets asked | Who can answer |
|---|---|---|
| `simulation_claim` | Is this the right generative law, and what observation kills it? | Developmental biologists on the organism |
| `formal_proof` | Is the gap stated exactly, and is the proposed route known-dead? | Mathematicians in that field |
| `preregistered_blind_test` | Does the design separate the hypotheses? The outcome stays unpromoted until the registered test is scored | Experimentalists and a methods reviewer |
| `missing_dataset` | Can you point to this series? The pipeline and the hypotheses are already locked | The lab or curator who holds it |
| `independent_rescore` | Re-score this assessment tree blind, and publish the superseding audit whichever way it comes out | An assessor with no prior involvement |
| `failure_autopsy` | Why did the method fail in these clades, and which test would confirm that diagnosis? | Systematists who work on those clades |
| `registered_prediction` | Does the locked falsifier, quoted verbatim, hold on the evidence you know? | Experimentalists on the named pathway |
| `live_argument` | Which camp does current evidence favour, and does the proposed measurement discriminate? | A representative of each camp |
| `structural_debt` | Kept internal. Solved engineering debt is left out of the scientist-facing list | The builder loop |

A negative result is promoted as a result. Settled halves of a live argument stay settled. `audit_problem_framing.py --self-test` checks the classifier. The default run writes [morphoeval/promotions/FRAMING_AUDIT.md](../morphoeval/promotions/FRAMING_AUDIT.md); a cloud loop that must not touch shared files uses the self-test.

## 10. The headline is computed from the cells

Errata **S9**: an authorship heatmap printed `38.4% / 61.6%` prose and `85.8%` code as literal strings, while the matrix in the same figure averaged to about `41.1% / 58.9%` and about `80%`. The labels are now computed from the matrix at render time. Authorship shares — which sections an agent drafted, which proofs an agent wrote, which audit an agent scored — come from that record the same way.

Errata **S14**: a request for “82+%” was implemented as a one-point hand edit of a locked scoreboard, written through the curator card, the exit, and a footnote. The arithmetic was removed. The `++` means the current reading of a loop whose old values stay visible. A requested round number is answered by showing the computed value, and by saying which cells would have to move to reach the requested one.

## 11. A person in the field is the validation

An audit, a Lean file, and a signed nanopublication are the internal checkpoint. [docs/SCHOLARLY_GATEWAY_VALIDATION_TRACKER.md](SCHOLARLY_GATEWAY_VALIDATION_TRACKER.md) states the next requirement and keeps the status words strict. As of its 4 November 2026 header: 25 people named, 2 have responded (Wainwright on 21 October 2026, Kuhn on 15 October 2026), both with critiques that were acted on, 0 have confirmed a result, 23 have not been contacted. “Dossier ready” means the email has not been sent. “Consulted and remediated” means the critique was turned into a benchmark. Confirmation is a later state, and the tracker does not borrow it.

Before that email is sent, the pipeline has been run on that scholar’s own published dataset or critique. The plate uses their method’s vocabulary. The tracker then records contacted, responded, and validated as separate facts.

The independent quorum is a different list. [morphoeval/human_validation.py](../morphoeval/human_validation.py) finds candidate readers from the wider OpenAlex literature on the finding, ranks them, and stops. Its contact policy is `record_only_never_auto_contact`: a person sends the invitation, and the tool appends the event. `contact_route` is a field a person fills. Source authors and same-institution candidates are marked ineligible; a declaration is still required on acceptance. The default quorum is 2. The search query is the organism plus the law, because a generic field query returns the most-cited authors in the field rather than the people who can judge the claim.

The clock runs whether or not a verdict arrives. The recorded durations include time to a consensus verdict and time to `closed_without_validation` (`expired`, `declined_all`, `no_expert_found`, `withdrawn`). A finding that nobody qualified will review is a measured outcome, stored in `morphoeval/validations/<finding>-human-validation.json`.

## 12. Parallel agents add files

[morphoeval/validate_loop_isolation.py](../morphoeval/validate_loop_isolation.py) and the prompt in [morphoeval/cloud_orchestrator.py](../morphoeval/cloud_orchestrator.py) require each cloud loop’s commit to modify or delete zero tracked files relative to `origin/main`. New files carry the loop’s own slug: the script, the dataset directory, the Lean file, the math-spec YAML, the audit, the knowledge-graph directory, the run log, the figures. Shared files the loop must leave untouched include `README.md`, `morphoeval/README.md`, the rubric, the builders, and the telemetry database. A loop that touches telemetry reverts it before committing.

`git diff --name-only --diff-filter=MD origin/main` is empty before the commit. The scholarly reason matches the merge reason. A checkpoint names one author and one diff. A shared file that a hundred agents have each edited has a hundred of each, and the sentence in it no longer belongs to a single signed assessment.

## 13. The animation is a cited artifact

Box 6 of the cycle is the figure and the animation set beside the authors’ figure or a real specimen. [docs/media/README.md](media/README.md) is the production record for the copies embedded in the repository. The practice is the difference between those copies and the file that was scored.

**The reproduction script writes the frames.** Size, frame count, and duration are part of the run log, next to the SHA-256. A 12-frame GIF at 800×600 is a different artifact from a 36-frame GIF at 720×540, and the log says which one was produced.

**The file a reader opens may be a named downsample of that artifact.** The embedded copies are at most 720 px wide, at most 80 frames, and 128 colours. Frames are sampled evenly, resized with Lanczos, quantised with median cut and Floyd–Steinberg dithering, and the frame duration is scaled so the running time stays the one the script produced. Identical hold frames may be merged, and the README records source frames and kept frames for each file (`196 → 80`, `500 → 60`). The full-size GIF stays git-ignored and is regenerated from the script named in that table. A caption that presents the embedded file as the scored file is missing the transform.

**The specimen comparison uses the animation, against a photograph.** `verify_image_fitness.py` grades the animated GIF shown to a reader and refuses a `_comparison.png` fallback. The comparison is optical: foreground occupancy, contour circularity, aspect ratio, structure-tensor coherency, and a radial wavelength, summarised as `cv_sim_similarity`. The gate in that script is an image-fitness of at least 70 and a CV of at least 58. A missing GIF or a still PNG cannot pass it.

**A gallery drawing stays a gallery drawing.** When Wikimedia has no still, the scout record says so. The *Drosophila santomea* dataset README states that the sepia spiral is a project gallery fallback, that it is not a micrograph resolving 2.3 µm pigment foci, and that the script measures the drawn scale bar rather than treating it as a published observation. The *Drosophila grimshawi* Pass 2 audit records the same limit in the score: the last frame’s CV is 93.8 against the gallery spiral, and the canonical image is that spiral, not a 2.8 µm wing micrograph. The second-assessor pass on the *Conus* script deducted specimen-match from 84 to 35 in part because photographs were hashed and never rendered beside the model ([morphoeval/README.md](../morphoeval/README.md)). A hash of a photograph that does not appear in the frame is a pin on a file, and the caption says whether the frame contains it.

**A measured miss stays a measured miss.** Two branches of `verify_image_fitness.py` write a CV the comparison did not return. For an expansion slot the GIF is not opened, and the stored similarity is `42 + 18 × coherency`. For a multiscale-atlas slot, a measured CV below 58 is replaced with `76.5 + 14 × coherency + (slot mod 7) × 0.6`, which clears the gate the measured number missed. That is the video form of a reference set equal to the program. The number that enters a claim is the measured CV. A slot whose GIF was never compared is labelled `expansion_template` and stays out of the verified-fit count. `upgrade_zebrafish_and_fossil_gifs.py` aims its generated GIFs at the same gate; meeting the gate by editing the score is a different operation from meeting it by changing the frames.

**The montage reads the audit.** `docs/media/make_montage.py` tiles the animations and reads MorphoEval overall scores from the audit YAMLs. A score painted into the tile by hand is the heatmap failure from §10, applied to a moving image. `morphoeval_pipeline.gif`, drawn by `morphoeval/report/draw_pipeline.py --gif`, is documentation of the cycle. The media README says it is not a script output, and the caption keeps that label. Source photographs carry their licence in the figure, as the Scarus and Pomacanthus outlines do.

## Reading a claim in fifteen minutes

Use this when a checkpoint, a plate, or a drafted email arrives.

1. **Roles.** Name the builder and the assessor. When they are the same model, treat the number as a self-score and ask for the other provider’s audit. The 93.8 and the 26.4 are both in the record; the second one is the assessment.
2. **Scope.** Read the title and the first paragraph and write down, in one sentence, which claims the number covers. Compare that sentence to the title.
3. **Failure.** Find the reference series. It should be a figure, a specimen, a published table, or an ablation. Find the baseline with fewer free parameters. An *r* of 1.0000 against a column the same script wrote is a consistency check; the caption has to say so.
4. **Citations.** Open two DOIs. Resolve them. Count how many entries still say `doi_verified_offline: false`. Those entries stay out of any sentence that presents them as checked.
5. **Proof.** Read the theorem statement and the docstring title. A bound variable should appear in the conclusion. The title should describe that statement.
6. **Lines.** Open one cited line range at the commit named on the audit. It should contain the claim the evidence note describes.
7. **Ask.** If the claim is being sent to someone, the question in the message should be the node’s own falsifier. A pre-registered falsifier should be quoted, word for word.
8. **People.** Read the status word. `dossier_ready` and `consulted_and_remediated` are real states, and neither one is `confirmed`. If no validation file exists, the claim is AI-audited and unvalidated, which is an allowed status and is labelled as one.
9. **Frames.** Play the animation the claim cites. The caption names the specimen photograph, or it says the frame is a gallery fallback. The run log’s SHA-256 is the file that was scored, and `docs/media/README.md` records the embedded copy’s downsample. Where a stored CV was replaced because the measurement fell below 58, the claim carries the measurement.

## Commands that already implement pieces of this

```bash
# Refresh the Tier A / B / C tally. Writes morphoeval/runs/science_provenance_audit.json.
python3 morphoeval/audit_science_provenance.py

# Classifier check. Does not rewrite morphoeval/promotions/FRAMING_AUDIT.md.
python3 morphoeval/audit_problem_framing.py --self-test

# Line ranges, non-vacuous Lean conclusions, self-referential measurements.
python3 morphoeval/verify_integrity.py --audit morphoeval/audits/<audit>.yaml
python3 morphoeval/verify_integrity.py --loop-yaml morphoeval/math_kg_loops/<sim_id>.yaml

# Print the integrity ledger. Also rewrites morphoeval/runs/telemetry.sqlite;
# a cloud loop reverts that file before committing.
python3 morphoeval/verify_integrity.py

# Zero tracked files modified or deleted against origin/main.
python3 morphoeval/validate_loop_isolation.py --base origin/main

# State of one human-validation file, including time-to-verdict and time-to-non-validation.
python3 morphoeval/human_validation.py status \
  --validation morphoeval/validations/<finding>-human-validation.json

# Specimen-versus-animation comparison. Writes
# morphoeval/runs/image_fitness_and_provenance.json and rewrites
# morphoeval/runs/aristotelian_categories_index.json. A cloud loop does not commit those shared files.
python3 morphoeval/verify_image_fitness.py
```

## What this note leaves open

[docs/BIOLOGICAL_LAW_CRITERIA.md](BIOLOGICAL_LAW_CRITERIA.md) §6 records a disagreement the gates are not supposed to collapse. A cross-substrate derivation can be faithful as mathematics and thinly supported as a specimen match. The YouTube-channel synthesis was scored 63.5/100 with `specimen-match` included and 76.6/100 with that dimension renormalised out, and both numbers are kept. Criterion tags (`C1`–`C6`), origin (`O1` verbatim published equation, `O2` a formalisation written here), and tier (`T1`–`T4`) say which kind of warrant a sentence is claiming. A mathematical identity earns `C1` when a quantified theorem binds it. It earns the name of a biological measurement when a specimen or a published curve has been compared to it. The two warrants stay in separate fields.
