# Stage 8 — Event-Qualified Somatic Credit & Grounded Semantic Acquisition

31 December 2026. CPU qualification on the actual common Wave16 source
`635879821aae99caf09a74582ff2cbde66fcccaf`, with research packages from
`multidemensionalHMCE2`. Stage7 is published at `458a77a9061308eff56905807d86c43ac513800c`.
No default native activation, no checkpoint and no shared/main modification.

## Architecture and falsifiable hypotheses

Stage7 recovered pre-somatic contrast but did not obtain a public MESH event
in its bounded generative tests. The native output gate tests final zonal
winner cells, not recurrent activity norms. We therefore separate (i) actual
new spikes, (ii) raw zonal proposals, (iii) final winner after recurrent
competition, (iv) real local weight updates, (v) source-conditioned readout,
and (vi) independent decoder output. A nonzero MESH norm is not a token.

### 1. Causal event competition

For actual sparse projected zonal spike field `p` and previous native MESH
state `r`, define novelty `n = clip(1 - cos(p,r), 0,1)` **only** when both
fields are nonzero and the organism is awake. Multiply the native nominal
retention by `1 - 0.30*n` before calling the unchanged original integrator.
No retroactive relabeling of winners, no changes to spike threshold or
refractory state, no chemical bypass. The native chemical retention bounds
still apply. An initial fresh event with no prior is not an intervention.
The mechanism can have no effect when current spikes are absent; that is a
valid negative result. Fit-fixed control matches the mean scalar only on
eligible fit ticks, not the realized closed-loop energy. The short four-tick
fit may be degenerate; the separate 12-tick source-switch probe explicitly
exercises longer recurrent trajectories. Gram-sham rotates memory content
while fixing the cue subspace and matching complete mixed input Gram.

### 2. Source-specific dendritic credit

The actual sparse zonal winner edge eligibility is computed from the current
final source and the actual spiking cells. For each participating zone, take
its native measured sigmoid soma prediction, actual same-tick spike and
current winning edge mass to form a local residual. This is passed to the
unchanged native `DendriticTree.learn` with exact captured input, branch
activation and plateau (delayed provenance API), bounded eta 0.025, and
local ATP/Ado/DA-derived modulation. No lesson target token or semantic
identity is used here. The rotated-credit control permutes the error among
actual firing cells and preserves its norm within each source exposure. Each
fit exposure ends before credit is consumed; no stale duplicate consumption.
These are scoped local receipts, not an authenticated public-source security
boundary or a production concurrent API. The only transferred parameters
are actual native alpha and basal branch synapse tensors. Full native initial
state and RNG restored before each independent trial. An unrelated input and
a new dynamic reset test parameter retention, not lifelong memory.

### 3. Native speech acquisition and held reproduction

Three observed source sentences provide verified one-token BPE targets from
their actual text; use the preceding native sensory prefix and the external
source field as training input, never a held answer at inference. The actual
SLL native `step`/`predict`/`learn` API decides whether to update; no event
means no update. Freeze representation and mesh synaptic updates to isolate
transfer of the learned output projector (discard other intermediate
apical/transient changes). Native output inventory has all 50,257 token IDs.
The public decoder uses max two tokens, two extra recovery windows and no
ngrams/shortlist/teacher. The source HKB intervention is still reference-only.
Combined trained arm transfers both learned dendritic parameters and projector;
there is not a projector-only vs dendrite-only generative ablation here.
Literal diagnostic word presence is not coherent comprehension.

### 4. Factorized adaptive microzones and bidirectional readout

Three ambiguous predicates (charge/draw/file), nine sense regions and three
independently annotated temporal regions (archive/current/forecast). For each
sense, exclude one sense×time combination from **both** fit and calibration.
Held clauses use independent source phrases; explicit temporal prefixes
supply the observed time context. Ordinal+triangle coordinates are authored
fixture declarations, not quantitative real-world inference. Fit both single
and two-centroid bounded regions; select geometry only on calibration, with
separate radius/margin admission calibrated to refuse errors/unknowns. Source
fields remain disjoint canonical axes; factors are combined only if both
HKB candidate queries agree and masks do not collide. No new dimension from
feature or vertex count, no interpolation or autonomous learning of a numeric
ordinal is claimed. Stock64/native temporal/lexical/hybrid views compared;
lexical-only is a necessary strong baseline. The independent public common
ExperienceCore chart uses a learned sensor map based on informative vs vague
fit sources, not held target, with unchanged policy (24 fit, 12 cal, 12
contrast) and distinct fresh held clauses. The projected sensor view is not
itself a trusted semantic annotation. Inferred candidates never become facts.
The bridge tries first two admitted hybrid proposals independent of correctness;
if none, no physical cue is submitted. The isolated candidate attentional
experiment has no execution/fact authority; real public route stays separate.
Source revocation operates on a cloned actual owner with both widths verified.

## Results

### Native event and learning qualification (two seeds)

Complete isolated run on CPU (one Torch and BLAS thread, 2 × 128 cortical
cells, original GPT2 byte alignment and asset hashes). The runtime package
hash is `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`
(233 files). We do not train or replace the production checkpoint. These are
two seeds of a small fresh configuration, not a population-wide estimate.

| Four-tick held readout, correct out of 6 per seed | 8311 MESH / spikes / mass | 8317 MESH / spikes / mass |
|---|---:|---:|
| Stock | 3 / 1 / 1 | 4 / 0 / 0 |
| Adaptive event retention | 3 / 1 / 1 | 4 / 0 / 0 |
| Fit-fixed | 3 / 1 / 1 | 4 / 0 / 0 |
| Gram-sham | 3 / 2 / 3 | 2 / 0 / 0 |
| Retained native local credit | 3 / 1 / 1 | 3 / 2 / 2 |
| Retained rotated credit | 3 / 1 / 1 | 3 / 2 / 2 |

240 native cortical ticks/seed in the direct test; all six held trials per
arm have one tick with final zonal winners (128 winner cells per event).
Adaptive triggers are **zero** on these short trials; fit-fixed gain is 1.0.
The new retention mechanism is therefore *not* demonstrated effective by this
panel. At actual native learning calls, 12/12 updates for each of local and
rotated credit per seed. The isolated final parameter L2 changes:

| Seed | Local alpha | Rotated alpha | Local basal synapses | Rotated basal synapses |
|---|---:|---:|---:|---:|
| 8311 | 0.07659462 | 0.07659653 | 0.000108737 | 0.000108836 |
| 8317 | 0.07546598 | 0.07561491 | 0.000114452 | 0.000114569 |

All trained parameters remain bit-identical after unrelated sensory exposure
and dynamic reset. However the local versus rotated-credit diagnostic is
indistinguishable: native plasticity and retention are confirmed, but local
semantic credit specificity is **not** proven. In 8317, spike and mass
readouts improve from 0/6 to 2/6 equally in both training controls, while
MESH falls 4/6 to 3/6. See aggregate.json physical[*].diagnostic, training,
arms. Direct comparison uses an actual untrained exact flat HKB source
reference; it is not the independent semantic acquisition path.

### Native output qualification

3/3 true event-qualified SLL updates per seed, 6/6 in total; projector L2
change 0.34689742 / 0.34687123, exact restoration of the trained projector.
105 native ticks/seed (9 lesson, 96 generation). All 24 free trials finish
with the two-token budget (48 tokens total, full native vocabulary 50,257).
No whitelisted token, external autoregressive model, teacher, ngram or
injected event. Output fingerprints compare stock and adaptive arms.
The additional recovery windows are present in **every** arm, unlike the
shorter Stage7 test; stock alone now produces tokens. It would be wrong to
attribute the existence of public tokens to the new adaptive mechanism.

| Held free literal diagnostic (out of 3 per seed) | 8311 | 8317 | Total |
|---|---:|---:|---:|
| Stock | 0 | 0 | 0/6 |
| Event-only | 0 | 0 | 0/6 |
| Combined native trained | 2 | 1 | 3/6 |
| Combined trained, Gram-sham | 0 | 1 | 1/6 |

Both seeds stock and event-only choose identical sequences, despite actual
adaptive retention interventions on eligible generation ticks. 8317 trained
and sham are tied. This is a small positive *literal reproduction* signal
after actual source lessons, not coherent speech or evidence of complete
understanding. Combined trained arm cannot isolate projector and dendritic
contributions; no claim of dendrite-specific generative improvement. Exact
free outputs and full chemistry/physical signals are in the private evidence
archive, not in this Git donor, per owner approval.
See aggregate.json physical[*].speech.

### Factorized HKB memory and independent source acquisition

129 actual source clauses per seed (1,558 BPE tokens, 8,256 codec events) and
79 separate chart clauses per seed. These are actual native input-codec
observations, **not additional physiological ticks**. 144 externally
annotated component writes per seed (72 sense + 72 temporal), 12 disjointly
addressed component fields, recovery at both 256 and 512 dimensions.
No predicted composition is stored as a fact; no change to 64 canonical
dimensions. The phase source and sense source have different masks in each
fixture. The first acquisition run halted correctly on an HKB identity
collision: charge/legal and file/legal had equal geometry but shared a
global identity across different predicates. Address binding was amended
to include predicate and field geometry, with a new regression guard; the
full acquisition was restarted on both seeds and the failed attempt remains
in the private archive. This is a discovered integration condition, not a
change to common HKB or its factual conflict policy.

| Held composition, two seeds | Correct / 54 | Wrong / 54 | Refused / 54 | Unknown refused / 18 | Novel correct / 18 |
|---|---:|---:|---:|---:|---:|
| Stock64 factorized | 0 | 0 | 54 | 18 | 0 |
| Native factorized | 1 | 3 | 50 | 18 | 0 |
| Lexical factorized | 0 | 0 | 54 | 18 | 0 |
| Hybrid factorized | 0 | 0 | 54 | 18 | 0 |
| Stock64 joint | 1 | 2 | 51 | 18 | 0 |
| Native joint | 2 | 5 | 47 | 18 | 0 |
| Lexical joint | 6 | 2 | 46 | 18 | 0 |
| Hybrid joint | 10 | 7 | 37 | 18 | 0 |

All novel-combination trials were independent held inputs; not even the
monolithic diagnostic got a novel composition correct. It cannot represent
new combinations outside its fit class catalog. The factorization can
represent them but cannot recognize them reliably yet. For hybrid geometry,
sense admitted 38/72 (including vague inputs), phase only 2/72, and no
jointly admitted proposal. The candidate-attention bridge therefore ran
**zero ticks**, explicitly refused rather than injecting a known answer.
This is the primary acquisition bottleneck: learn factor-local sensor
context and calibrate compositional uncertainty instead of multiplying
unverified candidates. No claim that factorized readout outperforms joint.

Source correction: revoke all 24 forecast witnesses in an isolated cloned
owner for each seed. The corresponding component disappears at both
widths, and all 11 other components are exactly preserved at both widths.
The original owner state is unchanged. This tests memory authority and
independent revocation, not autonomous semantic perception.

Public common chart: unchanged discovery policy; all four arms (stock64,
native scope, hybrid scope, random-direction sham) return fact_only on
both seeds. 0/9 correct held routes per arm per seed; 0/6 unknown routed.
All widths agree in status/candidate. No new public chart geometry acquired.
The sensor transform is insufficient to fix discovery; common policy was
not weakened. See aggregate.json acquisition[*].charts and factorization.

### Twelve-tick source-switch causal qualification

108 native ticks/seed, one separate fit and eight held exposures/seed. Fit
eligible gain means 0.9958359182 (8311) and 0.9960143328 (8317).
Every held trial has four actual event ticks (three after switch), and all
three intervention arms change nominal retention on three ticks/trial.
Paired stock counterfactual at exact same presynaptic/prior state, not a
second independent cortical run:

| Intervention, six held altered ticks per seed | 8311 summed activity L2 | 8317 summed activity L2 | Changed final sources at either seed |
|---|---:|---:|---:|
| Adaptive | 0 | 0.0037035197 | 0 |
| Fit-matched fixed | 0 | 0.0037138462 | 0 |
| Gram-sham | 0 | 0.0036629736 | 0 |

All newly/lost zonal winners zero. A real numerical recurrent effect on one
seed, no effect at all on the other, no demonstrated specificity or improved
winner competition. On many event ticks new projected source dominates
recurrence, so changing retention there has no downstream effect. During
silent recurrent ticks the current-event-only gate cannot operate at all.
A bounded, event-latched transport on subsequent recurrent ticks is a
falsifiable next mechanism. Do not equate retention scalar changes with
changes in the native MESH state, much less thought.

### Integrity and decision

906 actual native cortical ticks over the two primary seeds: 480 direct,
210 lessons plus generation, 216 source-switch, zero candidate bridge.
416 actual source-codec observations (208 per seed, 4,520 BPE tokens,
26,624 codec events including the separate chart cohort). These counters
do not represent extra network ticks. The reported primary counts exclude
the incomplete first acquisition run halted by the address collision;
its 129 source receipts are kept separately in the private evidence.
All exact rollback assertions passed. 30 regression executions passed
(29 unique tests, including one shared imported test discovered twice;
nine new Stage8 tests). See aggregate.json and tests.log. All metrics are
read from actual receipts; private raw response strings are not in Git.

The donor is experimental and **not recommended for default enablement**.
Confirmed: qualified actual learning, retained parameters, bounded native
free reproduction in a handful of held trials, independent HKB recovery
and correction, predicate-qualified identity. Not confirmed: semantic
specificity of local learning, recurrence winner change, novel factor
recognition, public chart acquisition, coherent speech. The correct next
stage is factor-local contrast geometry of the actual sensory stream and
event-latched causal recurrent transport, with projector-only/dendrite-only
ablations before interpreting the speech signal.
