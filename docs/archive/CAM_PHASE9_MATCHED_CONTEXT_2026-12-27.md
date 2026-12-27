# CAM Phase IX — matched native context learning and rehearsal

**Status: synthetic native scientific diagnostic; no G3, production activation or external decoder install.** Phase VIII showed full-vocabulary frozen training fit was often possible at sufficient final budget, but heldout contextual separation and native free completion did not generalize. Phase IX tests native training/inference alignment, local contextual credit, and rehearsal allocation without increasing the physical exposure budget. Issue [#21](https://github.com/GitMaxer/lane1beta/issues/21) remains a pinned I–VII review request, not authorization or evidence of merge into main.

## Native mechanism and protected scope

The existing Phase VII read-only tangent transport is matched by a **separate training-only scope**, `ziwago/research/cam_train_transport.py`, inactive by default. From actual normalized native CA3 pole `n` and actual normalized raw sensory stimulus `u`, define

```
t = u - (n·u)n
q(g) = normalize(n + g t),  0 <= g <= 1
```

The norm of the tangent innovation is preserved, rather than normalizing a near-zero tangent to a unit vector. The max angular perturbation is atan(g). Equal-angle negative control rolls and reprojects the tangent at the same within-state magnitude; training trajectories may diverge so this does not assert identical angular changes across different evolving receivers. Only the prompt and the actual retrieved pole are used; answer ids and local credit never enter the transformation. The selected pole is transmitted **before** real native query-preparation ticks; the exact same actual query then drives the existing native token/Mesh/episodic route. The existing scoped contrastive error is

```
e = e_CE + lambda sigmoid((m - (z_des - z_comp))/T) (onehot_des - onehot_comp)
```

with lambda 0 (CE) or 0.5, m=.15, T=.5, on declared legal supervised positions only. It acts through the real native, consumed-once credit receipt, not inference-time logits. No external weights, post-Mesh class bias, new decoder, target-conditioned transport or token suppression.

The training scope verifies exact starting owner/runtime source, train-only ordered pair manifest, actual prompt input digest, single native pole, the exact transmitted decoder query, real preparation interval and complete query ledger. Other owners and normal calls remain inert. It rejects evaluation, undeclared/malformed prompts, multi-pole or ngram mode, repeated/missing query receipts, non-quiescent credit and incomplete scope. This is an experiment on explicitly disposable owners, not a live training API. Existing Phase VII read-only scope remains independent. No core source changes other than four inert guarded call sites and import in Flat.

## Design

1. Reproduce the common Phase VI all-legal active old training anchor on four old trained families, two repetitions, using a native matched physical pilot. Restore after pilot; evaluate real old cases in native/residual/rotated modes, before new learning. Old retention is measured on these **previously trained families**, not an independent old-domain benchmark.
2. New curriculum: six different families, two forms per family. Both STOP and GO share lexical content/length and answer prefix; for half the families early cue forms `halt/next` and late `done/more`, and the other half vice versa. Both forms and cue positions are balanced globally; form and position are not factorially isolated within a single family. Order of STOP/GO alternates across pair instances. All arms start from the exact same post-old anchor.
3. Observe one native CE pilot with recovery cap 1, restore, then force its immutable per-token window schedule for every arm on the same initial physical clock. The ordinary native CE, native contrast, residual contrast and rotated contrast arms share identical training examples. Residual rehearsal substitutes four later-form new fork pairs by four old fork pairs with identical STOP/GO response lengths, including EOS. All six first-form new families remain; four second forms are omitted. Rehearsal trades new coverage for old protection, not free extra exposure. The rehearsal wave has a distinct provenance source label; it is not a same-presentation held-credit or reduced-new sham and does not isolate supervised replay credit from reduced interference or autonomous effects of old input. Its distinct training manifest is explicitly recomputed and the same pilot schedule rebound only if the entire target-position inventory matches. Physical preparation intervals **and** all actual token-frame tick IDs must match; eventfulness and update counts are outcomes, not forced equal.
4. Evaluate independent native free responses on all four old families, six first-form new training families and four newly declared fresh families with previously unseen two-marker prompt combinations and prefix/tail combinations. Fresh pairs are never in the training or rehearsal inventory; all share the tiny registered vocabulary, not a new linguistic domain. Native and residual inference on each arm; rotated inference additionally on the rotated training control. No policies chosen from fresh outcomes. Use the same Phase V readiness policy and normal ALIF release. Capture actual native free case receipts and paired conditional localization with reference-prefix advances separately; conditional teacher-prefix target score does not count as a free result.
5. For each old case and legal position compare **the same inference policy** on old baseline and posttraining exact anchors. Report free correct lost/gained, event availability lost/gained, and full registered-vocabulary target margin changes only at jointly eventful positions. Exact case/position inventories and target ids must match. Eventless positions never contribute fabricated margin. These are tiny measurable retention indicators, not a G3 retention admission.

Reproduce:

```sh
python -m tools.probes.cam_native_phase9 --seeds 17 31 53 --out phase9.json
python -m pytest -q tests/test_cam_train_transport.py
```

GitHub CI runs one bounded fixture containing both residual arms. The full CPU study includes all five arms and three seeds. Full raw receipts include training query/physical/credit ledgers, native output text, actual canonical token ids, finish reasons and same-policy paired old retention comparisons.

## Default no-scope parity against Phase VIII

[Raw and projected receipts](cam_phase9_default_parity_2026-12-27.json).
Three independent seeded default inference fixtures: 27/33 raw digests match;
33/33 match under the previously documented explicit projection of generation wall latency
and process-local cache pointer fields, including exact raw restored state and
wake ticks. Three default training seeds match initial state, full cortex,
SLL, RNG, clock, training metrics and native free receipt across checkouts.
Full raw posttraining hashes differ between processes, not masked or labeled
equivalent; each checkout restores its own full raw posttraining hash 3/3.
No scope is engaged in these parity runs.

Selected CPU contract gate plus all CAM tests: **3,137 passed, 8 skipped, 15 subtests passed** (245 selected entries, 249.13 s). Nine new Phase IX tests (250 CAM total), including exact admission, foreign-owner/default inertness, manifest rejection before mutation, counterbalanced rehearsal positions, matched-clock rejection and paired loss of event availability. No new runtime source work after starting the three-seed frontier.
Separate NightLab/native-generation seam: **1,007 passed** (77.57 s; not additive as unique tests). Python compilation and diff whitespace check pass.

## Three-seed results

Seeds 17/31/53. New runtime source SHA256
`85f3135bf96bb0657affa08c577ffa44cd3bff7297069635db3a76e919982826`.
Common old training wave had 164/158/152 physical ticks and 43/43/44 native
updates (same recipe as VIII). The second-wave pilot and **all five arms**
had exactly 228/230/216 physical ticks on the respective seeds, identical
preparation intervals and actual per-token frame tick IDs. Actual second-wave
total 3,370 ticks over 15 arm/seed trials (excluding pilots and old training).
Each had 68 declared targets and 24 input queries. Rehearsal used 8 new + 4 old
paired examples versus 12 new in the other arms; all six new families remain
but four second forms are replaced. This changed unique new example dose,
not the declared position or physical exposure count.

| Training arm | Updates 17 / 31 / 53 (of 68 per seed) | Changed native queries (of 72) |
|---|---:|---:|
| Native CE | 59 / 61 / 63 | 0 |
| Native contrast | 56 / 56 / 56 | 0 |
| Residual contrast | 52 / 51 / 56 | 72 |
| Equal-angle contrast | 53 / 60 / 54 | 72 |
| Residual rehearsal | 51 / 57 / 52 | 57 |

The residual pathway really reached the training query, not merely a
read-only comparison or fake credit. Fifteen arms, exact restores and
protected read-only evaluation owner checks passed. **996 independent native
free rollouts** and **2,856 physical reference-prefix distributions** (of
which 2,762 actual eventful) across all evaluations including the old
baseline; all 2,856 actual native coordinates reproduced their raw full
registered-vocabulary logits exactly. Total measured evaluation cost
12,981 physical ticks, excluding training and pilot costs. See the [complete
raw receipt (gzip JSON)](cam_phase9_matched_context_2026-12-27.json.gz).
Decompressed SHA256 `0e1a9aa338003757aabf559de0dfb1c06419fb9778b9b8106469ff485b70e6ef`.
Use `gzip -dc docs/archive/cam_phase9_matched_context_2026-12-27.json.gz > phase9.json`
or Python's `gzip.open`; compression preserves the original 8.5 MiB JSON
byte-for-byte. Key fields: `fixtures[].arms.*.training`, `.evaluation.results.*.*.free_case_receipts`,
`.free.rows`, `.conditional.rows`, `.retention.*`.

### A. Acquisition, matched and cross-inference

Primary table uses each arm's **matching inference representation**. Counts
pool three seeds on the identical declared cases (not independent domains).
Free exact+EOS is per individual response, both-sign is paired conditional
EOS margin, and paired exact means both individual free responses correct.

| Training/inference | Old individual free exact (of 24) | New train first-form free exact (of 36) | Fresh individual free exact (of 24) | Fresh conditional correct targets (of 66) | Fresh both-correct free pairs (of 12) |
|---|---:|---:|---:|---:|---:|
| Native CE/native | 0 | 0 | 0 | 24 | 0 |
| Native contrast/native | 2 | 4 | 1 | 25 | 0 |
| Residual contrast/residual | 1 | 1 | 1 | 26 | 0 |
| Rotated contrast/rotated | 1 | 2 | 0 | 21 (58 eventful) | 0 |
| Residual rehearsal/residual | 2 | 3 | 3 | 27 | 0 |

Unexpectedly, residual-trained/unmodified **native inference** reaches 6/36
new-trained individual completions and 3/24 fresh individual completions,
versus 1/36 and 1/24 for matched residual inference. Residual rehearsal/native
also yields 3/24 fresh and 4/36 new. Thus match alone is not beneficial in this
fixture. The rotated matched arm gives one pair with opposite native free EOS
signs on the new training probe, but not both correct; its one conditional
opposite-sign pair on new training likewise fails the true continuation
column's full-vocabulary target margin.

Across all 11 arm/inference combinations × three seeds = **132 fresh paired
conditional forks**, all were jointly eventful, yet **0/132** gave either the
required opposite EOS signs or both correct full-vocabulary target margins.
Only 11/132 fresh free pairs reached the actual eventful fork on both sides;
**0/132** both complete exact+EOS, 0/132 opposite free signs. All fresh
individual completions across the entire experiment are literally `apical`
on **the same short member** `ix-fresh-1-stop`, not independent correct
continuations. Residual rehearsal reaches that one short case on all three
seeds; the matching GO target is `apical signals`. No selected deployment
policy, no broad transfer conclusion. Actual free case text, canonical
tokens, finishes and eventless counts are in each raw receipt, not inferred
from conditional scores.

### B. Old-family retention: gains are not preservation

Old baseline (every inference mode): 4/24 exact individual free responses,
0/12 paired exact; 70/72 conditional positions eventful, 39/72 target margins
strictly positive. Baseline correct outputs: seed 17 `neurons`, `basal`,
`sensory signals` (short family-0/1/2), seed 31 `basal` (short family-1);
seed 53 no exact completion. Same-policy paired retention comparison:

| Matching mode | Old free lost / gained (of 4 initially correct / 20 initially wrong) | Old jointly eventful positions (of 72) | Correct conditional margin lost / gained on joint rows | Mean joint margin delta |
|---|---:|---:|---:|---:|
| Native CE | 4 / 0 | 70 | 17 / 0 | -.5260 |
| Native contrast | 4 / 2 | 70 | 16 / 6 | -.3446 |
| Residual contrast | 4 / 1 | 70 | 16 / 7 | -.1797 |
| Rotated contrast | 4 / 1 | 62 | 16 / 4 | -.4059 |
| Residual rehearsal | 4 / 2 | 70 | 13 / 7 | -.2087 |

Crucially **every originally correct old free case was lost in every
arm/inference mode**. The two rehearsal successes on old cases are new
rescues of formerly wrong cases: seed 31 literal `neurons` (family-0-stop)
and seed 53 literal `predictions bottom-up` (family-3-stop). They are not
retained correct sequences. Rehearsal has 35/72 positive old conditional
target margins versus 32/72 residual contrast and 24/72 CE. The jointly
eventful old positions lose fewer positive margins (13 vs 16) than
residual contrast, but mean margin change is slightly worse (−.2087 vs
−.1797). Rotated arm loses eight formerly eventful old positions (62
jointly eventful, two new eventful; 64/72 currently available). Other
primary arms lose none on conditional availability and gain two; loss
of free behavior therefore cannot be attributed solely to physical silence.

Rehearsal is a promising **fixed-budget tradeoff** for some partial
readouts, not established protection, nor isolated causal supervised
replay-credit effect. Reduction of new exposures, replay source
provenance, hippocampal/autonomous plasticity and direct old credit are
not separated. The old baseline is limited and already fails both
forks; no old unseen retention admission, no G3 result.

## Scientific next step

No longer treat failure as simply an inference/training representation
mismatch or a lack of new examples. Native local credit plus target-blind
residual has measurable specific effects, but STOP/GO semantics did not
separate even at fresh conditional fork opportunities. First measure a
signed **class-direction consistency** matrix across paired prompt,
prepared query, actual decoder-input coordinates and full-vocabulary
margin differences. Pairwise L2 distance alone is insufficient:
`d_i = x_stop,i - x_go,i` may point differently across families; use
the training-only mean direction and leave-family-out projections, with
no reserve-based fitting. The source's raw stimulus is a weighted lexical
sum; compare the existing order-sensitive, prompt-only
`query_preparation_mode='consistent'` alternative and equal-angle
controls under the same exact matched native training protocol rather
than adding another arbitrary gain. A true old-knowledge-preservation
test also requires positive pretraining baseline on unseen old cases.
If replay allocation is pursued, add a same-presentation held-direct-
credit control with identical new and old example slots/windows and
document autonomous effects, rather than calling fewer new lessons
causal replay benefit. Keep all policies default-off.
