# HMCE2 Wave 2 — Adaptive Multimodal Cognitive Typing

**Research branch:** `multidemensionalHMCE2`; parent Wave 1 commit
`681faaf408d8179d104dafcb023b1bfe39358fa3`. Native UKC integration was
inspected at `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c`; the native
`ziwago` Python package hash is identical. No runtime, other branch,
checkpoint, or upstream default was modified.

**Decision:** experimental only; no release or assimilation claim.
Candidate geometry is separate from identity, facts, authority,
knowledge registration, final actions and native logits.

## 1. Multimodal local cognitive charts

The Wave 1 schema's 8 axes × 8 independent category slots (64 signs and
an independent known-mask) are retained. The modalities are typed raw
UTF-8 text, 64-D sensor values, dimension-qualified scalar quantities
(value, original unit, uncertainty), ordered pairs of 32-D sensory
vectors, and chronological irregular scalar trajectories. SI-equivalent
quantities receive equivalent features; incompatible units use separate
charts. Input identity, source/group IDs, splits, labels and answer IDs
do not enter feature extraction. Declared groups govern independent
fit/select/cal partitions; they are not automatically authenticated.

Each (modality, category) chart learns weighted fit-only coordinate
ranking, ridge projection with selection of 8/16/32/64 coordinates on
the disjoint selection subset, and signed admission thresholds over
the separate calibration subset. No cross-category forced softmax.
A zero teacher sign means calibration withholding (not negative
knowledge). Both projected neighborhood and full-space excursion
checks participate in admission. Different signs from admitted views
produce conflict; no averaging away contradiction. Unobserved channels
remain unknown. Revision and retraction rebuild only affected charts;
all old aggregate receipts are stale after any revision. No claims of
independent statistical modalities or formal probabilistic guarantees.

Controlled multimodal simulation (seeds 8209, 8219; sparse/dense laws;
48 held groups per world; 192 held scenes, 384 label opportunities per
arm; all evaluators receive identical features):

| Arm | Correct | Wrong | Conflict | Unknown | Both correct scenes | Coefficients over 24 charts |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive | 380 | 0 | 2 | 2 | 188/192 | 544 |
| Dense | 378 | 0 | 5 | 1 | 186/192 | 1536 |
| Label-shuffled | 39 | 30 | 0 | 315 | 0/192 | see results.json |

Adaptive sensor-only 354/384, nontext 380/384; dense sensor-only
320/384, 4 wrong. All deliberately crossed contradictions of two
individually admitted views refused: adaptive 179/179, dense 153/153.
Synthetic large-shift OOD: zero admitted out of 128 label opportunities
per arm. The adaptive arm has 64.58% fewer projection coefficients,
not equivalent total memory or a matched parameter budget: full-space
means/scales and fitting examples are retained for admission, and
latency is not measured. The two labels are arbitrarily assigned
synthetic latent signs, not evidence that a sensor can recognize the
meaning of a warning or participant.

Additional independent 8-axis concurrency stress test (seeds 8241,
8243; all 256 binary patterns per split, 512 held scenes; independent
continuous sensor noise, disjoint declared scene groups):

| Arm | Correct / 4,096 | Wrong | Unknown | All 8 in a scene | Coefficients over 16 charts |
|---|---:|---:|---:|---:|---:|
| Adaptive | 3998 | 0 | 98 | 472/512 | 128 |
| Dense | 4051 | 1 | 44 | 480/512 | 1024 |
| Shuffled | 11 | 25 | 4060 | 0/512 | 128 |

All 28,672 untrained-slot opportunities per arm were unknown.
Adaptive trades coverage for substantially fewer coefficients, rather
than beating dense accuracy. The names stand for eight orthogonal
synthetic signs only. This is not a real ontology benchmark.

## 2. Scope and actual tokenizer boundary

`span_scope.py` learns supported exact UTF-8 opening and closing
envelopes from independently annotated fit/cal examples; stack-based
nesting, scope parents and provenance witnesses are explicit. Scope
categories cover negated, conditional, quoted, uncertain, mentioned
and asserted text, including Russian and Japanese delimiters.
8/8 held supported envelope compositions and 6/6 unsupported/malformed
cases refused. Unknown syntax is not interpreted as assertion.
`scoped_typing.py` allows positive/negative category proposals only
for atomic asserted spans outside nonassertive ancestry; no factual
authorization. The scope compiler is a constrained envelope grammar,
not a semantic syntax parser or novel lexical-family transfer.

`scope_bpe.py` binds source intervals to actual pinned UKC compiler /
native GPT-2 BPE byte events, preserving partial-token intersections.
`bpe_probe.py`: 14/14 byte-aligned test inputs, 14 scoped byte spans
bound; 14/14 truncated or altered token ID streams rejected. Source
bytes and span bytes remain exact, no token-boundary invention.
The scoped classifier is not a participant dependency parser.

## 3. Read-only UKC and HMCE coordination

`atlas_bridge.py` reads the exact upstream `typed_atlas.py` and
`typed_view.py` from the pinned integration commit. Requires a
current independently registered external source binding the whole
packet bytes and witness of the selected opaque identity, alongside
a current observed UKC occurrence. The proposal stays beside
source-backed categories and numerical intervals; it cannot register
identity, grant authority or write knowledge. All 4 bridge tests
passed, including revocation, source substitution, identical geometry
distinct opaque identity, unchanged atlas epoch and anchor digest.

## 4. Native pre-Mesh candidate

`native_route.py` has an explicit per-experiment grant.
A bounded 15-degree input rotation changes the actual native 64-D
clause pole, after original CA3 pole selection and before original
query preparation / physical Mesh. Stock returns the untouched tensor;
typed uses the signed label field in an orthogonal seeded basis, sham
uses an unrelated basis, opposite negates the typed tangent. All
interventions are norm matched and measured. Unknown/conflict, stale
receipt and no grant fail back to the original input. The intervention
has no token-index lookup, logit corrections, fabricated EOS or
execution authority.

`native_flat.py` launches a disposable **actual** Flat (2×128 cortex,
same owner snapshot per arm, 50,257 GPT-2 choices); the original
spiking trainer runs A then B and the original generation probe uses
free raw argmax, no teacher-prefix test, at most two generated tokens.
The classifier uses 96 independently annotated text cases (192 view
records, source text + actual native BPE/VSA sensor vector), disjoint
from the 4 native training and 4 held prompts. Shared lexical families
remain a limitation. Each seed runs stock, typed, sham, opposite,
same owner restore, explicit no-grant vs stock fallback, native full
vocabulary and physical event receipts. Native learning budget is
intentionally small (one round per A/B phase, two pairs per phase).
Train tick counts are matched; eval tick counts may differ with
physical events and termination. Do not equate this with a
physiologically matched ATP/synaptic budget or direct D1–D7 specialized
dendrite integration: this is an initial causal sensory intervention.

## 5. Reproduction

From exact branch checkout, Python >= 3.11. Install project dependencies
(choose PyTorch appropriate for actual CPU/CUDA hardware). Results
here: Python 3.12.16, NumPy 2.3.5, torch 2.16.0+cpu.
The public GPT-2 files must be present in ignored `data/gpt2/`;
the runner refuses wrong exact asset hashes (see `native_flat.py`).
Retrieve them from the official openai-community/gpt2 model if absent.
No token assets or checkpoints are committed.

```bash
H=experiments/knowledge_core_unification/hmce
W=$H/wave2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/$H"
python "$W/test_multimodal.py"
python "$H/test_classifier.py"
python "$W/benchmark.py" > /tmp/hmce2-w2-multimodal.json
python "$W/axis_benchmark.py" > /tmp/hmce2-w2-axes.json
python "$W/scope_benchmark.py" > /tmp/hmce2-w2-scopes.json
python "$W/bpe_probe.py" > /tmp/hmce2-w2-bpe.json
# Read exact upstream pinned source; no native branch merge required.
git fetch origin multidimensional
PIN=222ecf8da2bfefef2aa0f13bc231c1d1cec9347c
git show "$PIN:experiments/hmce/typed_atlas/typed_atlas.py" > /tmp/hmce2-upstream-atlas.py
git show "$PIN:experiments/hmce/ukc_bridge/typed_view.py" > /tmp/hmce2-upstream-view.py
PYTHONPATH="$PYTHONPATH:$PWD/experiments/knowledge_core_unification/core" \
  python "$W/test_atlas_bridge.py" /tmp/hmce2-upstream-atlas.py /tmp/hmce2-upstream-view.py
# Native logs use exclusive-create output: choose new output path on rerun.
python "$W/native_flat.py" --device cpu --seeds 8311 8317 --max-seconds 360 --out /tmp/hmce2-cpu.jsonl
# GPU must be physically present; no silent fallback to CPU.
python "$W/native_flat.py" --device cuda --seeds 8311 8317 --max-seconds 900 --out /tmp/hmce2-cuda.jsonl
python "$W/native_summary.py" /tmp/hmce2-cpu.jsonl
```

Wave 2 contract tests: 15/15; Wave 1 regression: 17/17; actual
upstream bridge: 4/4. The local GPU attempt terminates before owner
construction: CUDA unavailable, refusing CPU fallback (see log).
Remote Kaggle requires authentication. CUDA runner is implemented,
but behavior, speed, resource parity and performance on GPU remain
unverified.

## 6. Completed native CPU experiment (two independent seeds)

Actual Linux CPU execution on seed 8311 (136.14 s) and seed 8317
(144.88 s); 68 JSON checkpoint/observation records, both seeds completed.
Every arm ran with the original 50,257-token competition. Raw evidence
is compressed in `native_cpu.jsonl.gz` (433,668 bytes uncompressed);
deterministic audit in `native_cpu_summary.json`, with SHA-256 of raw
`89fabe0b942607d0b39696e2139f5958a380cd68f7eb0f12e15bb6bc9b1b795e`.
Raw logs retain observed physical frame receipts, free decoder argmax,
EOS ranks when available, exact state hashes, input geometry changes
and native chemistry/trainer statistics.

| Seed | Arm | Exact content after A /4 | Exact content after B /8 | Correct content AND EOS after B /8 |
|---|---|---:|---:|---:|
| 8311 | stock | 0 | 2 | 0 |
| 8311 | typed | 0 | 2 | 0 |
| 8311 | sham | 0 | 2 | 0 |
| 8311 | opposite | 0 | 2 | 0 |
| 8317 | stock | 0 | 1 | 0 |
| 8317 | typed | 0 | 2 | 0 |
| 8317 | sham | 0 | 1 | 0 |
| 8317 | opposite | 0 | 1 | 0 |

All 16 A/B training phases executed 8 physical ticks each, each
with one actual spiking token update and three eventless target
opportunities, and each modified the native readout tensor. Native
trainer reported zero response/EOS tokens trained under these
spiking-only module settings; that does not contradict the measured
spiking updates, and must not be interpreted as complete assimilation.
Total: 128 training ticks, 16 spiking token updates, 48 eventless
opportunities. The readout delta norms were almost unchanged across
controls; physical response paths differed in some free outputs.

Per seed the classifier issued 4 correctly signed proposals and 4
unknowns on the 8 native prompts; neither seed produced a wrongly
signed admitted label. Both B training prompts were unknown, so no
B-training route intervention occurred. On each non-stock arm 8
route invocations were admitted across training/evaluation; 10 were
unknown and untouched, plus the paired fallback calls.
All eight arms had exact same-owner snapshot rollback. All eight
stock/no-grant comparisons preserved original pole SHA, identical
full per-case observed rollout rows (including physical receipts)
and owner state digest. No-grant controls used a prompt with unknown
typing in this native experiment; active known-label no-grant
equivalence is separately checked by the unit contract. Do not
generalize the native fallback result to every admitted prompt.

Across both seeds at post-B, typed has 4/16 exact contents, stock,
sham and opposite 3/16 each, but all four arms have 0/16 content+EOS.
All A cases after A are incorrect; after B all A cases remain
incorrect. There was no acquired A behavior to measure retention of;
a retention benefit or forgetting claim would be invalid. The one
extra content-only answer on seed 8317 is not a robust causal gain.
Native typing coverage, eventful acquisition, readout binding, EOS
and retention remain bottlenecks. The small test budget was selected
for feasibility and does not establish upper-bound performance.

**Next gate (Wave 3 — Contextual Dendritic Binding and Native
Acquisition):** use disjoint real domain and novel surface-family
annotations (including participant spans and role swaps), improve
native input coverage without relaxing calibrated withholding;
isolate the eventless transition and ensure stock can actually
learn/EOS before retention research; compare direct experimental
D1/D2 sensory and D3/D4 relational gates independently, not one
generic rotation. Only then add D5 provenance, D6 salience and D7
retention gates at matched physical ticks AND synaptic/chemistry
budgets. Require actual CPU/CUDA runs on both seeds and independent
held novel-role families. No activation/merge until these causal
gates show a reproducible gain.
