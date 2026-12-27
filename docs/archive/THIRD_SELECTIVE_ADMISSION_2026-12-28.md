# Third selective admission — native evaluation + new research gates

Base `fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267` (its separate GitHub Actions
Tests and Python syntax **2/2 pass**, 7313 collected, 3326 CPU passed, 56
skipped, 32 subtests, 1006 Night Lab passed; see
[Tests 52178118208](https://github.com/GitMaxer/lane1beta/actions/runs/52178118208)).
Six independent engineering/research assignments and combined owner audit.
No protected G3 checkpoint, private corpus, new GPU job or experimental
active physiology migration in this promotion. Public runtime-source SHA256
`595948f5deb8b19fd34a2e633140f9098ce5fcd4c66dc2eb6a48aac7d924cc89`;
Git training tree remains `7ae0bdab2877bd1266a15aef10f58aeb85085e34`.

## Native evaluation: defer diagnostics, not integrity

`evaluation_context` previously traversed the entire exported runtime snapshot
at every entry solely to produce path labels for a hypothetical mutation
error. Now version checks and optional strict content verification execute
unchanged; only if they actually discover a mutated aliased tensor does a
diagnostic traversal resolve the first path of that offending identity.
A diagnostic-only exception cannot block actual source repair. The lightweight
snapshot, disk before-images, all version/content guards, exact restore,
external backup cache, pending-credit guard, nested restoration and RNG are
unchanged. Traversing the native `disable` plan no longer adds redundant
visited-set entries for exact builtin primitive types and exact `torch.Tensor`
leaves; subclasses/containers/custom owners use the original generic path.

33 focused tests passed on this specific native patch, including ordinary
and strict full owner restoration, learned weight mutation/version and
unversioned strict-data repair, corrupted/missing before-images, nested
transactions and real exceptions, first-path alias/cyclic container mapping,
actual native generation rollback and credit guards. Diagnostic lookup
failure including interrupted path traversal still repairs the aliased tensor;
error receipt explicitly says path unavailable.

Actual two-checkout CPU comparison on public GPT-2 BPE inventory **50,257
input tokens**, five output candidates, same seed71 fresh 16×1024, 4 actual
native free probes/arm, same 16 physical ticks, full-state hash restored after
every probe, committed decision trace bytes and literal responses/finish
identical. No additional learned state; this is a throughput probe, not a
language-accuracy result. One cold backup then 3 warm evaluations per arm:

| Warm median | fe508f8 | lazy paths | ratio |
|---|---:|---:|---:|
| Enter | 0.492 s | 0.304 s | 1.62× |
| Decode | 1.390 s | 1.465 s | 0.95× |
| Restore exit | 0.768 s | 0.699 s | 1.10× |
| Whole evaluation | 2.730 s | 2.540 s | 1.075× |
| Process max RSS | 2606536 KiB | 2587104 KiB | approximately stable |

Timing is one paired sequential series, not a noise-free universal speedup;
entry avoids the diagnostic traversal by construction, while end-to-end
performance includes unrelated physical decode and restore. Small 2×128
paired series (two independent launches each, 8/8 exact) was entirely
eventless: warm enter 0.399→0.245 s, whole 0.858→0.793 s. No output quality
claim from these small negative runs. Raw public measurement JSON and
reproduction command are provided. No use of private checkpoints.

## Explicit payload-budgeted CPU compression exception

`GenerationSnapshotBudget` is optional and stock compression remains the
default. Actual greedy read-only evaluation only, exact receiver/thread/task
lease, lease revocation after copied context or exceptional exit, and
reservation of unique eligible uncompressed storage before allocation.
Retained views/tracebacks remain charged; unsupported storage, overlapping
ordinary owners, out-of-budget or optional failure takes original compression
or rejects admission before native writes. No change to public checkpoint
format or exact rollback version/content rules. 17 dedicated CPU contracts,
20 existing rollback/strict content contracts passed (37 total). Separate
6/6 real stock default free results and process-local-pointer-only projected
state matched; actual raw within-owner rollback exact.

On the combined native 16×1024 public-BPE four-prompt paired CPU run, each
evaluation uses a fresh 1 GiB explicit eligible-payload budget. All four
responses, EOS/token-budget finish, committed decisions, physical ticks and
full restored owner digest are exact against stock on the same source and
against the original base's free traces. Each policy admitted 3 unpacked
snapshots, peak charge 805,306,368 bytes (768 MiB), no fallback, live
payload zero at exit, accounting valid. Whole warm median stock
3.050→1.644 s (1.85×); decode 1.705→.684 s (2.49×); peak process RSS
2,587,268→3,354,756 KiB (+~750 MiB). One paired sequence under shared
CPU load, not a universal speed claim: preserve stock on tight memory
and GPU. Payload cap does not include other process allocations.
[Raw measurements](THIRD_EVAL_BENCHMARKS.json).

## Wave42: exact bounded detached field/edge cache

Selected from `research/zano-neurodynamics` [b20209e](https://github.com/GitMaxer/lane1beta/commit/b20209e69c15dfce0377353ce412dea190b02888).
The held-epoch oracle executes a real native boundary before preparing a
constant field, independently witnesses exact dynamics, updates every
logical recurrence and both eligibility traces. No live clock skipping or
scientific claim. The actual SLL credit is exercised against native Mesh
settlement. Initial independent exact fe508f8 requalification: 11 focused
checks; 768 unique frame ticks /18 endpoint reps +128 constructed controls,
exact owner/frame signature; Full .182723 s, native Always .170747 s,
factorized .091321 s (1.87× relative to Always in this detached workload).
Three real SLL settlement cases /384 unique held ticks exact trained weights,
source/counters/readout/credit; ratio 1.24–1.46×. Wave41 predictor was 3.07%
slower than Always; no live scheduler activation. Full contract and
requalification: [FACTORIZE.md](../../tools/probes/zano_research/FACTORIZE.md).
On the combined native source, five relevant native definitions were
independently AST-compared exact (entire `CorticalSynapticMesh` plus zonal
projection, eligibility, MeshPopulationPattern, MeshChemicalSnapshot). The
full-file guard was re-pinned only after both native oracles and all focused
tests passed: final factorized/Always aggregate .101688/.181369 s = 1.78×;
actual held capture+settle 1.36/1.57/1.64×, all bytes/owners exact.

## Orthogonal results and pending gates

### Full-vocabulary lexical acquisition/retention, actual native BPE

Independent disposable CPU 4×256 native Flat, seed71, all **50,257 GPT-2 BPE
output columns**, no shortlisted inference, actual native physical event
features and greedy free decisions. Fixed non-W state throughout, all
rollbacks exact. Two full-vocabulary fits: centered Ridge (unsupported
columns collapse; useful control but not fair initialized competition),
and full-vocabulary CE freezing **every unsupported original column**
byte-for-byte. The latter is the meaningful full competition control.

- A: before fit 0/6 actual exact content+learned EOS, 8/8 eventful
  teaching positions; after fit 6/6 exact free, train4/4, new wrappers2/2.
  50,254 other output columns unchanged. A-only max trained norm grows
  to 7.896 in unconstrained CE: not a native sphere-legal release candidate.
- B-only: 6/6 B, 0/6 previously acquired A; real acquired denominator.
  Cumulative A+B: A5/6 (4/4 train,1/2 heldout), B6/6 (4/4 train,2/2
  heldout), all 12 actual responses learned EOS. 50,252 unsupported
  columns unchanged; old skill retention imperfect. The cumulative fit
  here retains the teaching feature statistics/rows; **not** an autonomous
  biological memory update. Both unconstrained/centered controls yield the
  same aggregate. Full A→B→role experiment 508 actual physical ticks,
  327.03 s; after AB+R, unconstrained CE A6/6 and B6/6; role train4/4,
  novel role heldout0/4 (immediate learned EOS in all four), both correct
  opposite same-scene/assignment pairs 0/2 each. Centered role heldout2/4,
  both opposite pair gates still0/2. **No role generalization.**
- Separate matched A-only source-sphere control: exact same initial full
  owner/W/non-W, all four prefill and eight physical feature hashes,
  unconstrained fitted W SHA. Projecting fitted directions onto the original
  native per-column norm yields 6/6 actual free exact+EOS. Crucially, a
  genuinely constrained projected-gradient full-vocab CE fit on that sphere
  also yields 6/6 (4/4 train,2/2 heldout), rank1 every first token,
  original 50,254 other competitors preserved. 28 accepted projected steps,
  objective86.899→74.391, max active norm1.0, max norm error3.54e-9, heldout
  actual all-vocab margins +0.2190 and +0.1779. 154 actual ticks. This
  rejects the claim norm inflation is necessary for this narrow lexical
  skill. Does **not** show sphere A+B retention, general speech or native
  learning of Cortex/Mesh/chemistry or self-improvement.
- Fresh 2×128 control remained onset eventless. Observer records actual
  recovery windows independently rather than fabricating discarded frames
  from decoder-visible suffix; 106 native free calls, 212 actual contiguous
  physical frames, 106 final-window decoder-visible frames; 24 teacher
  positions/36 actual frames, all 12 events were EOS. Exact source restore.

The experiment is intentionally offline/disposable, not installed on a live
checkpoint or a training policy. Original synthetic prompts only. Full-vocab
probe and exact observed receipts are standalone diagnostic artifacts, not
new native code. Full [report and compressed source receipts](../../reports/research/native_full_vocab_retention/README.md). Independently recomputed all exact
selected committed answer+EOS denominators directly from the three raw
ledgers, not from their aggregate alone. A later reporting-only revision
records actual checkout/runtime identity instead of relabeling reruns with
the historical reference commit; historical ledger bytes are unchanged.

### CA3 information loss and CAM lease repairs, research branches only

[dot/ca3-loss-aware](https://github.com/GitMaxer/lane1beta/tree/2feefa8e54698c509030bc4263ac818cff57b7e0)
corrects final fallback BPE loss after old recall abstention without changing
memory addressing. Actual 4×256 BPE: 2/8 assignment and 5/5 lexical stress
exact query+native feature collisions →0, all 13 paired events. On a
frozen old W two previously correct train cases were lost (3/5 retained);
separate refit train5→7/8, heldout4/8 chance, zero both-correct heldout
scenes. Default raw parity9/9, focused59 passed/3 skipped. Thus no main
activation or learned-state migration.

[dot/cam-eval-safety-phase12](https://github.com/GitMaxer/lane1beta/tree/cc6109a39194ac5393c3ac75b48b8793792908e5)
repaired stale copied native CAM scope, exact owner/transaction/thread/task
lifetime, preallocation bytes and CA3 calls before computation. Frozen
Phase XI extended57/57, rebased Phase XII47/47 plus1 deselected, inference
27/33 raw and 33/33 under declared process pointer/latency projection,
training 21/27 raw cross-process report fields and all six own raw
posttraining restores exact. Scientific Phase XII still fails all 47
jointly eventful fresh paired opposite EOS gates; 0/48 free both exact+EOS.
This remains research. Existing active source branches not overwritten.

### Wave28b trainer software repair (separate private package, not in main)

Actual archived v2 failed before fit because legacy selection preview
omits typed `foil_ids`. New staged runner preserves selected immutable
owner-validated `TraceRecord` via externally mapped historical IDs,
distinguishes explicit null from annotated foil, validates inventory/position
order and graph equality to historical fixed graph if source/capture bytes
are identical. Original CUDA guard, original pinned data/source/seed and
fixed objective preserved. 4 CPU controls pass, including actual small
native capture20/20 events, 90 physical ticks, finite fit 3 rounds
INCONCLUSIVE/no candidate; synthetic-feasible orthogonal control exercises
actual graph→fit→independent gate→candidate stage→18 native free-rollout
ticks with exact rollback. No full private G3 historical input retrieval,
no full 50,257 physical Wave28 training/refinement or GPU run. Separate
user-private repair bundle delivered, not copied into public repository.
Next G3 candidate must re-pin exact new main and materialized assets and
validate complete graph/trainer path before another explicitly authorized
GPU expense.

## Final combined admission

On exact combined code/CI commit `0a2fbf0809fd77268db932ade4cbfea2f7db36e6`,
full selected CI CPU command ran locally: **3370 passed, 56 skipped, 32
subtests passed**, separate **1006 Night Lab passed**, **7357 collected**;
zero failures. Four added focused files 44 passed (overlapping the selected
gate). The subsequent reporting-only detached diagnostic identity commit
`9b1afa2c97cab49fe7b1f0804c6ad2545b6a0381` changes no `ziwago/` or
`training/` bytes, adds one test; **10/10** updated diagnostic focused
tests passed on final checkout, source compilation and complete
collection **7358** passed. Do not combine overlapping test populations
or infer all collected tests executed. GitHub CI verifies final commit
separately.

Exact cross-checkout native regressions on combined runtime: 90 original
receipt scenarios, 12 actual native SLL present/predict/learn, and 54
Genesis +30 PDSR scenarios byte-identical to prior main. Complete JSON
SHA256 `4edcb257c2945459476783370963c6d66787a114f375fa086fae1c4e435b4d2e`,
`32b0fcd9a90acc6f7b04d38d63d528ed4ddd23c632075e0658284c4b83674255`,
`a76a2803e5d4ec3e54dad5e5bdfa87fbe46884c5134bc81af976ceb71387731b`.
Default evaluation and budgeted exact 16×1024 native free outputs/physical
ticks/initial state restores matched. Both independent Wave42 oracle CLI
entry points succeeded on the reviewed re-pinned combined source.

Research branches published as new refs only: CA3 Tests and Python syntax
2/2 pass on exact `2feefa8` as of 22:27 UTC; CAM syntax passed and Tests
pending on `cc6109a`. No main or prior researcher branch overwritten.
