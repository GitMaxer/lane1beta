# VSA 2.0 Stage 3 — Experience-Driven Semantic Morphogenesis & Hyperdimensional Grounding

**Detached Stream A experiment. Not a deployed native learner, HKB store, or proof of understanding.**
Supports [SYNARCH #114](https://github.com/GitMaxer/lane1beta/issues/114#issuecomment-8235374115)
and Stage 2's stable versioned atlas. Complements existing HMCE topology and
HKB-04 distributed-memory work; do not install a competing fact authority.
The input coordinate schema/sensor must be fixed within each caller-chosen
catalog namespace and context. Stage 2's chart metadata does not independently
enforce the sensor identity of earlier acquisitions.

## 1. Experience-driven inventory

A witness carries a 64D observation, scope, sensor version, opaque group and
source-content SHA256. Its numeric receipt commits to all fields. Input
provenance is caller-attested: a hash does not verify physical acquisition,
truth, independent sources, identity or semantic labels. No inferred witness
can enter acquisition. Group/source/feature duplicates across the current
partitions are rejected, and groups already recorded in the catalog are
refused. The historical catalog does not retain every original source digest
or raw vector, so source-digest replay under a different group across separate
batches requires an external source ledger. Neither training nor calibration
is allowed access to newly held evaluation samples.

For unknown FIT cues within one scope:

1. Construct a bounded 64D distance graph; radius = 1.35 times the median
   fourth-neighbor fit distance. Require four neighbors for graph cores; only
   connected core components of sufficient group support become proposals.
   Fit outliers/non-cores remain unassigned. No category names are supplied.
2. Freeze component centers and fit 95th-percentile extents (times 1.5).
   Assign independent CAL cues only if within that extent and separated by a
   relative-score margin. Otherwise abstain. These are geometry-predicted
   calibration assignments, not manually validated semantic concepts.
3. Learn Stage 2 covariance charts only if positive coverage and reviewed
   geometric contrast satisfy its independent gates. Contrast examples are
   explicit separate observations, not synthetic negatives manufactured from
   rejected queries. Compare actual held routing, not just ellipsoid support.
   A later birth cannot erase prior accepted stage calibration routes.
4. Stage all births in a fork and publish using existing digest CAS. Require
   fresh independent protected cues for every old active chart in scope;
   each must retain its winning chart and recoverable content. Existing
   archived records cannot change. Optional separate path protection checks
   existing active learned relations. Protection covers audited cohorts only.

The automatic split scheduler selects fit/cal points by the existing active
route, uses Stage 2's held gain/separation checks, and permits only qualified
descendant transport of protected historical cues. A chart with learned links
is not automatically split: requires explicit paired relation requalification.
Stage 2's explicit metric refinement remains available; fully automatic
revision benefit selection is not implemented. Max 1,024 witnessed rows by
default (including protection and contrast), max eight birth proposals, and
Stage 2's 32 exact-evaluation routing cap. Pairwise graph O(N² D), not
constant-time; no ANN or scale-up claim. The component discovery is geometric
density clustering; no claim of discovery of linguistic semantics. A matched
comparison against HMCE Dictionary/SpaceGraph on identical source data
remains required before runtime integration.

## 2. Hyperdimensional grounding

A key = (stable external identity, context, *ordered* role path, immutable
episode). Role names and identity are supplied by the source, not autonomously
discovered. For width H in {256,512}, the base Q is the first 64 orthonormal
columns of a normalized Hadamard matrix. Deterministic signed permutations,
keyed by codec seed, identity, context, episode and successive roles, create
B_k = P_role[n] ... P_role[1] P_episode P_context P_identity Q.
Order matters; fixed numerical operators are not a learned cognitive model.
The atlas assigns each incoming observed vector to an unambiguous chart;
pinned coordinates z_k retain exact namespace, ID and revision. No
label/target identity is used to choose the chart.

Shared bundle: y = sum_k B_k z_k = B z.

Direct unbinding B_k^T y has cross-talk. Joint read solves B z_hat ~= y
using least squares, with a condition gate (<=20 default) and residual gate.
No coordinate payload per key is persisted. Keys and provenance, including
the original chart hash, group, source hash and receipt, are stored as metadata.
The read recovers an address from the actual numeric bundle, not an external
coordinate table. Direct read is explicitly marked uncalibrated control only.
A full-rank system with K*64 <= H has at most H real degrees of freedom;
there is no exponential capacity claim. Test 3 payloads in 256D and 6 in 512D
(subcapacity with redundancy); square/full loads may be rejected for
conditioning. Flat exact coordinates would be smaller and also reconstruct
exactly. Segment lookup is indexed by key, and joint decoding requires all
segment keys; no open-ended content-addressable recall claim.

Append-only independent segments, compare-and-swap expected digest, observed
reconstruction gate (ambient L2 <= 1e-8), unique key/group/source SHA, and
checksum snapshots. Before/after with identical key and unchanged codec
Theta tests genuine new information in M but is recall of acquired evidence,
not prediction on unseen targets. Later append does not overwrite segments.
Chart revision/split cannot reinterpret the originally bound chart: hash
checks, exact archived version and decoded coordinates preserve the address.
No overwrite or revoke/correction semantics yet; new episode keys are
required. Do not treat immutable source metadata as authenticated facts.
Single-writer semantics only; no durable transaction across atlas/HKB.

`bridge.grounded_navigation`: read-only current observed cue, optional
complete typed microzone sidecar, current navigation, acquired candidate with
provenance, separate inferred candidate, state digests, no factual authority
and no write grant. This is a new candidate-sidecar dialect, NOT either HKB
256/512D microfield codec. HKB Event/Fact/Atlas remains the authority path;
the adapter neither imports nor writes HKB state.

## 3. Experiments

Commands at repo root (same PYTHONPATH as existing workflow):
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=experiments.knowledge_core_unification.hmce.vsa2_projector
python -m unittest -v "$M.test_morphogenesis"
python -m "$M.morph_benchmark" --seeds 2051 2052 2053 --out vsa2-morph-held.json
python -m "$M.native_morph_probe" --assets /path/to/verified/gpt2-parent --seeds 8311 8317 --out vsa2-native-morph.json
```

Exploratory synthetic seed 2045 and contract seeds 2046/2047 preceded final
measurement seeds 2051–53. Both waves present shuffled observations from
two separated latent clusters without labels. Held class mapping is an
evaluator-only mapping from chart center to latent center; this favorable
geometry is not a corpus benchmark. Held query sets are identical before
and after second birth; frozen M is measured separately. New grounding
episodes are a separate cohort, not used to fit or evaluate the discovery
model. Compare direct unbinding and conditioned joint decode, record every
refused bundle, conditioning, bytes, original history and future append.
Tests use float64; quantization/noise durability is unqualified.

The actual Flat pilot reuses the Stage1 authored four-axis challenge with
group/phrase splits, verified full GPT2 token assets and disposable CPU
organisms. An externally selected positive statement per authored group
enters acquisition with only opaque source identifiers and measured numeric
features; class names are evaluator labels (fit-majority chart mapping).
Independent authored contrast statements are separate. Compare stock64,
a fixed equal-width ordered superposition of three measured views, and
order-scrambled counterpart. Supervised same-fit nearest centroid and
nearest observation are reference controls, not discovery equivalents.
No native physical ticks, no checkpoint or source truth claim. Shared topic
and template families mean these authored groups do not prove source
independence or general linguistic semantics. A refusal/zero chart inventory
is an expected reportable negative outcome, not grounds to relax held gates.

### Held local result, seeds 2051–2053

| Metric | Measured |
|---|---:|
| Unlabeled first/second acquisitions | 6 / 6 charts across three seeds |
| Same held routes before second wave / frozen M | 288/576 each |
| Same held routes after second wave | 576/576 correct; zero wrong/unknown |
| Protected existing cue routes unchanged | 72/72 |
| Held routes after automatic split | 288/288, 3/3 accepted splits |
| OOD and midpoint routed | 0/144 each |
| Inferred/sham refusal atomic | 3/3 |
| 256D: joint / direct recoveries (ambient L2 <= 1e-8) | 36/36 / 0/36 |
| 512D: joint / direct recoveries | 72/72 / 0/72 |
| Frozen empty M queries unknown | 108/108 |
| Joint max ambient L2 | 7.15e-15 |
| Direct mean ambient L2 (256D / 512D) | 1.1293 / 1.3168 |
| Old bundle reads equal after future append / actual chart revision | 108/108 each |
| Old bundle read equal after parent split | 3/3 |
| Wrong ordered-role key routed | 0/108 |
| Grounding snapshots roundtrip reads equal | 108/108 |

Each width used four loaded segments per seed (3x64 and 6x64 payloads).
Numeric segment bytes vs exact flat payload bytes: 8,192 vs 6,144 for 256D,
16,384 vs 12,288 for 512D (33.3% higher, redundancy). Initial JSON snapshots
approximately 26.4 and 52.3 kB including metadata. Observed condition
ranges ~8.63–9.62 and ~10.69–11.75. Joint plus direct control reads (including
chart identity hashes and repeated solves) took ~0.30s for 12 and ~2.8s for
24 queries, respectively, in the local single-thread environment. This is
not currently suitable for per-tick readout; factorization/caching and
quantization need qualification. Flat exact memory remains a strong baseline.

All 51 local contract tests (14 new, 37 earlier including two exact pinned
foreign contracts) passed in an isolated namespace overlay. Full repo
CI separately reproduces and checks UKC discovery. Stage 2's complete
previous CI [52851162877](https://github.com/GitMaxer/lane1beta/actions/runs/52851162877)
and UKC Smoke [52851162944](https://github.com/GitMaxer/lane1beta/actions/runs/52851162944)
passed. Stage 3 actual native input results must be reported from its own CI;
no native conclusion can be derived from this synthetic report.
