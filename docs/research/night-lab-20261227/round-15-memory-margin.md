# Round 15 — native CA3 margin geometry, role identifiability and hybrid gate boundaries

Base 4fb26f7c28603a8dcab3b4e4120e4d213ecb66be. **E5 I4 C1 R0 = 17**. Offline public synthetic CPU evidence, PyTorch 2.6.0 single thread. No production, official trainer, slot installer, original checkpoint, GPU, physics or learning policy changes.

## 1. Exact real-valued decision radius for an existing native branch

Consider the actual **cold** `ReadoutMath.clean_up_stimulus_in_ca3_attractor` with no query SDR and no recent-pole habituation. For a finite nonzero normalized cue u, a stored row w_i and its existing positive salience gain g_i, define

```
g_i = 1 + 0.15 tanh(salience_i - 1)
a_i = 0.30 g_i w_i
S_i(u) = max(0, a_i · u)
tau = 0.12   # existing native acceptance threshold, not a proposal
```

If target row t is a unique **accepted** winner, its strict decision region consists of `a_t · u > tau` and `(a_t - a_j) · u > 0` for all other rows. Since accepted target score is positive, ReLU on rivals does not change these comparisons. This yields an exact real-arithmetic distance to the boundary of the open decision region on the **unit sphere**, not a generic Lipschitz estimate.

For plane `n · v = h`, the closest boundary point and chord distance (when the sphere intersects the plane) are:

```
e = n / ||n||,  c = h / ||n||
p = normalize(u - (u · e)e)
v* = c e + sqrt(1 - c²) p
d = ||v* - u|| = sqrt(2 - 2 u · v*)
```

For pairwise tie h = 0 this reduces to `d = sqrt(2 - 2 sqrt(1 - m²/||a_t-a_j||²))`, where `m = (a_t-a_j) · u`. For acceptance/rejection use n = a_i, h = tau.

Take the minimum boundary distance over target acceptance and all rivals, or, for a rejected query, over all reachable acceptance caps. For chord perturbation less than this radius the real-valued strict region cannot change. A boundary/tie requires explicit policy and numeric precision care; identical rows have no strict winner certificate. Native scores use FP32, whereas analytic geometry here lifts native FP32 weights/salience multipliers to FP64. This is not a floating-point universal certificate; the measured native probes provide empirical slack checks. For an additive raw cue perturbation `||delta|| ≤ eta ||q||, eta < 1`, its normalized direction changes angle at most `arcsin(eta)`, implying chord at most `sqrt(2 - 2 sqrt(1 - eta²))`. Do not apply a raw magnitude bound directly as a normalized-direction bound.

### Native witness

Actual fixture: 4 seeds, one existing and 8 appended orthogonal synthetic poles, native serial memory imprint. Each receiver is queried through the actual native scoring function on a receipt proxy holding the exact same receiver-owned tensors, not a substitute scoring implementation. Full owner SHA unchanged. Query counts and nearest-boundary distances:

| Probe kind | Count | Smallest radius | Median | Largest |
|---|---:|---:|---:|---:|
| Retained old | 4 | 0.75981925 | 0.75981929 | 0.75981932 |
| Acquired | 32 | 0.74590482 | 0.75564132 | 0.76805633 |
| Absent orthogonal | 4 | 0.40356823 | 0.40356828 | 0.40356830 |
| Competing old label | 4 | 0.12678750 | 0.12678754 | 0.12678755 |

All 44 actual native winner/abstention results agree with the analytic choice; accepted score absolute difference <2e-7. Closest boundary type: 40 ties, 4 acceptance caps. **176 actual native directional boundary probes** at 0.5×, 0.99×, 1.01× and 1.10× angular distance to the mathematically closest boundary, all inside retain decision and all outside change it. 528 random-direction controls at 0.8× certified chord radius retain decision; no state change. Four additional actual single-pole fixtures cover both rejection and acceptance boundaries close to the threshold (radius ~0.00546/~0.00545), with 16 further boundary probes all as predicted.

The four intentionally competing old-label queries are **robustly wrong**: the stronger new pole wins, with a positive robustness radius. A large margin is no evidence of knowledge correctness. Native confidence geometry and heldout target correctness must be separate measurements.

## 2. Held-out role pair identifiability: distinct DHT episodes, merged CA3 trace

Reuse Round 13's actual native seeded VSA sensor and declared synthetic disjoint-family role corpus: four calibration paired forms, 12 evaluation families per seed, three seeds. Both distinct event directions contain exactly the same lexical multiset; their learned paired-view transport reproduces the exact forward cue, all 36/36. Targets are distinct opaque out-of-query IDs. Eval events are present in memory, not unseen knowledge.

Let u,v be two distinct unit cues, θ the angle between them, and `m = normalize(u+v)`. Both have the same midpoint distance

```
rho = ||m-u|| = ||m-v|| = 2 sin(theta/4)
```

For any deterministic memory selection from this **same input coordinate and fixed context**, if perturbations of radius at least rho are admitted for both distinct targets, the admissible sets intersect at this identical midpoint. It cannot return both distinct target labels. Therefore simultaneous robust correctness needs strictly smaller radius than rho (necessary, not sufficient). No optimizer or sharper top1 margin can remove this information constraint without changing the observation/disambiguating context.

| Real synthetic native cue geometry | Result |
|---|---:|
| Reversed role pair cosine range | 0.996792–0.999078 |
| Necessary maximum simultaneous robust chord radius | 0.0214766–0.0400585 |
| Median upper bound | 0.0277837 |
| Raw alternate-vs-reference chord range | 0.501280–0.922123 |
| Aligned alternate-vs-reference | 0, all 36 |

The actual FP32 common midpoint distances agree with the exact geometric upper bound to <8.84e-9 after unit-direction comparison.

**Actual native apical CA3 imprint per pair:** every reversed cue is above the existing 0.985 merge threshold. The first native `ReadoutBanks._imprint_ca3_pole` returns row0, its observed sequence is `unique`; when the distinct reverse target is imprinted, the second pole returns the **same row0**, and the existing safe sequence registration correctly marks the trace `ambiguous` and returns an empty episode trace. **36/36**. The existing external checked CA3 append rejects the colliding second cue 36/36; exact source unchanged. No installer is needed or desired: this is an actual representational limitation already caught by the native rules.

**Separate native DHT episode owner:** 24 episodes stored per seed, two distinct DHT IDs per family preserved. Same receiver queried with canonical forward, canonical reverse, common midpoint and valid syntactic novel-relation negative. 144 total actual observations, all exact receiver and sensor ownership hashes preserved. At the exact original cue DHT top1 forward 36/36 and reverse 35/36; native Pool C top1 35/36 and 34/36. At midpoint DHT chooses forward 21/36 and reverse 15/36; 34/36 retain both in top-five. Pool C chooses forward 19 and reverse 17, all report positive support, no correct "combined" label. Every one of the 36 absent novel-relation queries also gives nonempty Pool C support, with max score range 0.0279193–0.3623833. Thus distinct DHT addressability does not imply a robust apical trace, and neither retrieval nor a margin constitutes truth.

This synthetic cue-only test uses the real sensory projection/weighting in explicit temporal bypass, declared token IDs, and native readout/memory operations; it does not exercise full Flat context, real BPE segmentation, learned zone/mesh activity, live physical recurrence or G3. The apical readout and DHT are separate controlled owners using the same cue geometry; do not describe the result as DHT failing to encode its own distinct IDs.

## 3. Hybrid native score is discontinuous at SDR gate

The no-SDR certificate must not be used unchanged for the actual hybrid path. Fixed native SDR query selected from the real stored pole's own SDR row. At cosine 0.00999 versus 0.01001, the existing `cos_sim > .01` gate switches on nonzero SDR drive. Across four seeds actual perturbation chord is only ~2.000e-5; native hybrid cleanup switches from no accepted pole to pole0 with score **0.6055056**. No-SDR cleanup rejects both. No global smooth score bound across these branch boundaries can be inferred from no-SDR geometry. Full owner SHA unchanged; no threshold or policy changed.

For future fixed-SDR local geometry, while all cosine gates and ReLU regimes remain unchanged, each observed score is affine `S_i(u) = b_i + A_i · u`; candidate robust pair margin `S_t-S_j > ||A_t-A_j|| epsilon` and acceptance `S_t-tau > ||A_t|| epsilon` are sufficient inside that particular region. Verify distance to relevant native cosine planes 0 and .01 and fixed SDR/habituation branches **first**; if a branch may change, explicitly evaluate neighboring regimes or use a conservative union bound. Changing SDR itself and DHT quantization introduce further discontinuities. This extension is an analytic proposal, not tested or installed as a runtime regulator.

## 4. Recommendations for external trainer

- Native cue geometry before optimization: evaluate paired positive/negative role families, actual inverse assertions with identical lexical bag, raw vs canonical role cue distance and separate apical/DHT address outcomes.
- Seek faithful cue/trace representations that separate opposing meanings for the *actual* seeded native observation (possibly via additional genuinely observed role/temporal contexts); do not invent artificial zone inputs or bypass native conflict detection.
- Do not lower CA3 merge threshold merely to manufacture capacity: it cannot improve necessary cue robustness, and can hide conflict at training time.
- Use observed native perturbation budgets, content margins, exact source state and acceptance geometry as distinct feasibility evidence. Quantize branch robustness separately from continuous direction margin, test absence and exact observation collision, and only then validate held-out free native generation. These are offline research diagnostics, not a new linguistic truth threshold, not a slot installation decision.

## Verification

5 new focused diagnostic tests, plus existing R13/R14 native memory and CA3 compiler tests: **35 passed** (7.79s CPU), no failures. Reports and raw machine evidence (exact receiver hashes, full boundary points, native outcomes and actual role pair geometry) attached. Evidence SHA-256 `233b2188d9ac5894be209ffd9170d0b3efd5307b5d7e2773f01eb693a384254c`. Reproduce from repository root with `PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python docs/research/night-lab-20261227/round-15-memory-margin.py` and `python -m pytest -q tests/test_nightlab_15_memory_margin.py tests/test_nightlab_13_memory_alignment.py tests/test_ca3_batch.py tests/test_nightlab_14_memory_provenance.py`. Full G3, GPU, natural-language quality, and real perturbation envelopes remain unmeasured.
