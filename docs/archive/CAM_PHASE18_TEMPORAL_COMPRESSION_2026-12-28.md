# CAM Phase XVIII — protected predictive factorization of native temporal representation

**Experimental evaluation-only factor path, not a production compression
or accepted language improvement.** G3 not tested, no native weight
migration or main change. Phase XVI added a protected local temporal
eligibility seam; here investigate compressing the resulting learned
native representation while preserving previously observed old inputs.

## A. Stable protected mapping plus predictive low-rank directions

The current native temporal matrix E has size d×m (256×128 on the
synthetic coincidence fixture). After two actual training waves (old
native training, then Phase XVI dual temporal + paced joint projector),
capture real vector bins from all eventful legal old TRAIN prefixes
under the exact read-only anchor. Q is their orthonormal span.
Let P=I−QQ^T. Decompose

```
E = Q(Q^T E) + P E.
E_hat = [ Q, P E V_r ] [ Q^T E ; V_r^T ],
       = Q Q^T E + P E V_r V_r^T.
```

Q protects the original linear mapping for frozen old inputs:
Q^T E_hat = Q^T E in exact arithmetic. Both factor matrices are
rounded to native source dtype and verified with actual protected
mapping drift ≤1e−5. No factor is installed as a dense weight.

For actual new TRAIN source rows X (not targets or output labels),
the predictive method selects V_r from the leading right singular
vectors of X P E. This minimizes the squared TRAIN residual output
reconstruction error over rank-r orthogonal output subspaces.
Comparison same rank, same Q: weight-SVD picks V_r from P E,
random picks reproducibly seeded orthonormal output directions.
No external teacher, decoder, target-logit injection or reserve
fit. This is self-output reconstruction of the native representation;
it does not assert preservation of semantic information just because
the linear output is nearly reconstructed.

Count both factors' stored elements (Q and old coefficients included):
(d+m)(k+r), where k is old span rank. Only smaller candidates
are admitted. Rank grid 4,8,12,16,24,32; choose the smallest
predictive rank with relative DEV output Frobenius error ≤.10
before any reserve or fresh evaluation. If none pass, explicitly
abstain; an exploratory nearest-to-16 rank may still be measured
without deployment. Weight-SVD and random use the identical
chosen/exploratory rank, not their own tuned selection. Distortion
is measured on old/train/dev actual vector bins.

## B. Actual native factorized read path

A private experimental ContextVar applies (X L) R in place of
X E at both the ordinary base temporal-bin projection and the
coincidence architecture's actual population block. The present
native experiment supports just the exact native coincidence
architecture; alternative role/onset/scene codes are not admitted.
Require exact disposable receiver, read-only scope, source SHA,
prepared anchor and unchanged dense matrix identity. Scope clones
factors, validates dimensions, source dtype, smaller packed size
and old protected mapping against the unchanged live source.
The factor result itself is returned to the native computation,
never a reconstructed output-logit patch.

The source dense matrix is deliberately retained for exact rollback.
A diagnostic dense projection on the same input measures error on
each actual forward call; it is **not** returned instead of the
factor output. Therefore packed element/byte counts are a
representational storage estimate and not measured process memory
reduction, inference acceleration or even an actual dense
deallocation. The would-be compressed factor contents are not
exported as a new checkpoint. Normal inference and training without
the explicit scope are unchanged.

All four arms start from the same exact posttraining native anchor
and read-only quiet-settled state. Same native evaluation and
free-generation route; differences in their subsequent actual
trajectory are allowed, not hidden. Source old TRAIN, new TRAIN
and DEV families distinct; reserve model-unseen and new fresh
families kept completely out of fitting/selection. Collect actual
free native outputs, observed fork conditional signs and actual
event availability; compare old TRAIN individual free retention
against dense on the same anchor. Missing eventful rows are not
reconstructed or scored as successes.

```sh
python -m tools.probes.cam_native_phase18 --seeds 17 31 53 --out phase18.json
python -m tools.probes.cam_temporal_compression_audit phase18.json --out factor-audit.json
python -m pytest -q tests/test_cam_temporal_compression.py
```

## C. Native three-seed results

Source `944c306838add35f96660fb370ab242ebd41288f957cb5415ae4df4f0f88ecca`.
Seed 17/31/53, reproduced matched dual training 434/442/416 physical
ticks, 118/112/118 actual updates. Exact posttraining factor frontier
uses 4,360 evaluation ticks including 840 common calibration and
3,520 actual arm evaluation ticks. **288 native free cases,
720 native dot-exact conditional distributions (592 eventful)**;
144 canonical conditional pairs. All arm free/evaluation clocks match
within each seed (328/266/286 per arm including conditional).
Source dense weights preserved; independent audit checked every
factor receipt.

| Seed | Old span rank | Old / TRAIN / DEV vector rows | Selected residual rank | Packed fraction of dense | DEV relative predictive error | Old reconstruction error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 45 | 96/272/48 | 4 | 57.42% | 1.825% | 2.99e−7 |
| 31 | 30 | 64/196/32 | 4 | 39.84% | .895% | 2.70e−7 |
| 53 | 23 | 84/248/44 | 4 | 31.64% | .810% | 2.61e−7 |

All seeds select the smallest tested residual rank 4 by DEV only.
Packed sizes 18,816/13,056/10,368 elements versus 32,768 dense,
including old Q and both factors. Arithmetic storage reduction
42.58%, 60.16%, 68.36%, mean 57.03%; differing old ranks/data
coverage matter. This is hypothetical packed storage, not
actual released memory or end-to-end speed. All model methods
use those exact same residual and protected ranks.

| Method | DEV relative errors (seed order) | Actual projection aggregate relative error | Actual factor calls |
| --- | --- | ---: | ---: |
| Predictive | .01825/.00895/.00810 | .0088265 | 536 |
| Weight SVD | .03002/.06261/.04322 | .0103262 | 536 |
| Random | .03120/.06731/.04526 | .0106190 | 536 |

There are 240 actual coincidence population calls and 296 parent
bin calls per factor arm; 1,608 actual factor calls overall.
Predictive error is smaller in each seed's DEV and measured
native aggregate factor output; no language superiority. Maximum
protected mapping drift among factor methods 1.352e−7. Note
projection comparison includes dense diagnostic computation;
actual read uses factor output.

Every factor method produces **exact same observed free output strings
and termination reasons as dense on all 72 cases** in that arm
(216/216 comparisons). All dense baseline positives retained:
3/3 old TRAIN, 1/1 model-unseen reserve and 2/2 new fresh cases.
No gains; these six cases originate solely from seed 17. All arms
have 31/36 jointly eventful canonical conditional pairs,
**0/36 correct paired signs**, 0/36 actual free both correct.
Consequently the compressed path preserves existing measured
behavior, not newly functional generative language. All three
methods match the free observations, so the predictive advantage
is in numeric output distortion at equal packed size, not
better semantic performance on this tiny fixture.

## D. Default compatibility and decision

Exact Phase XVII comparison: no-scope default inference 27/33 raw,
33/33 under the explicit latency/process-pointer projection;
exact owner rollback and actual wake ticks. Default native training
agrees in initial, whole cortex, SLL, RNG, clock, training metrics
and native free receipt across three seeds. Full posttraining raw
hashes differ across processes; within-owner full restore exact
in each checkout. [Raw parity](cam_phase18_default_parity_2026-12-28.json).

Selected CPU contract + CAM: **3,234 passed, 8 skipped, 15 subtests
passed**, 254 selected entries (284.51 s). Six new focused tests
cover the predictive objective, all three methods, protected
mapping and packed geometry, source mismatch, rank validation
and default inertness. NightLab/native-generation seam: **1,007
passed** (90.33 s, not additive unique counts). Compilation/diff
check pass.

**Decision:** experimental protected predictive factor path is
functional under exact read-only constraints with significant
arithmetic parameter compression and no measured free-output loss
on tiny synthetic cases. No production memory migration or
claim of generalized retention. Next: actual chronological replay
and budgeted consolidation, and meaningful larger source diversity
before any factorized storage switch.

[Raw evidence](cam_phase18_temporal_compression_2026-12-28.json.gz),
decompressed SHA256 `cdc28f8a3bfdd3c8a5c1e220e7218e4ae1d56b936796a08a6551b42534173df9`.
[Receipt audit](cam_phase18_temporal_compression_audit_2026-12-28.json).
