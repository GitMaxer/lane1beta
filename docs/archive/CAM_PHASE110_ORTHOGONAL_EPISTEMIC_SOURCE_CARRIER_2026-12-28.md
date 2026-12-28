# CAM phase CX — fixed orthogonal epistemic carrier and actual source contrast

Research branch only. Explicit disposable read-only receiver and local W-only terminal fit; no runtime default, release admission, G3, GPU or main claim. Source: `4c5630723dd2279a0dc0ebc52d82107279eb32cb2a3051d636094be94806117b`.

## Mechanism

Existing simplex tangent encoding mixes physical epistemic state with the normalized mesh direction. New opt-in fixed carrier: construct four orthonormal private, deterministic directions B independently of the query, with no global/owner RNG advance. For unit mesh m, content c = normalize(m − B Bᵀ m); use x = normalize(c + g B z), where z is the existing unit simplex state code. Consequently Bᵀ x = g z / sqrt(1+g²) for any nondegenerate query, and content and state carrier are orthogonal. Gain zero is exact native identity; later decoder positions are untouched. A permuted split state direction is an explicit negative control; it uses the same norm and dimensions.

The source-contrast variant first takes the actual positive consumed episodic vector e, verifies current scoped native provenance, and forms m′ = normalize(m + 0.5g (normalize(e) − (mᵀnormalize(e)) m)). No normalized residual amplification: small novelty remains small. The split carrier is then applied to m′. No target, answer identity, vocabulary column, output mask, forced token, new external source, or evidence fabricated by the controller. Unsupported cases and subsequent positions receive no source contrast.

## Native qualification

Five independent acquired organisms, 4 columns × 256 cells, top-2 native cortical routes, repeat seeds 1181/1283 and fresh 1307/1319/1321. Each arm starts from identical actual trained W0 and obtains its own actual TRAIN bank under the corresponding representation, uses all qualified natural known EOS protections and the same bounded polished R=2 sparse local solver. Identical scope, initial preparation, source IDs, actual warm and query evidence before the cue; held keys never enter fit. 4 conditions × 5 organisms × 12 held cases × 3 policies (none/learned/eligible control), 1,269 free rollouts, 14,070 physical probe ticks (including conditional capture), 3,596 observed free decoder frames, 120 native terminal acquisition records/720 acquisition ticks. 15 actual isolated W-only writes. All owner anchors restored; all certificate calculations independently replayed and actual decoder argmax/native trace checked.

Learned phase-aligned arm, all owners, denominator 30 known + 30 invalid per representation:

| Geometry | Supported exact known | Invalid halt | Learned retry | Missed action | Correct among recovered | Physical ticks | W writes |
|---|---:|---:|---:|---:|---:|---:|---:|
| simplex | 16 | 19 | 12 | 8 | 10/12 | 698 | 4/5 |
| split | 18 | 21 | 16 | 4 | 13/16 | 758 | 4/5 |
| split permuted | 9 | 12 | 5 | 15 | 5/5 | 584 | 3/5 |
| split + actual source | **24** | **21** | **16** | **4** | **16/16** | 762 | 4/5 |

Fresh cohort only (18 known and 18 invalid, no post-hoc excluded rows): supported exact 13/14/7/**18** respectively; invalid halt 15/15/9/15. All ten recovered sources in fresh split+source yield correct exact content. Repeat 1181: 3→6/6 supported and 4→6/6 invalid halt, with all six needed actions. Repeat 1283: every fit is independently certified infeasible at radius 2, no write, strict raw output empty in all 12 held cases; remains a negative owner rather than a removed outlier. Fresh 1307 permuted direction alone is also infeasible, no write. 136 actual source contrast applications, all before first mesh and only verified positive sources. No unsupported learned content for simplex, split or split+source; two wrong invalid content outputs from simplex eliminated by the correctly directed split. Remaining 9 invalid empty outputs, including always-empty 1283, are not counted as halts.

The pure carrier proves fixed state coordinates and orthogonality (basis error on the order of 10⁻⁷), but TRAIN feature class-gap cosine does not improve consistently with split alone; source contrast improves it relative to split on each owner. This is a geometry and transfer result, not a proof of semantics or G3. More correct outcomes cost extra genuine retries: split+source learned ticks 698→762 (9.17%). Do not change defaults. Test more independent native organisms and ablate residual without split; radius and source representational bottlenecks remain separate.

Artifacts: actual compressed native receipts and independent audits for repeat/fresh in this archive. Validation: 3,493 CPU tests passed, 8 skipped, 15 subtests; 1,006 NightLab passed. Focused geometry and archive validation recorded below.

Final focused geometry/archive: 4 passed.
