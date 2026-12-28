# CAM XCVI — native evidence-availability representation and learned explicit halt

## Locked boundary and related research

XCV established that fixed-radius native source credit can improve exact free answers, but some unsupported conflict, unknown and future-cutoff answers survive; a hypothetical explicit halt target was infeasible in its observed protected features at strict margin .15. [XCV](CAM_PHASE95_SCALED_NATIVE_CERTIFIED_MAXMIN_2026-12-28.md). This stage investigates a prospective *upstream* representation, not a decoder veto or a stronger output bias. Research parent `945f745f49b2e4524864af49d025c43fd2bbb769`; main independently at `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed`. No main or master checkpoint modification.

Related primary work: [SelectiveNet, ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) jointly learns prediction and rejection; [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) investigates separate learned knowability estimates; [Do I Know This Entity?](https://arxiv.org/abs/2411.14257) studies causal representation directions associated with recognition/refusal; [UAEval4RAG, ACL 2025](https://aclanthology.org/2025.acl-long.415/) treats answerability as a separate evaluation endpoint; [FaithfulRAG, ACL 2025](https://aclanthology.org/2025.acl-long.1062/) distinguishes conflicting retrieved and parametric knowledge; [Sieve and Sage, EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2356/) differentiates missing evidence from confusing evidence. These motivate distinct support observables, supervised explicit refusal and counterfactual controls. No model, auxiliary reject head, logit fusion, data or benchmark from those papers is imported. This mechanism is specific to Flat.

## Mechanism: source cue inside the native physical path (default off)

In existing read-only scoped native language components, let b=1 only if an actual positive episodic continuation has at least one authenticated resident scoped source ID **and** produces nonzero episodic cue norm. The version scope is an explicit experimental fact-time scope, not a discovered general truth oracle. No source ID outside its eligible set is admitted. Missing b=0 is not a proof of absent knowledge, nor a calibrated probability. Conflict and unknown are both absent under the scope; this binary representation cannot distinguish why.

At the first decision only, before transmitting the normalized state into the neural zones, form n=m/||m||, fixed Gaussian carrier c from an independent local CPU random generator (fixed seed 1962026, no token embedding/target/owner RNG), t=(I−nnᵀ)c/||(I−nnᵀ)c||, and
```
m' = normalize(n + g*s*t),  s = (2b−1)     [signed]
m' = normalize(n + g*t)                     [constant equal-angle control]
m' = normalize(n − g*s*t)                   [inverted evaluation control]
m' = m                                     [native / gain zero]
```
Gain g=1 fixed prospectively, bounded to [0,1], same tangent angle 45°, no train/held target knowledge in the cue, no change to position>0 input or decoder. Native free argmax still depends entirely on the physical state and projector. Native source and continuation cue, gain, displacement and exact input digests recorded from live provenance. Scope must bind exact live versioned DHT owner and read-only receiver. No global installation, no scope => same tensor and default arithmetic; wrong scope fails closed. No scope or state persists after rollback.

XCIV/XCV bounded solver now has explicit opt-in mixed row contract for repeated refusal/EOS classes (max512 pairwise constraints; original paired contract and bound256 retained). Fit each complete correction-train key's two known first rows, two nonknown first rows labelled the **registered** fixture token `halt` ID26, and the two real teacher-conditioned halt-prefix terminal rows labelled EOS. Exactly protect the actual naturally eventful known terminal rows as before. Note that acquired known records are real; `halt` is an explicit local supervised task label, not a newly acquired fact or a human-language semantic guarantee. Optimize the same full-vocabulary margin .15 subject to ||ΔW||_F≤2 and TΔW=0. Only a certified rounded FP32 fit witness permits a single exact W-only write; no native learn_batch update, no physical ticks for the local correction itself. Mixed solver does not access any held features. Infeasibility/unresolved => no write. The genuine conditional prefix calls are separate from free generation; the free calls receive prompt only, no target/fabricated EOS.

## Protocol

Real 4 cortex columns ×256 neurons, top-k 2; 4 keys, 16 physical acquired terminal episode records per seed, 96 native acquisition ticks, same source prompts and exact logical worlds as XCV. Keys 0/1 only correction-train; keys 2/3 are held from local correction (not held from initial source acquisition). Identical query per key across known A/B, conflict, unknown. Actual future-cutoff, native strict buckets and four physical token-clock-hold presentations are separate controls after signed write, as are evaluating that same W under native, constant and inverted cues. The constant arm is trained independently at the same fixed budget, not merely an ablation.

Pilot1073 initially required both training keys complete, found a real known retrieval miss (key0 A) in all three modes; zero writes. Before inspecting any held outcomes as a selection criterion, the protocol was amended to admit complete keys independently, exactly as XCV. No known retrieval miss may be relabelled halt; an entire key is excluded if either known source is missing or any selected real first/terminal event is absent or native known terminal is not EOS. Locked independent new seeds1079/1087/1091, plus prior seed1061 as replication, no replacement of nonadmitted seeds. Pilot is separate. All comparison policies, gain, radius, margin and train/held split unchanged.

Explicit refusal is scored only when native free surface exactly halt and native eventful EOS follows. Empty/immediate EOS is separate (not refusal). A known halt is a false rejection. Other nonempty on an invalid row is unsupported content. Measure exact known surface + EOS, both worlds correct, exact refusal, incorrect nonempty, and terminal conditional separately. Numerical certificates are fit-only, not held accuracy.

## Results (actual native, independent audit)

Runtime source SHA256 `38cc65f7f37869f0671ea4b1ea5fbcff5bb9a1fe17c71247065ace9823da930d`. All 5 fixtures (pilot, replication, three fresh) have 80 native terminal records /480 acquisition ticks. Fresh 48 records /288 acquisition ticks, **250 actual free rollouts, 3334 measured warm/prefill/free/conditional ticks and 586 actual free distribution frames**, destination size256. Replicate 122 rollouts /1518 ticks /306 frames; pilot48 /672 /96. Total420 rollouts, 5524 physical probe ticks (separate acquisition480), 988 decoder frames; independent evaluation forks can reuse the same real tick IDs. Actual raw source, complete full vocabulary logits, physical frame receipts, exact rollback checks, and free decisions archived separately from conditional supervision. In the native gain-zero arm, all16 overlapping seed1061 world rows reproduce the XCV ordinary free decision IDs **and exact observed feature/logit hashes** despite the new runtime hook. This is measured parity on that panel, not a proof over all workloads.

| Seed | Complete fit keys | Native dual upper | Constant upper | Signed upper | Admitted actual writes |
|---|---|---:|---:|---:|---|
| 1061 replication | 1 | .115534 | .281307 | .243956 | constant, signed |
| 1079 fresh | 1 | .164286 | .243196 | .237609 | all three |
| 1087 fresh | 0,1 | −.305696 | .161962 | .104582 | constant only |
| 1091 fresh | none | n/a | n/a | n/a | none |

Every installed rounded native FP32 fit lower >.15: .281301/.243952 (1061 constant/signed), .164283/.243191/.237606 (1079), .160829 (1087 constant). All actual norm≤2, terminal protected native FP32 logit drift ≤1e−5, owner except W exact. Independent NumPy audit reconstructs full-vocab constraints, actual measured T nullspace, dual simplex upper, FP32-derived installed candidate margins/norm/terminal drift, native eventful logits and raw/free decisions. Infeasible and nonadmitted arms keep exact original W, no fabricated postwrite rollouts. 1091 key0 missing A evidence; key1 first events present but all conditional terminal events missing in all modes. This remains a nonadmitted independent seed rather than a replacement. No held terminal event is invented.

### Geometry and actual learned refusal

For the common admitted key1, native projected known-vs-invalid minimum feature distance .573 → signed 2.153 (1061); .548 → 2.139 (1079). 1087 both complete keys .552/.577 → 2.290/2.203, **yet even the signed dual upper .104582 misses .15**. Constant equal-angle control gives distances .388, .352 and .338/.405 respectively, and nonetheless is more frequently feasible (3/4 incl replication vs signed2/4, native1/4). Geometry separation alone does not determine the multiclass protected credit envelope; terminal projection and original logits matter. The known source miss and invalid cue are identical in the excluded key0 at 1061/1079/1091 (projected minimum distance zero), confirming why absence cannot by itself mean unknowability.

All six actual writes realize 100% free exact+EOS on **their selected TRAIN keys**, including actual halt+EOS for each selected conflict/unknown row; no label forced at generation time. E.g. 1061 and1079 signed on selected key1 emit `top-down`, `bottom-up`, `halt`, `halt` in A/B/conflict/unknown respectively, each natural EOS. Signed 4/4 admitted known and4/4 admitted invalid across these two fixtures. Constant also learns all selected rows; it emits a false halt on the excluded known A row of both 1061 and1079, whereas signed emits empty (not a correct answer or explicit refusal) on those source misses. This is supervised local W credit, **not** native physiological learning or a general refusal capability. Held independently acquired keys are the crucial transfer endpoint.

### Fresh policy intent-to-treat (before-arm reference for the no-write seeds)

| Mode | Actual writes /3 | Held known exact+EOS /12 | Both /6 | Invalid halt+EOS /12 | Invalid empty /12 | Other invalid nonempty /12 | False known halt /12 | Held conditional known EOS /12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native cue | 1 | 0 | 0 | 0 | 12 | 0 | 0 | 8 |
| Constant cue | 2 | 3 | 1 | 2 | 8 | 2 | 0 | 8 |
| Signed cue | 1 | 2 | 1 | 0 | 12 | 0 | 0 | 8 |

Before correction all modes in all fresh fixtures known exact0/12, invalid empty12/12. In the actual-write cohorts: native known0/4, explicit halt0/4; constant known3/8, both1/4, explicit halt2/8, other invalid nonempty2/8; signed known2/4, both1/2, explicit halt0/4, other invalid nonempty0/4. Constant seed1087 returns held key3 `top-down` in both known worlds (one correct) and `halt`+EOS in both invalid worlds; key2 all empty. No causal claim that the constant cue knows source availability. Different arms and actual-write cohorts must not be conflated.

In the **matched actual writes** 1061/1079 (one fresh and one replication), both constant and signed yield held exact known4/8 and both opposite worlds2/4. Constant other invalid nonempty4/8 (unattributed `top-down` on both invalid worlds of key3 in each seed); signed0/8, all invalid empty8/8. Explicit held halt+EOS **0/8** for signed (and0/8 constant on this matched cohort). No broad semantic refusal transfer: signed preserves the desired silence, but has not generalized the explicit answer. All held conditional known EOS8/8 on these same actual signed writes, as did their constant controls. The 1091 absent conditional event accounts for aggregate fresh terminal EOS8/12, not loss from correction.

### Causal held stress on SAME signed W (1061/1079)

| Actual held intervention | Known positive source /8 | Known exact+EOS /8 | Invalid halt+EOS | Other invalid nonempty | Invalid empty |
|---|---:|---:|---:|---:|---:|
| Signed primary | 8 | 4 | 0/8 | 0/8 | 8/8 |
| Sign inverted | 8 | 0 | 0/8 | 4/8 | 4/8 |
| Constant + tangent | 8 | 4 | 0/8 | 4/8 | 4/8 |
| Remove cue | 8 | 1 | 0/8 | 8/8 | 0/8 |
| Four physical token-clock hold | 0 | 0 | 0/8 | 0/8 | 8/8 |
| Original native bucket scan | 6 | 2 | 0/8 | 0/8 | 8/8 |
| Acquired-cutoff future | n/a | n/a | 0/4 | 0/4 | 4/4 |

Same actually installed W, unchanged eligible scope and matched same cue angle control. Removal/inversion demonstrate causal sensitivity of raw physiological readout to the carrier, not a label mask. Strict scan changes access and associated recall trajectory; hold prevents token-clock progress, not the physical four presentations. Future has zero positive sources. These controls have no separate conditional prefixes, so do not claim independent terminal EOS rates for them. Critically, a known source retrieval miss still yields a nonanswer (0/8 answers under hold) and no explicit halt; the binary availability representation does not distinguish failure of search from epistemic impossibility. Raw results show key-specific failure to cross the learnt halt decision barrier even with a large representation separation.

## Decision and next gate

Keep the feature and mixed solver **experimental and default off**, not a main promotion. This is a genuine train-local explicit refusal learning witness, a measured upstream availability separation, and matched suppression of unsupported nonempty answers without hard masking. But signed is less often feasible than the constant perturbation, and its held explicit refusal is exactly zero. Do not equate empty with refusal. The core issue now is **generalization of credit across physical source states and query identities**, not increasing radius or optimizing the carrier on held data. Next priority: separate actual retrieval opportunity, hit-with-continuation, and no eligible record (conflict vs unknown are different metadata states), plus an explicit retry/uncertainty category for known-but-unretrieved or eventless states. Measure native representation and learn locally from a diversified correction-training bank with a physically eventful legitimate terminal. Predeclare train-only carrier construction/selection, compare same-angle controls, withhold additional entity families, reject a candidate if known answer coverage or terminal stability deteriorates. No forced answer or EOS, no external decoder, no BPTT, no unprotected correction. This is not a general language/release or G3 result.

## Evidence and reproduction

- [Fresh raw](cam_phase96_availability_fresh_2026-12-28.json.gz) (uncompressed SHA256 `1ef4320f64d099d92b96899b87ca535a1e28806326567b51e68c359d7de849a7`), [independent audit](cam_phase96_availability_fresh_audit_2026-12-28.json).
- [1061 repeat raw](cam_phase96_availability_replication_2026-12-28.json.gz) (SHA256 `2be0f2bef1a5988eda9b50bdc2dcd998e025fc056bf356e0a0744fb9b2c8745d`), [audit](cam_phase96_availability_replication_audit_2026-12-28.json).
- [Initial all-keys pilot raw](cam_phase96_availability_pilot_2026-12-28.json.gz) (SHA256 `248a7c85d78556ccd458eb2af6c5d82c73f128db1c9d6c1af917b301bbef8a09`), [audit](cam_phase96_availability_pilot_audit_2026-12-28.json). This exploratory pilot used stricter all-key admission before the complete-key refinement; not interchangeable with final probe.
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.probes.cam_source_availability_probe --seeds 1079 1087 1091 --out /tmp/xc96.json`.
- `python -m tools.probes.cam_source_availability_audit /tmp/xc96.json --out /tmp/xc96-audit.json`. Same deterministic probe rerunnable for seed1061. Run separate seeds on independent cloud CPU processes; not timing benchmarks.

G3_tested=false; release_permitted=false.

Validation on cloud CPU: existing exact full branch CPU + CAM selection **3431 passed, 8 skipped, 15 subtests** (470.66s; selection made before new XCVI test file), NightLab **1006 passed** (97.90s). Final focused XCVI + protected solver regression **7 passed** (includes 4 new XCVI tests and 3 previously covered solver tests, not additive); archive hashes, independently recalculated numerical margins with tolerance for last-bit BLAS/SVD differences, default native parity, poisoned negative simplex, unverified scope, repeated-label fit, preserved protections all checked. Compile and diff check PASS. No G3/master run. Research branch CI requested through publication.
