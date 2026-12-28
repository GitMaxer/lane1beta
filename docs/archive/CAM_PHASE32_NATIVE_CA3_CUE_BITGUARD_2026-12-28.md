# CAM Phase XXXII — Target-blind per-bit CA3 cue correction

Research only, parent f91d9825f17b2be2e9a99406c0bb38a29b64ad4b. Phase XVII showed a small calibrated early-read advantage but even that underperformed the raw noisy cue. XXXII tests a different approach: only correct individual cue bits when the actual native trajectory provides a candidate flip and a separately fitted score supports the correction.

## Research and mathematical mechanism

- [Developmental emergence of sparse structured CA3 connectivity](https://www.nature.com/articles/s41467-026-71914-x) (Nature Communications 2026), [CA3 mossy fiber input gradient](https://www.nature.com/articles/s41593-026-02388-9) (Nature Neuroscience 2026), [recurrent connectivity and CA3 subregions](https://doi.org/10.1016/j.neuron.2026.06.010) (Neuron 2026) motivate heterogeneous recurrence and confidence under interference. No assertion that this engineering rule exists in vivo.
- [Selective inhibition in CA3](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1013267) (PLOS Computational Biology 2025) shows a model supporting stable competing engrams through selective inhibitory mechanisms; our output gating is separate from changing neural inhibition.
- [Redundancy maximization as associative learning](https://www.nature.com/articles/s41467-026-78777-2) (Nature Communications 2026) motivates distinguishing relevant cue consistency from uninformative recurrence. [CA3 sparse-to-dense coding](https://www.nature.com/articles/s41586-026-10537-0) (Nature 2026) motivates separate read/representation domains.

For each bit j, raw cue b_j in {0,1}; native recurrence produces actual states a_t. Define signed flip margin m_tj = -(2b_j - 1)a_tj, candidate if at least one actual iterate disagrees with b_j. Observe 17 features: bit, load, density, first/last/mean/maximum margin, temporal flip frequency, first/last flip, population first/last flip fraction, mean amplitude, relative maximum margin and interactions. Detached TRAIN labels are whether that cue bit is wrong (only known-target candidate cells). Ridge fit to target-error labels, standardized scores, **not calibrated probabilities**. Guarded output is b_j XOR (candidate_j AND score_j > threshold). Scores see no stored target, query labels, bank lookup, language token, logits or actual outcome at inference. The returned state is explicitly a cue/observed-trajectory hybrid, not a pure native attractor.

DEV chooses ridge/threshold maximizing known bit accuracy subject to zero separate nearest-bank false admissions (threshold .95; not native abstention mechanism). Locked ridge .001, threshold .5; DEV 36,983/43,008 correct bits, 0/288 false admissions. TRAIN 11/23/37; DEV 41/67; original historical test 71/83/97 was already inspected in detached pilot, so **independent untouched reserve** is 109/127/149/167/191. Exact underlying known/unknown target pattern IDs checked disjoint across TRAIN, DEV, historical and fresh reserve. Repeated noise variants within seed are paired diagnostic observations, not independent samples.

## Native integration and boundary

Scope exact disposable native Hippocampus, mutually excluded with prior fixed/adaptive controls, CPU FP32 binary single query, width 64, load [.125,.5], cue density [.25,.75], bounded <=32 recurrence steps. Actual CA3 read executes recurrence **once**; scoped capture records its real intermediate states; then the explicit bit guard computes returned binary code. Native final recurrence metrics retain actual meaning, separate candidate/selected bit counters. No extra diagnostic recurrence. Inactive original output/metrics unchanged. Off-domain native input returns ordinary unmodified native recurrence and explicit scope receipt. No new neural weights, live training integration, G3, GPU or speed claim.

## Actual independent reserve results

Five fresh seeds, 90 actual owner/load/noise/overlap fixtures, 1680 known and 720 unknown queries. 2400 actual guarded native calls, plus actual matched fixed and Phase XVII adaptive native calls. Nominal actual recurrence captured within guarded call; exact parity to independently batched ordinary native control. Raw cue is not a CA3 read.

| Arm | Correct known bits /107520 | Bit accuracy | Exact known /1680 | Unknown false admission /720 | Unique correct admitted |
|---|---:|---:|---:|---:|---:|
| Raw cue |86240|80.208%|0|0|0|
| Native nominal |77346|71.936%|81|85|119|
| Fixed DEV early |85579|79.594%|82|2|193|
| Phase XVII adaptive |85675|79.683%|83|11|193|
| New guard |91918|**85.489%**|96|2|294|

Guard vs raw: +5678 correct bits, **+5.281 percentage points**, with 10,794 initially corrupted bits corrected and 5,116 initially correct bits damaged. +5.806 pp vs prior adaptive, +13.553 pp vs nominal. 2/720 unknown false admissions (0.278%), not perfect no-match behavior and worse than raw cue's 0; substantial reduction vs 85 native and 11 adaptive. 64,173 candidate bits, 27,382 selected across known/unknown queries. 90 continuous single-query negative controls exactly unmodified. Historical matched cohort reproduces pilot 85.479%, 61/1008 exact, 0/432 unknown false. **Not a language or generalization gain**; synthetic balanced banks only. Fresh reserve shows effect within the studied generated family, not outside it.

Independent audit decodes exact captured FP32 state bytes, recomputes 17 feature columns, scores, candidates and selected bits, verifies actual recorded returned code and bit accounting, and checks prior native terminal parity. No synthetic recurrence replacement.

Actual native Flat physical generation bypass: three native trained owners, 128-cell CA3 domain outside 64-cell calibration, 180 actual read calls and 180 matched physical ticks per arm, 36 generated cases per arm, all 180 scoped calls explicitly bypass; outputs and pair metrics exact. 3/36 completed correct, 0/18 both-correct pairs in both arms: no language improvement. Need a stronger actual native domain transfer rather than extrapolating synthetic policy.

## Artifacts

- `cam_phase32_ca3_bitguard_2026-12-28.json.gz`: raw traces incl exact FP32 trajectory bytes, SHA256 `bfa087af4142e39f81c882ad1008d79bf247a16b00f5f7687b077da3e2b5bc84`.
- `cam_phase32_ca3_bitguard_audit_2026-12-28.json`: independent audit SHA256 `36648486570e693ca217bf483229ed5a6f52c89a32d3da3bdc5dbebff1f6a8ea`.
- `cam_phase32_native_bypass_2026-12-28.json.gz`: actual native physical bypass trace SHA256 `4b25cb74a51cd80add1658eec69863c1badceeee5a56640fa76115aa9cc8caa4`.
- Runtime source SHA256 `17d4835e41e82f83efb7af46b715e80848b2378e9ffc75cd17feb2d77f1dfabb`.
- Reproduce `python -m tools.probes.cam_native_phase32 --out /tmp/phase32.json`, `python -m tools.probes.cam_phase32_audit --input /tmp/phase32.json --out /tmp/phase32audit.json`, `python -m tools.probes.cam_bitguard_native_bypass --rule-from /tmp/phase32.json --out /tmp/phase32bypass.json`.

## Regression gates
- CPU contracts + all CAM tests: **3285 passed**, 8 skipped, 15 subtests passed (305.86 s).
- NightLab/native generation: **1007 passed** (78.65 s).
