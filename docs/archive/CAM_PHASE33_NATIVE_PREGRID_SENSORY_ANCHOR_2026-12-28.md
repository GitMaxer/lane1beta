# CAM Phase XXXIII — Actual native pre-grid sensory anchor ownership

Research only, parent 820849b7ea0829c84b991ca6082de5890a3a5cf2. XXXII's balanced binary bitguard cannot safely extrapolate to the native continuous domain. Native EC cosine grid projection and hard DG winner selection may discard cue identity before CA3. This phase preserves a distinct actual observed pre-grid input anchor and retrieves the actual stored native writer pattern only from an attested living episode.

## Scientific rationale / negative pilot

- [CA3 sparse structured connectivity](https://www.nature.com/articles/s41467-026-71914-x) and [CA3 mossy fiber input gradient](https://www.nature.com/articles/s41593-026-02388-9) (2026) motivate distinct input and recurrent roles, not a claim that the engineering raw-anchor index reproduces biology.
- [Distinguishing examples while building concepts](https://www.nature.com/articles/s41467-024-44877-0) (Nature Communications 2024) separates decorrelated and correlated pathways; preservation of an original observation and a transformed representation is analogous, not biological equivalence.
- [Population sparseness may set optimal Hebbian strength](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1013235) (2026), [Janelia plateau-gated one-shot continual recognition](https://www.janelia.org/publication/plateau-gated-one-shot-plasticity-supports-continual-recognition-memory) (2026) motivate a separately addressable one-shot trace with bounded confidence rather than unverified weight rewrites.

Exploratory native continuous pilot (independent other seeds, no release claim): centered raw CA3 cue DEV 70.3648%, nominal recurrence 35.333%, continuous bitguard 70.3706% (+5/86016 bits and 222 vs224 exact). Pilot centered/covariance and early-read variants best 69.5278%, below raw. We do not promote those unsupported changes. A grid-coded EC cosine scan could safely identify only clean inputs; the lossy transformation is the bottleneck in this synthetic domain.

## Mechanism / admission

Explicit scoped standalone native Hippocampus, original default behavior untouched. In actual physical `Hippocampus.step(...,learn=True)`, verify the **actual informative CA3 writer count increased**, then call actual `store_episode` with that tick's observed EC, DG and exact native CA3 writer vector (not guessed target or retrieved attractor). The native DHT store must add exactly one live ID and one resident native row. The real owner gains a typed `cam_sensory_anchors` ledger: exact pre-grid input FP32 tensor, actual tick, owner namespace, input SHA, actual writer/row digest, attested native DHT address. Non-language row, no fake token, no inferred chronology. Bounded max64 independent observations in empty disposable native owner, no eviction during write scope. Read scope validates living true DHT address and uniquely matching owned row digest. Does not reconstruct an evicted or ambiguous ID. Native actual DHT eviction test removes one ID; the stale raw anchor is excluded from read rather than resurrected.

At actual read-only hippocampal step, nominal CA3 still executes. Before native CA1 comparator, choose a source using actual query input, comparing cosine direction against the bounded actual resident raw anchors; alternatively same native encoded EC cosine or actual native DHT shortlist followed by raw cosine. Require score ≥ threshold and strict margin over distinct runner-up; no single-candidate shortcut. Target and known/unknown trial identity absent from the scoring rule. If admitted, read actual stored CA3 writer code via its native bipolarization. If not, explicit centered observed CA3 cue fallback, **not an attested stored memory**. Compare native and centered controls. All methods record actual candidates and sources; raw/grid/DHT diagnostic calculations are intentionally all performed, no throughput gain claim.

Development uses seeds 229/233, loads 16/32/64, three EC additive Gaussian noise amplitudes 0/.25/.5. Select per-mode threshold/margin only on DEV to maximize correct identity admissions with zero wrong and unknown admissions. Raw .75/.20; grid .95/.20; DHT raw .80/.20. Independent fresh reserve 257/263/269. Unique input identity distinct from potentially colliding CA3 code: reserve 327 unique writer codes among 336 writes (9 code duplicates), no false claim of unique code per source.

## Actual independent reserve results

336 actual native sensory-learning physical steps and native episode writes across 9 owners; 3 noise variants =1008 known input cases and216 unknown. Each treatment executes1224 actual native hippocampal read steps (not whole organism Life ticks), with exact unscoped native baseline comparison.

| Treatment | Correct stored identity admitted /1008 | Wrong known admitted | Unknown identity admitted /216 | Known bit accuracy | Exact CA3 code /1008 |
|---|---:|---:|---:|---:|---:|
| Native recurrence |0 (no scoped identity claim)|0|0|34.444%|0|
| Centered cue |0|0|0|71.107%|336|
| Encoded grid EC scan |336|0|0|71.107%|336|
| Native DHT shortlist + raw |290|0|0|72.436%|370|
| **Attested pre-grid raw scan** |**1008**|0|0|**100%**|**1008**|

The DEV raw scan similarly admits 672/672 known and 0/144 unknown. At reserve noise .5, raw scan admits all336 known; native DHT candidate shortlist includes only19/336 correct IDs. Overall native shortlist contains correct ID in376/1008; DHT-only completion thus misses many. This identifies a real architectural retrieval bottleneck. All 216 unknown **identity** admissions abstain for raw scan; however 5 unknown centered fallback outputs happen to meet the separate .95 nearest-bank bit-similarity diagnostic (same as centered and grid/DHT fallback). No claim that all unknown codes are distinct or that the system knows all unknowns. Known unique-correct code metric 954/1008 due code collisions, despite actual attested source identity 1008/1008.

Actual reserve raw anchors add43,008 tensor-data bytes (336 ×32 ×4) plus ledger metadata; not process-wide RSS. 6936 actual read score checks independently reconstructed from exact generated FP32 input bytes and actual owner anchor digest; 816 development and6120 reserve scoped native read ticks, plus1224 matched unscoped checks. Actual input/storage logic is not an external LLM, invented targets, or chronology. This is a **small bounded synthetic random continuous-input recognition task**, direct owned memory recall of previously presented inputs under noise, not unseen task generalization, speech, semantic understanding, scalable search complexity, real sensory data, production or G3. Future work: scalable raw-anchor index with stable IDs and safe bounded candidate expansion, explicit lossless anchor storage/persistence, local slow/fast parameter plasticity.

## Artifacts

- `cam_phase33_sensory_anchor_2026-12-28.json.gz`: raw native observations SHA256 `ea6156cd9c79cc7f8bc18b096720de4284d6630cf55d14527e2ddb4497e5ad05`.
- `cam_phase33_sensory_anchor_audit_2026-12-28.json`: independent audit SHA256 `cfff0d85ec421876d74e2b9018e19e22e93ff99a48d9b378eee7e605644df3e0`.
- Runtime source SHA256 `f55b4ab6902bec7863b214afa6b005b59353a002fd3a0dda0ac886fbfbb1ed7d`.
- Reproduce `python -m tools.probes.cam_native_phase33 --out /tmp/phase33.json`; `python -m tools.probes.cam_phase33_audit --input /tmp/phase33.json --out /tmp/phase33audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3288 passed**, 8 skipped, 15 subtests passed (303.63 s).
- NightLab/native generation: **1007 passed** (77.73 s).
