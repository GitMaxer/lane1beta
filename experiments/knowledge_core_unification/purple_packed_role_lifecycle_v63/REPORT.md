# P63 — packed exact native role-frame lifecycle

## Why this follows P50/P53 without duplicating Orange

P50 qualified the additive local-edit algebra; P53 ran the actual native BPE encoder and role arithmetic, and localized cross-talk: all 180 untouched raw unbound vectors changed, yet none of their cleaned role traces or detached projector columns changed. P53 measured the dense FP32 aggregate and four dense 2048-bin vectors (40,960 B before provenance), but did **not** show whole component memory/time benefit. P63 retains exactly that code, candidate inventory, ordering, and cleanup, while changing experimental storage and execution only. The current common pin `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` contains `orange_hdc/banked_archive_compact.py` (detached banked archive transport/prefix varints), `versioned_bundle.py` (synthetic/versioned pointer store), `incremental_sbc.py` (compiled incremental sparse decrement for verified peeling); P63 is intentionally not an archive compaction or generic pointer/retrieval mechanism. It targets resident native **role-frame** edit, full four-candidate correlation, exact native trace initialization and guarded restoration. No change to common/production branch, runtime, native SLL, authority path or defaults. Base Purple `ec371f2e6a0d5c737549fd9137e11eae7f7d5b52`.

## Literature → specific engineering choice

- Archive #686 [Variable Binding for Sparse Distributed Representations: Theory and Applications](https://doi.org/10.1109/tnnls.2021.3105949): block-local circular convolution can be exact for specific sparse single-bind/known-factor classes, not arbitrary superposed multi-hot signals. Here use the existing native bijective coordinate/sign transform, not replace the binding operator or assume superpositions are lossless by themselves.
- #337 [High-dimensional computing with sparse vectors](https://doi.org/10.1109/biocas.2015.7348414): modular within-segment shift has an exact inverse for single-hot known factor. Real native slots can contain multiple active bits per block, so retain every bit rather than selecting one index.
- #233 [Efficient Decoding of Compositional Structure in Holistic Representations](https://doi.org/10.1162/neco_a_01590): loss/cost trade-offs of sparse retrieval/cleanup. Do not insert iterative subtraction, clipping or a new answer bank; instead compute the same exact native four-candidate scores with integer sparse correlations.
- #117 [Binding and Normalization ... by Context-Dependent Thinning](https://doi.org/10.1162/089976601300014592): thinning can be lossy/irreversible and conditional on support geometry. Deliberately do not use it as compression: bitmaps are lossless, no activity dropped or support normalized. These are engineering inspirations from prior archive analysis, not a biological claim or a reproduction of those publications' experiments.

The native four slot codes are binary, dimension 2048 (8×256), with native bipolarization `2c−1`. A bundle of exactly 4 such signed/permuted slots has values in {-4,-2,0,2,4}. Therefore store every slot as 256 bytes (`packbits`, little bit order) and bundle as 2,048 signed bytes. Compile all four native signed permutations by calling `bind_role` on uniquely indexed nonzero coordinates once. Each changed bit in a single authorized slot changes exactly one destination by ±2 with the native sign. Build a prospective aggregate via symmetric difference; refuse invalid integer extent or alias. No floating-point approximation or down-projection. Unbind in FP32 after gathering signed coordinates; preserve signed-zero bytes which would be lost if integer multiplication preceded conversion. Exact four-candidate correlation identity for raw restored vector `w`:

```
score(c) = dot(w, 2*c - 1) = 2*sum(w[j] for j in support(c)) - sum(w)
```

Absolute dot sum ≤ 4×2048 = 8192; all integer sums/exact FP32 native reference scores safely representable. The implementation uses bounded integer accumulators and the **same native basis order**, not a direct role-to-winner mapping. It invokes actual `k_wta_by_block` and `token_code_to_projector_column` on the selected candidate, with byte-equal independent `native.role_trace` reference. This optimization does not imply D64 sufficiency or reduce the physical role-code dimension. It would cease to apply without requalification if slot count, code format, operator, aggregate lattice, or score type changes.

## Frozen data and actual native component validation

Pin native `role_vsa.py` Git blob `65ca362a3fcca34189c1c6c2bb45da670ec991e0` and `sdr.py` `6782999f5f744400723de44b623ab90fbf7c9771` equal to common at the frozen pin; source SHA256s checked in `run.py`. Same official GPT-2 BPE vocabulary/merges and published `reports/research/ca3_role_certificate_20261229/receipt.json.gz` as P53; compressed receipt SHA256 `218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`. 60 actual archived replacement cases (30 distinct directed span triples, seeds 71/72), same fixed explicit grammar as P53, fresh actual native `CompositionalVSABPEEncoder` for each seed. NOT fresh owners, independent trained cohort, acquired answer validation or native physical trace execution. Static encoder tables exact 2/2. CPU Torch 2.6.0+cpu, one thread. All three arms have the same supplied role inventory, native vector width, exact source ticket guard and snapshot-check contract; no externally selected answer candidate and no gold answer in read. Dense-full arm recomputes native aggregate from all slots; dense-delta arm uses P53 local arithmetic; dense baseline state stored as immutable FP32 bytes for fair same canonical snapshot/restore; packed arm stores compact immutable bytes and sparse coordinate update. This dense-delta timing is our parity baseline, **not** an unmodified P53 runtime timing measurement.

| Exact check (per arm) | Dense full | Dense delta | Packed |
|---|---:|---:|---:|
| Initial native aggregate | 60/60 | 60/60 | 60/60 |
| Initial read tuple (raw signed bytes, 4 scores, winner, cleaned trace, 516D column) | 240/240 | 240/240 | 240/240 |
| Post-edit native aggregate | 60/60 | 60/60 | 60/60 |
| Post-edit read tuple | 240/240 | 240/240 | 240/240 |
| Untouched explicit stored slot payload | 180/180 | 180/180 | 180/180 |
| Non-edited cleaned trace + column equal to prior | 180/180 | 180/180 | 180/180 |
| Edited trace changed | 60/60 | 60/60 | 60/60 |
| Canonical snapshot restore exact | 60/60 | 60/60 | 60/60 |
| Read tuple from restored frame | 240/240 | 240/240 | 240/240 |
| Inverse edit restores original payload (epoch increments) | 60/60 | 60/60 | 60/60 |
| Read tuple from inverse-restored frame | 240/240 | 240/240 | 240/240 |

P53's limitation also replicates: **all 180 untouched raw role vectors changed** post-edit in each arm, despite exact retained cleaned traces and columns. No claim that physical event/read/learned score is unchanged. 960/960 complete read tuples per arm, 2,880/2,880 across three arithmetic/storage arms; not 2,880 independent samples. Packed edit touches 78–152 destination cells, median105.5 of2048 (changed support total 6,396/60). Packing still allocates a temporary copy of the full 2048-byte aggregate and decodes bitmaps for support detection; it is not O(k)-total time or an in-place native writer. Actual cleanup still computes all four competitors.

## Fail-closed integrity and mechanical tests

`RoleFrame` is single-threaded, with immutable payload and state-pointer commit after all validation. Caller-provided scope fixture contains current owner, epoch, previous exact snapshot pin, new source SHA and full frame receipt, exactly one authorized role. Reject replay, stale/foreign reads, overlapping/multifacet edits, invalid token IDs, source aliases across different spans (same role old/new or across roles), epoch exhaustion. Repeated identical spans may correctly have same code. Source tuple is retained and order-sensitive; P56 union alias remains a physical-code limitation, so the component refuses rather than pretends to encode different order. No native occurrence/row/fact/lease authority integration in this track, P58 is distinct. `edit_ticket_fixture` and `restore_ticket_fixture` are test constructors, never evidence of authority. Snapshot canonical bounded header includes live native role-operator digest, exact source tuple/spans, owner, epoch, format; body has SHA256. Restore requires external exact expected pin, current owner, epoch, source SHA; validates exact shape/no trailing data, re-encodes same role spans with **supplied current encoder** and independently reconstructs aggregate, so even self-consistent rehashed corruption fails. It does not authenticate the external caller, verify native lease or pin all encoder internals separately; same supplied encoder/current source must be qualified outside. No I/O race or multiwriter claim. A SHA is an integrity witness, not authentication.

Actual archived-source controls: 420 invalid edit tickets, 60 overlap, 60 invalid token, 60 replay, 240 invalid reads, 540 corrupt/stale/foreign or rehashed inconsistent restore attempts, 60 wrong operator, 60 trailing bytes refused; unchanged existing snapshots after refusal. Two actual native same-role ordering aliases and two cross-slot aliases refused, 2 initial collisions refused, two intentional same-span repeats admitted. No silent source replacement. Ten separately run synthetic mechanical tests: arbitrary valid integer lattice with signed zeros, sparse-delta parity even at dense binary support, repeated identical span tie first native basis index, 256 sequential changed-slot edits on deterministic synthetic codebook (all four roles, every role read after every edit), 32 intermediate snapshot restores; bit packing, forged rehashed payload/metadata, malformed schema, stale/foreign/overlap and immutable query outputs. Tests supplement actual archived-source component run, not physiological or semantic evidence. 10/10 pass. Actual-source `qualification.json` reproduced byte-for-byte from a second fixed run.

## Storage and CPU time (component only)

| Measure | Dense full | Dense delta | Packed |
|---|---:|---:|---:|
| Per-frame tensor payload | 40,960 B | 40,960 B | **3,072 B** |
| Canonical snapshot median size | 41,216 B | 41,216 B | **3,329 B** |
| Canonical snapshot min–max | 41,201–41,234 B | 41,201–41,234 B | 3,314–3,347 B |
| Full lifecycle median sec/60 archived cases | 0.44016 | 0.37188 | **0.30563** |
| Full lifecycle range sec/60 | 0.34458–0.47471 | 0.35709–0.42025 | 0.27894–0.38437 |

Per-frame tensor bytes down **92.5% (13.33×)** with exactly same code, not a dimension reduction. Canonical serialization bytes down ~91.9% (12.38× median). Packed-specific shared compiled maps: 24,576 B (four int16 index arrays and four int8 signs), excluded from per-frame bytes; for even one frame, compiled map + packed tensor payload = 27,648 B vs 40,960 B (32.5% lower). For multiple frames under one native operator it is shared. These are measured `bytes` payload sizes and NumPy `nbytes`, NOT process RSS or peak allocator memory. Excludes BPE encoder tables (identical shared), Python object overhead, transient arrays/torch tensors, cryptographic/hash metadata outside persisted snapshot. Full lifecycle benchmark rotates fixed arm order, 3 warm-ups and 7 measured reps each, setup kernel/BPE tables outside all arm timings; each 60-case rep constructs frame, valid edit, 4 reads, snapshot+ticket, restore qualification, inverse edit, 4 reads; all read outputs similarly shaped, checksum identical, no native read cache. Packed descriptive median ~1.22× faster than our dense-delta arm and ~1.44× than full; timings overlap and shared CPU workload may affect measurement. No reliable system-level speed, memory or energy claim.

After primary frozen benchmark, secondary check `resident_lookup.py` removes possible dense byte-materialization disadvantage: prebuild 60 actual component frame states. Dense side holds only resident FP32 Torch tensors and invokes actual native unbind, four reference dot products, k-WTA, initializer, with no dense serialization/copy each read. Packed side actual guarded `RoleFrame.read`. 240/240 exact read tuples before timing; alternating order, 3 warm-ups/7 reps, 240 reads per rep. Median resident dense 0.08448s (0.08271–0.10011), packed 0.06762s (0.06665–0.07090), ~1.25× descriptive lookup speed. This is post-qualification component microbenchmark; not additional physical evidence. Every packed read still decompresses selected candidate and calculates all competitor scores.

## Disposition / next integration gate

**GO as an isolated exact component / backup-format candidate, NO-GO for default installation or physical semantic claims.** Packing is a substantive implementation step: source-order provenance, local native role edit, full cleanup and rollback/receipt testing under compressed representation; all native component outputs preserved. It cannot solve P56 native order-union alias, P52 unknown emission, P57 global full-vocab teacher credit, G11 physical specificity or actual neural stability. Next combine *after* separate authenticated native owner/fact/row/epoch authority and registration-only old-state parity are qualified, then evaluate actual source→mixture→raster/spikes→read/credit, exact owner restore and full-vocabulary old+new learned EOS on independent states. Measure cold/warm native route including CPU/GPU data transfers and process/allocator memory before any runtime promotion. Keep common/main untouched.

## Reproduction

Run in pinned code checkout with CPU Torch/Numpy and official BPE assets (hash-checked by runner). The qualification is deterministic; wall timing is expected to vary. The archived CA3 receipt must be the exact source file that was previously published; no additional data downloads required.

```bash
P=experiments/knowledge_core_unification/purple_packed_role_lifecycle_v63
A=reports/research/ca3_role_certificate_20261229/receipt.json.gz
B=/path/to/data/gpt2
PYTHONPATH="$PWD" python "$P/run.py" "$A" "$B" --out /tmp/p63-qualification.json --bench /tmp/p63-benchmark.json
cmp /tmp/p63-qualification.json "$P/qualification.json"
PYTHONPATH="$PWD" python "$P/resident_lookup.py" "$A" "$B" --out /tmp/p63-resident.json
(cd "$P" && PYTHONPATH="$OLDPWD" python -m unittest -v test_lifecycle.py)
```

No new source files outside this isolated experiment directory. Direct native runtime remains unchanged.
