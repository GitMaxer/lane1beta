# P93 — native checkpoint identity and exact versioned source/role transport

## Scope and compatibility

Latest common inspected `68afe63bb39dbf103883fd277a3244ce8cdf4de4`; native `flat.py`, `trainer_handoff.py`, `sdr.py`, `role_vsa.py`, tokenizer and full-vocabulary probe Git blobs match previous f8f9b59. Exact SHA pins in `native_capture.py`. P84's strict owner provenance contract remains: **no observed_at omission, normalization, fake clock, or reinterpretation of strict digest**. P88 external source+role lifecycle does not mean native Flat owns those objects. Here test actual stock native owner export, existing native checkpoint API and explicit exact runtime-state API, plus separate opt-in versioned streaming transport of byte-identical native checkpoint and external source evidence. No live production alteration; no native role frame/fact/row authority installed. Native checkpoint schema string `ziwago.checkpoint.v16.2` with full `runtime_version=19`; P93 external format `p93.native-checkpoint-envelope.v1`. Does not implement or claim legacy pre-v19 checkpoint schema conversion. The *legacy transport roundtrip* below means existing stock `.pt` preserved exactly and native current loader/migrations exercised, without changing its schema. No runtime/default/common/main edits.

## Actual owner and strict source provenance

Fresh stock native Flat/Coincidence SLL, 4×256 CPU, seed2963, all 50,257 GPT2 vocabulary registered, actual full four-tick frames, official assets. Two exact public archived source prompts from original CA3 role-certificate replacement receipt (`218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`): `The doctor follows the pilot.` and `The guard is followed by the doctor.` observed BPE IDs equal actual current Flat tokenization. 12 fixed alternating supervised presentations, explicit fixture response labels `pilot`/`guard`, stock spiking+dendritic+hippocampal training, unique native pair IDs, no new independently confirmed fact. **120 native training physical ticks,24 actual SLL updates,12 actual training-provenance records**. All observed record dictionaries, pair IDs/source text and real timestamps retained exactly: first `2026-12-30T13:25:32.231459+00:00`, last `2026-12-30T13:25:38.381866+00:00`; all 12 exact literals in receipt. Full strict source runtime digest `2ce74b6c83ff1c0d03b547057a710fc54e015e8a4bab8952a58e7cf244abd739`, no omit paths. Native owner state observed-record digest and full component root digests recorded; no field omitted, including RNG and caches covered by native export. Same P84 production `data_sha256(export_runtime_state(reuse_tensors=True,versions={}))` typed framing. Export checks borrowed tensor versions unchanged. Source frozen free panel: both source prompts and held `The unknown badge has no confirmed relation.`; actual public native greedy response, no target/answer injection. **3/3 eventful full 50,257 raw score distributions, 6 physical ticks each**, all three eventful immediate learned EOS, no acquired content answers. This is a genuine score/physical receipt parity test, **not an acquisition success**. Actual evaluation context strict rollback verified after each probe.

Actual production `export_checkpoint_payload(use_fp16=False,reuse_tensors=True)` and synchronous `torch.save` (without convenience setter that would change source loaded path before comparison): native checkpoint **182,297,035 B**, SHA256 `c1fead2480fefd080b48b9395c1880254cd6a4eb5a783b173c7f5218bb68b4e1`. Exact exported runtime tree digest equals source strict digest, all timestamped `language_memory_records` match actual native owner. Source owner digest unchanged during file save and attachment creation. Existing checkpoint contains actual native weights, projections, state, RNG and provenance; no native tensor dropped/downcast/reconstructed. Raw file retained for experiment, not published.

## External versioned attachment boundary

P93 manifest separately binds exact native checkpoint byte size/hash, strict full owner digest/runtime source/tokenizer/schema, exact complete owner/source metadata file and 13 external source/role packets. (1) 12 P73 source packets from the **actual current observed training pair IDs/source input BPE and original fixture text**; each metadata row binds native observed record index+exact native typed record SHA and actual observed_at literal. Native observed record stores decoded prompt/response, pair/source/timestamp; source token IDs independently supplied by the actual observed training fixture and native encode check, not hallucinated from weights. (2) one P88 canonical dense vs compact packed role frame from independent prior archived source receipt, declared P63 role grammar, actual source-owner encoder read only. Preserve external archive source scope, exact original BPE/source tuple and opaque historical archive q SHA as evidence, not owner role frame. Same native component role trace/column/score receipts across dense/packed. **Native Flat does not own P73 Sidecar or P63 RoleFrame**; checked normal owner attributes and exact owner digest unchanged by attachment work. External archived role frame coexisting with native checkpoint is descriptive source evidence, not permission to insert role memory or a claim current native owner learned a fact from this detached packet. P82/P74 registration/role authorization separate, not replayed here.

Transport A canonical: exact original stock file + 12 canonical P73 packets + canonical P88 external role envelope. B compact: zstd level3 streaming compression of exactly the same entire native file (not selective tensor/drop), 12 compact P73 packets + compact P88 external role envelope. Native checkpoint remains stock `.pt` at extraction, no in-memory whole-file transport buffer. Manifest exact data schema, fixed filename/member inventory, independent expected manifest and owner digest, size/hash of each file, plain and compressed native hash/size. 1MiB streaming read/write; 8GiB max native plaintext, strict decompression bound, bounded metadata and attachments, no-overwrite atomic extracted file, checksum and external expected native owner provenance. Seven synthetic transport tests pass: both modes exact legacy byte recovery, foreign manifest/owner pins, native/attachment corruption, unexpected members/existing target, coherently rehashed wrong compressed plaintext bounded refusal/temporary cleanup, version and timestamp inconsistency rejection. External manifest integrity does not authenticate source/fact truth or allow live writes.

## Actual native restoration: strict distinction

Both packed formats unpack exact byte-identical native legacy file at same legitimate destination pathname; each stock load performed on separate fresh disposable native owner (same target seed777, not training seed2963), native `load_self_contained_checkpoint(strict_schema=True,mmap=True,transactional=True,trusted_sha256=...)`. Native runtime tree loaded, ordinary schema validation, actual migration and observation-safe restore. Same output pathname for both transports intentionally ensures actual loader metadata parity, not deleting or normalizing path after load. Both actual native production-restored owner strict digest **equal to each other** (`9c47d1e112ab27aa08299794b8013ac982c797f84c2d7354fe75e91e58d9d84e`). However both DIFFER from original source strict full owner digest: **FAIL relative to source**, with exhaustive typed-tree diff localizing exactly two extra paths:

1. `core.chemistry_actuation_enabled=True`, absent in source tree, native migration report `legacy_checkpoint_runtime_default`, `weights_changed=False` (not silently assumed safe / no omission).
2. `core.loaded_checkpoint_path`, absent in source tree, set by actual stock loader to legitimate generated restore target pathname (path display pseudonymized by exact value hash in public receipt only; full original hash always computed on unmodified owner).

No other native tensor/scalar/container/root path differs within exact exported runtime coverage; every 12 observed_at literals and full record SHA remain exact, actual native source weight/decoder score behavior unchanged for 3/3 eventful full-vocab probes. Native migrations are real and their strict source mismatch is explicitly retained, **not** a transport fault and not a waived strict gate. Separate actual explicit native `load_runtime_state(payload['core_runtime_state'],remove_missing_attributes=True,checkpoint_mmap=True)` on each recovered payload restores strict complete original owner digest **EXACT** `2ce74b6...` with zero differing typed paths, timestamps all12 exact and all 3 full-vocab eventful probe receipts exact. This is actual native exact runtime-state restore API on disposable owners, not an instruction to bypass stock deployment migration or overwrite provenance. Both transports yield same strict exact-runtime state. Native production score/decision parity is separate from strict source parity; no acquisition gain. Every restoration (stock raw, stock compact, exact native runtime raw, exact native runtime compact) also requalifies 12 actual observed lexical source packet+native record links and four detached archive role component read receipts exact, no native owner mutation. Native exact/stock states checked before/after source-only free assays. All score SHA, winner/event/ticks and output/finish captured in receipt (3 events ×4 restore routes =12 exact actual distribution comparisons; baseline 3 events). Actual native training/clock no new write during restore beyond loader state transition; eval physically executes queries but rolls back strict owner.

## Complete measured envelope and native component profile

| Actual disk bytes | Canonical transport | Compact transport |
|---|---:|---:|
| Native checkpoint stored transport | 182,297,035 | 106,429,947 |
| External source + detached role packet attachments | 49,288 | 5,514 |
| Complete owner/source/provenance metadata file | 28,534 | 28,534 |
| Manifest | 2,419 | 2,423 |
| **Total** | **182,377,276** | **106,466,418** |

**41.62% complete checkpoint transport reduction**. Native file compression contributes almost all savings here (~41.62% of stock file); external packet saving separate (~88.8%) and source metadata unchanged. Exact shared native codebook weights retained in checkpoint, not magically removed; P73/P88 detached sidecar maps/tables are not serialized into the native runtime tree. Decompressed native checkpoint remains full 182,297,035 B. This is transport/on-disk cost, NOT resident native memory, peak device memory, physical computational/energy improvement. Compact role-frame remains external to actual native checkpoint; no actual native role bank compaction claim.

Actual measured synchronous stages (one run of this owner; component cold and warm file extraction not OS cache flush; no statistical latency ranking):

| Stage | Seconds |
|---|---:|
| Fresh source owner constructor | 19.193 |
| Actual stock training | 6.823 |
| Source full-vocab free probe/evaluation backups | 14.247 |
| Production native FP32 checkpoint payload export | .425 |
| Native `torch.save` | .739 |
| Baseline raw envelope pack / compact pack | 1.016 / 1.240 |
| First unpack raw / compact | .452 / .519 |
| Repeated warm unpack raw / compact | .794 / .446 |
| Fresh target native constructor raw / compact | 15.927 / 16.214 |
| Stock native checkpoint load raw / compact | 4.473 / 4.181 |
| Exact runtime-state restore raw / compact | 1.622 / 1.614 |

Process RSS sampled every20ms includes native tensor allocations, mmap pages and process overhead; actual sampled peaks: source constructor809,246,720 B, native payload export644,554,752 B, `torch.save`664,469,504 B; pack raw/compact248,471,552 /252,243,968 B in restoration process before target owner; stock native load canonical882,143,232 B, compact972,988,416 B; compare/eval peaks980,062,208 and1,011,171,328 B, influenced by mapped source copy, evaluation backup and retained allocator caches between serial modes. Per-stage RSS start/end/high-water and durations in receipt. No precise isolated native allocator/peak tensor heap separation measured, no unfair memory speedup claim (later compact starts with higher retained RSS). The native shared codebook and complete tensor tree stay exactly present. File size and byte identity verified by actual streamed SHA. Compression level3 only; no parameter tuning. Warm timing may be affected by OS page cache; not native system performance or energy.

## Artifact integrity / privacy / disposition

Generated raw native checkpoint is synthetic/disposable owner from two public archive source prompts and explicit fixture target labels only. Data-only `weights_only=True,mmap=True` scan traversed 149,379 unique container objects and 402,337 string keys/values, found zero strings containing `/workspace/`, `/tmp/` or `/home/agent/` in checkpoint; only twelve declared experimental training records. This is a specific path substring scan, not generalized privacy proof; no user private checkpoint accessed and no raw checkpoint published. Full raw result includes generated local restore target path, repo compact receipt records exact raw/typed path hash instead of exposing local path; original complete result SHA `ca25f64397cb39780f7532add1b317d400e6f1de057273bb4fff072a457100a3`. All owner fingerprints computed on unmodified native state, actual observed_at strings never altered or dropped. Canonical and compact manifest pins in receipt, legacy native SHA above. First restore transport preflight had incorrectly assumed numeric schema version; rejected before writing any package, corrected to actual `ziwago.checkpoint.v16.2`/runtime19 on **same** captured native file and timestamps, no retraining or post-hoc owner digest waiver. Seven synthetic transport tests passed; actual native two-format roundtrip performed once on same exact saved owner, not claim independently rerun source training with same timestamp hash. Native source provenance wall clock values differ naturally on reproduction. Both decoded native files byte-identical including timestamps and tensor aliases; both subsequent warm unpack passes also exact byte SHA.

**GO as optional exact checkpoint transport and separate source-evidence packet format; no default installation or claim that role frame already native.** Use production loader according to next engineering policy (strict original owner mismatch explicitly visible) or explicit existing exact runtime restore prototype only with independently authorized owner/record/fact scope. Future real integration needs authenticated native source identity, actual live role memory ownership boundary, independent acquired old/new exact responses and learned EOS, and full runtime profiling before any default promotion. No GPU/physiology/semantic performance proof.

## Reproduction

```bash
K="$PWD/experiments/knowledge_core_unification"
P="$K/purple_native_checkpoint_transport_v93"
A=reports/research/ca3_role_certificate_20261229/receipt.json.gz
B=/path/to/data/gpt2
W=/path/to/new-disk-backed-experiment
mkdir -p "$W"/tmp
export TMPDIR="$W/tmp"
export PYTHONPATH="$PWD:$K/purple_packed_role_lifecycle_v63:$K/purple_multiresolution_lexical_v73:$K/purple_composite_lifecycle_cost_v88"
python "$P/native_capture.py" "$A" "$B" --out "$W/capture"
python "$P/restore_owner.py" "$W/capture" "$B" --out "$W/restore"
python "$P/seal.py" "$W/capture" "$W/restore" --out "$W/RECEIPTS.json.gz"
(cd "$P" && python -m unittest -v test_transport.py && sha256sum -c SHA256SUMS)
```

CPU Torch/NumPy/regex, `psutil`, `zstandard` needed. Use disk-backed work path for actual native rollback/transport files. Do not compare source strict digest across reproductions with different actual observed-at values; compare complete actual source to its own exact restored native state and recorded stock migration diff. Large actual raw checkpoint not shipped; reproduction makes new genuine observed records and preserves their real timestamps within each independent cycle.
