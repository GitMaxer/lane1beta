# CAM Phase XXIX — Actual lossless resident episode tensor packing

Research only, parent f5cd75289766317d6e53a01f8962bcd28d47a760. Unlike Phase XVIII's factor arithmetic while retaining dense source, this is actual compressed native episode bank storage: original clone-owned dense tensor objects are released, native readers decode rows on demand. No production checkpoint or live training enablement.

## Scientific rationale

- [Spens & Burgess, Hippocampo-neocortical interaction as compressive retrieval-augmented generation](https://pmc.ncbi.nlm.nih.gov/articles/PMC13447824/) (Nature Communications 2026), [authors' code](https://github.com/ellie-as/hippocampal-neocortical-RAG): compressed gist and unpredictable details support reconstruction; importantly, schema prediction can distort episodic truth. We first require **lossless** compression of actual native stored detail. No LLM, learned reconstruction, inferred missing truth or lossy quantization.
- [BrainTrace](https://www.nature.com/articles/s41467-026-68453-w) (Nature Communications 2026): memory scaling via structure and shared traces; motivates measuring physically stored bytes rather than theoretical element reduction.
- [PRAC](https://proceedings.mlr.press/v306/li26je.html) (ICML 2026): spectral compression and variance; separate future approximate pathway, not part of this lossless experiment.
- [Zep temporal graph](https://arxiv.org/abs/2501.13956) preprint: retain immutable evidence and changing facts; exact current native trace identity must survive storage.

## Codec / admission
For each actual CPU dense native tensor, preserve exact logical bytes, dtype and shape. Choose minimum byte payload among raw, bounded lossless zlib, and binary bit packing only if data are truly binary **and** decoding compares byte-for-byte, including signed zeros. No float16 cast or value rounding. Exact full logical tree digest verified after explicit decode. Dict/list/tuple/scalar data structure preserved with immutable descriptors. PackedEpisodeBank is a list-like read-only owner with no durable decoded cache; actual native indexing, iteration and sliced reads materialize individual rows on demand. Scope requires exact disposable native Hippocampus, bounded episode count and digest, not a production checkpoint migration. The dense owner list is actually replaced, no backup dense episode arrays retained in the packed owner; a baseline snapshot is separately stored on temporary disk for experiment restore. All dense source tensor Python weak references checked released after garbage collection; this is not a process-wide RSS measurement or proof no allocator caching.

Native episode store, DHT repair, REM preflight, generic runtime export and logical digest on packed bank reject before mutation. Explicit unpack verifies exact logical tree and restores ordinary dense native list. Generic hashing/export blocked deliberately: ephemeral decoded tensor identities can be recycled in memoized native fingerprint/export; this avoids silent corruption and transient whole-bank densification through ordinary snapshot path. A full production-compatible checkpoint codec remains a future phase.

## Actual evaluation

Three seeds; 24 actual native terminal episodes with explicit Phase XXI chronology. Exact trained baseline snapshot to disk; restore same state, replace actual live bank with packed list and release previous dense owner objects. Native DHT direct and PPR calls using actual observed address, 48 actual physical Life ticks per seed with learning disabled (no wraparound evaluation snapshot that would materialize whole bank), actual retained/explicit language evidence from real native output. Native strict isolated hippocampal SWR with actual language apical callback (not physical sleep) applied on same owner. Baseline vs packed compare every graph result, physical tick ID, cortical spike digest, CA3 prediction digest, raw actual language votes/diagnostics, actual SWR receipt, apical/sequence weight hashes and exact final bank digest. Explicitly rejected attempted store/repair/REM/export/hash before mutation; unpacks and restores exact original receiver.

| Measured total across three independent owners | Dense | Packed |
|---|---:|---:|
| Actual resident tensor backing-storage bytes / actual encoded payload bytes | 92,160 | 20,652 |
| Accounted shallow data-tree Python objects + tensor storage / packed metadata + payload | 153,465 | 136,635 |

77.59% tensor payload reduction, but **10.97% accounted whole-tree reduction** after measured metadata overhead. 192 original dense tensor objects, zero live weak references after replacement. 24 graph addresses, 144 actual physical ticks, three actual strict isolated native SWR calls; all baseline/packed receipts exactly identical. 27 actual native apical updates; native strict sampling chose no attested CA3 predecessor edges in these interleaved banks (0 accepted, no invented transition); sequence digest exact but not positive sequence-learning proof. 2466 on-demand episode row materializations, no persistent decoded cache. Small observed timing sample dense ~.595–.647 s, packed ~.641–.670 s, packing .061–.087 s; no speedup claim. RSS, GPU memory, training memory, checkpoint file size, production persistence, G3, and language generalization unproven.

The actual descriptor and per-row Python container overhead consume much of tensor-payload benefit; next phase use safe bounded compact whole-row bytes/descriptor representation plus portable exact pack/unpack, then validate real checkpoint integration separately. Do not ignore metadata cost.

## Artifacts
- `cam_phase29_packed_episode_2026-12-28.json.gz`: lossless raw native trace, SHA256 `6a3bd942571f41f24fb1b59f61474c6753d5e6039f32eb1cb6f75388228fcde6`.
- `cam_phase29_packed_episode_audit_2026-12-28.json`: independent audit, SHA256 `cc40aca5a379b0be0775f261300a737c1a7ea9a23ec6448358b0d6df635ea4cf`.
- Runtime source SHA256 `179d05cd7ee3689e1534b30a50731b46071e0e29a4cffced247115de68dbaee8`.
- Reproduce `python -m tools.probes.cam_native_phase29 --out /tmp/phase29.json`; `python -m tools.probes.cam_phase29_audit --input /tmp/phase29.json --out /tmp/phase29audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3261 passed**, 8 skipped, 15 subtests passed (286.79 s).
- NightLab/native generation: **1007 passed** (79.31 s).
