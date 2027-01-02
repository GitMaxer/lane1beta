# N62 — Exact streaming structured compact current source emission

Source baseline N61 `b5bb9e69`, code `27c659c3`, N60 `c012128b`; exact prior modified source fingerprints and dependency pins in `N62_SOURCE_PINS.json`. Detached research, no native/HKB runtime source changes, no graph expansion, no new decoder or ASAP path, no new source authority. G131/G132/G134 actual current-source algorithms unchanged. Existing N55, N59 and N60 defaults are retained; N62 is explicitly opted into.

## Mechanism

Existing N59 full producer constructs repeated nested G123 receipt bytes, decodes them into larger plan objects, encodes complete full JSON, and N60 then parses/re-packs it. The N62 alternative factors a private actual-result document seam and streams exact canonical **full-wire identity**. Actual current batch acquisition is unchanged and occurs first; only serialization differs. Outer/context counters and ordered inventory come directly from the actual batch. Each plan is canonically encoded exactly once in sorted-key JSON stream order, then its duplicate full bytes are discarded while SHA-256 and exact length are accumulated. The structured current document is normalized to the exact decoder-compatible JSON types, preserving shared object identity within the caller-serialized current operation. No retained full current JSON buffer, no repeated child JSON encode/decode, and no new persistent source cache.

Two private call-local bounded metadata memos are only serialization optimizations, not source evidence:

- Exact raw declaration key includes chart key, scope, context, knowledge time, labels, raw packet bytes, expected anchor and identity. Canonical role/cue/provenance declaration and per-plan local order remain exact; distinct raw aliases retain distinct requested packet identities.
- Exact typed actual BlockEvidence equality (frame SHA, typed role, status, full pins) reuses the already-produced canonical metadata dictionary/bytes across child serializers. Each plan still constructs its own exact local proof indexes. Only actual evidence returned by fresh source qualification enters this cache; no caller-supplied result or proof memo.

The N60 standalone compact wire itself is unchanged, with all paid shared tables in the same packet. The private structured packing seam uses exact same-object, immutable within-call metadata identity to avoid repeated canonical serialization of already interned rows; distinct values still require exact canonical byte identity. Pure public pack/unpack remain strict. N62 has explicit `structured_reissue` and `structured_expand_compare` verification modes:

- Structured reissue independently re-acquires actual current sources then produces the canonical compact packet directly from the actual structured document and streamed full SHA/length, compares exact compact bytes.
- Structured expand compare independently validates bounded canonical caller compact reconstruction first (malformed refuses before HKB). The new actual current full stream compares each chunk to the reconstructed full bytes; **not hash-only**. No current full JSON buffer or current compact re-pack. The caller reconstruction is used solely as comparison bytes, never as current source proof or stock metadata.

After exact comparison the **same N55/N59/N61 independent validation** uses the actual normalized current document, not a supplied proof or producer memo. It freshly validates actual source roles/knowledge time/cue/identity, residual/calibration evidence, current model policy, cell trace and numeric inclusion. The existing all-context completeness gate precedes one stock metadata read. Actual C64, ZAP, roles and archived event labels stay distinct, no verified native source association or physical clock incarnation. No execution, scheduling, training, dose, physical tick, factual/semantic target or old skill claim. Owner/journal-size guard after source acquisition and streaming, before and after pack, and before stock metadata; caller must serialize current owner.

Bounds are preserved by actual upstream preflight; streamed full-wire bytes cannot exceed 8 MiB and only one complete plan chunk is encoded at once. Declaration/proof memos bounded (8,192/16,384 entries), exact compact per-table and expansion limits unchanged. Existing defaults use the original noncached proof/declaration and compact parse path.

## Validation

4/4 N62 targeted tests passed. Exact streamed full SHA/length and reconstructed bytes equal old full, canonical compact equality across G131 single, G132 same-orientation and G134 distinct orientation, shared/split residual partitions, reversed contexts, raw aliases, stale local model/residual and zero-read cap. Byte mismatch of same length fails streaming comparison. Stream-size cap refuses before oversized full emission. Actual tiny Lane 1 two distinct incoming C values and separate acquired-role component stock window have exact same N59/G94 metadata, all actual HKB counts, unchanged role/ZAP state, zero dose/events/windows/ticks/training, original weights/clock/bank/HKB snapshot preserved. Cold same-namespace owner always re-read, foreign/old/same-value changed revision and malformed/forged source, role/time, context and trace refuse before any stock metadata. Mode-specific typed commitment cannot be silently changed; malformed structured expand refuses before HKB; actual source mutation during serialization fence refuses. Pure wire reconstruction still proves transport only, not source authority.

Independent two-worktree default parity: historical exact N61 and unchanged-default N62 both freshly produced the same 38 canonical N55 fixed/progressive, N59 full and N60 compact outputs (including low cap, stale and distinct contexts); exact SHA/length manifest `N62_DEFAULT_PARITY.json` matches byte-for-byte, SHA `1f9bddf0bd66413431ebf7948e9d245d3aac902510802fca33e867ad7cfaaa2d`. 30/30 combined legacy contrastive, calibrated interval, typed dispatcher, N59 contextual, N60 compact and N61 distinct-orientation observer tests passed (262.73s); no unresolved regression.

## Actual matched CPU and transport

G131 single 2 plans; G132 same-orientation 6 plans; G134 distinct-orientation 6 plans, each two actual original incoming C values, six panels × three paired repeats. Both sender and receiver actual source acquisition instrumented; all five routes exact 84/84 plan receipt equivalence, actual stock metadata unchanged. Source bytes canonical query+Frame; all compact table bytes paid. Aggregate sums of per-panel medians, total wall includes explicit caller commitment; process CPU sums sender and receiver separately. Since per-panel medians are taken independently, totals need not equal sums of component medians.

| path | actual HKB / serializers sender+receiver | source bytes | paid wire bytes | sender CPU ms | receiver CPU ms | total CPU ms | total wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| N59 full | 1,848 | 2,486,364 | 6,922,870 | 4,970.39 | 7,156.51 | 12,304.22 | 12,532.62 |
| N60 compact reissue | 1,848 | 2,486,364 | 1,233,018 | 6,666.20 | 7,205.03 | 14,178.97 | 14,301.45 |
| N60 compact expand | 1,848 | 2,486,364 | 1,233,018 | 5,943.56 | 8,093.35 | 14,785.43 | 14,950.26 |
| N62 structured reissue | 1,848 | 2,486,364 | 1,233,018 | **4,058.93** | **5,923.85** | **10,401.74** | **10,542.21** |
| N62 structured expand | 1,848 | 2,486,364 | 1,233,018 | 3,975.26 | 6,363.56 | 11,636.65 | 11,837.31 |

Structured reissue vs equivalent old compact: total process CPU −26.64% (6/6 panels faster; median paired speedup 1.434×), wall −26.29% (6/6 faster), sender CPU −39.11% and receiver CPU −17.78%. Structured expand vs old expand: total CPU −21.30% (5/6 faster, paired median 1.221×), wall −20.82% (5/6); smaller single calibration case not uniformly faster. Structured reissue also beats full default in this measured external observer comparison (total CPU −15.46%, wall −15.88% aggregate). It is a useful explicit compact route; not a universal model/native speedup or a change to defaults. G134 independent model math is still performed. All compact routes include identical 1,084,772 paid shared-table bytes inside 1,233,018 total: there is **no** compression or HKB reduction claimed over N60.

Strong pure gzip6 control on the already produced three distinct full/compact wires: 872,664B compressed full vs 169,426B compressed compact (5.15× smaller), exact decompression; codec CPU and exact sizes per engine in JSON. This confirms structural transport dedup beyond gzip here; gzip is not an admitted observer format. The structured path's wire is exactly the same N60 compact, so no additional gzip/transport advantage is claimed over it.

## Actual Python traced allocation peak

G132 3 contexts ×2 plans, same current HKB source acquisition (154 actual reads per route) and exact paid wire, existing stock component metadata. Two separately measured sender/receiver tracemalloc peaks per route, medians. **Python allocations only**, not RSS, native arrays, actual body size or whole organism memory.

| path | sender peak bytes | receiver peak bytes | actual current HKB calls | wire bytes |
|---|---:|---:|---:|---:|
| N59 full | 7,104,618 | 12,329,400 | 154 | 1,483,502 |
| N60 compact reissue | 7,588,391 | 8,268,683 | 154 | 215,580 |
| N60 compact expand | 7,532,447 | 9,956,032 | 154 | 215,580 |
| N62 structured reissue | 1,568,588 | 2,736,409 | 154 | 215,580 |
| N62 structured expand | 1,357,268 | 4,329,200 | 154 | 215,580 |

Structured reissue sender −79.33% and receiver −66.91% vs equivalent old compact route. Structured expand sender −81.98% and receiver −56.52% vs old expand. The exact caller full reconstruction in expand mode still costs memory; structured reissue avoids it. No HKB source read reduction or wire reduction relative to N60, because these are preserved exactly, not hidden.

Latest native source gate remains closed: multidimensional `a402a4a7` AGN9B/H has unchanged native runtime source tree and no accepted CAL, no independently current acquired old-skill proof, no EOS/language; physical open-mask pack counts are not delivered source responses. N62 improves external current geometric observer infrastructure only.

Reproduce with `python -m experiments.knowledge_core_unification.goa_orange_observer_preflight.benchmark_structured_contextual_progressive_observer`, optionally `--peak`. The two-worktree legacy canonical comparison runner is `benchmark_structured_default_parity.py` (execute from each exact historical/current checkout with corresponding PYTHONPATH). Source pins documentary only; does not bypass Wave42.
