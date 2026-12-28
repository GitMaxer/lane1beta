# V588 — portable pinned history archive and separate fresh-source qualification

**Detached research continuation of V587** `63bb679badd5f09ce0f5ccdd5a468594bfb190fa`; native receiver `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed`. Native source and Wave42 source qualification are unchanged. Implementation: [native_knowledge_archive.py](../../../tools/probes/deep_research/native_knowledge_archive.py). The archived data is **knowledge metadata and provenance**, not live native checkpoint, source documents, reconstructed stored token values, or validated factual truth. No live journal is restored from historical metadata. No route changes, default activation, optimizer/neural state changes or external answer generation.

## Mechanism

V587 established an immutable per-source bitemporal journal and audit head, but no disk format. V588 serializes exactly the typed V587 audit (rows, claims, provenance binding, including original observed step/tick, operation, value digest and evidence receipt digest), under one versioned canonical UTF-8 JSON schema. Sorted fields, no whitespace variation, no pickle, tensors, code, target token lists or query vectors. SHA-256 digest of exact encoded bytes, byte count and journal head form an **out-of-band expected pin**. Receipt SHA and journal head remain their original logical digest scheme, not replaced by ordinary file hash. Archive admission checks byte count and SHA before parsing; rejects duplicate/unknown fields, noncanonical bytes, floats, nonfinite values, invalid UTF-8/integers, schema/record violations, truncation and incompatible chain. Existing V587 audit verifier is reused to verify complete predecessor and transaction order, source/owner binding metadata and chronology, no repeated observations. The pin must be obtained independently and kept current; an attacker supplying both arbitrary archive and trusted pin is outside the threat model. Not a signature or source authentication.

Restore produces a frozen data-only `RestoredHistory`, not `NativeKnowledgeJournal`. A separate forward interpreter reproduces the per-source bitemporal selection at requested valid and knowledge time, then resolves agreement, withdrawal, conflict or unknown just as in V587. Historical hash/digest is not a value or eligibility. Archived transactions cannot be mutated, appended to, rolled back or rebound to an owner using this API. Every projection is explicitly `execution_permitted=False`.

POSIX publication uses a private exclusive same-directory temporary file, file fsync, atomic no-replace hard link to the absent final name, directory fsync, and removal/fsync of the temporary name. Reader opens only an explicit final regular file without following its final symlink, checks exact file size before bounded read, then verifies pin and schema. Existing names never overwritten; a process dying before link cannot publish; dying after link can leave an orphan temporary link that a loader never adopts. If failure occurs after link, publication outcome is uncertain; verify expected pinned final bytes rather than assuming rollback. Caller owns trusted directory path; no concurrent parent rename; durability depends on storage honoring fsync. Tests simulate process termination and injected I/O errors, not hardware power loss. Canonical byte codec is platform-independent Python; **filesystem publication/load adapter tested on Linux/POSIX only**, Windows durable no-overwrite adapter remains open. Max encoded bytes 24 MiB, max 4,096 V587 rows. These are envelope and record bounds, not Python peak RSS or a hard allocator budget.

## Fresh observation gate

A restored history cannot pass V586 query receipt validation or issue native eligible IDs. A *separate* newly constructed V587 journal must admit actual current native observation and validate an actual current V586 exact query receipt. Then `compare_fresh_observations`:

1. Revalidates the live eligibility under actual current native owner/window and live journal head. Latest archived knowledge time only, same valid-time and directed key.
2. Refuses the same journal genesis; refuses if archived metadata is unknown/conflict/withdrawn or current native eligibility is not agreement.
3. Requires exactly the same active source set, operation (including applicable withdrawal), source content SHA, validity interval and exact native value digest; no missing source or stale fallback. Each selected fresh observation's step must be beyond every archived step in that same source/trajectory lineage. Combined historical and new V587 chronology must be feasible and un-reused, including earlier history.
4. Rechecks native receipt before producing an immutable diagnostic comparison with only old/new version hashes and scoped live receipt digest, **never** IDs/answer tokens/execution permission. A separate verifier recomputes comparison and rejects stale or altered comparison.

This gate cannot prove that caller-attested chronology represents real-world independent evidence or that source content is true. In a separate process the new native observation may have the same local numeric episode ID: identity is scoped by fresh independent journal genesis and actual native ownership, not that integer. New source or corrected value requires a different knowledge-revision procedure rather than silently equating it with the archived claim. No automatic replay of old teacher targets, no resurrection of expired/retracted rows. This step compares independently re-observed current claims and does not continue a cross-session mutable source chain or recover original native weights/replay payloads.

## Reproducible cross-process native experiment

Six matched writer/reader process pairs, seeds 5881/5883/5887, capacity 16 and 64 (paired repeated source streams, not six independent corpora). Writer creates 40 controlled synthetic source observations through actual `DualHippocampus.episodic.step`, `store_episode`, V586 exact receipt and V587 journal commit. Fixed stream asserts, conflicts, corrects and withdraws with finite valid intervals, plus background revisions. Then all eight initial primary DHT episode IDs are absent from resident memory: normal eviction at 16, explicit DHT removals at 64; underlying replay payload not erased. Writer publishes, independently computes reference grid using an ascending per-source interpreter, closes the native window and exits. Parent retains pin and expected reference hash. Reader process gets **only file path, external pin and fixture seed/capacity**, never original native owner/weights or reference grid. It restores complete historical grid and parent compares exact digest. In a new owner, reader independently reconstructs the controlled external source fixture rather than deriving target values from archive digest. New native physical stores include active positive claims and withdrawal evidence; external step/tick fields are synthetic caller attestations, not measured native physical timestamp. No actual natural-language free answers, no independent real-world source or G3 corpus.

| Capacity / seeds | Writer physical ticks and writes | Automatic DHT evictions | Explicit DHT removals | Restored historical comparisons |
|---|---:|---:|---:|---:|
| 16 / 3 | 120 | 72 | 0 | 3,690 |
| 64 / 3 | 120 | 0 | 24 | 3,690 |
| Total | **240** | **72** | **24** | **7,380** |

All six archive pin/head/chain and historical reference digests matched after process restart. Each pair further ran actual new native observations for four controlled scenarios:

| Fresh source scenario | Diagnostic result | Count |
|---|---|---:|
| Same claim, all sources/withdrawals, strictly later chronology | matching fresh observations | 6/6 |
| Reused original chronology | refused comparison | 6/6 |
| Changed exact value, sources conflict | live not eligible | 6/6 |
| Required source missing | source set changed | 6/6 |

Reader physical ticks **114**, including actual subsequent native mutations; all 24 old reobservation receipts refused after new native state mutation. 24 corrupt/truncated/extended/wrong-head archive attempts refused. Native logical owner state and torch RNG unchanged across 240 writer commit and 138 reader commit/comparison checks. Each returned result explicitly non-executable. Six independent reader processes did not possess writer native owners. This is diagnostic lineage/eligibility and not independent language-learning or semantic ground-truth accuracy.

Archive metadata only: six encoded 40-row archives 37,371–37,377 bytes each; summed 224,248 vs equivalent pretty JSON 304,210 bytes (26.3% smaller by whitespace-free encoding, not compressed neural storage or RSS). POSIX publication measured 3.11–4.93 ms and load 4.72–30.94 ms on this small CPU experiment. No speed claim relative to other file formats; outlier retained.

Additional **format-only** stress, artificial binding/receipt digest fixtures without physical native evidence (intentionally not authorized as live):

| Rows | Canonical bytes | Pretty JSON bytes | Encode ms | Decode and verify ms |
|---:|---:|---:|---:|---:|
| 128 | 120,549 | 163,092 | 14.68 | 11.58 |
| 1,024 | 979,663 | 1,319,678 | 75.92 | 97.77 |
| 4,096 (max V587) | 3,937,149 | 5,297,068 | 286.98 | 452.36 |

All three formats restored exactly, 192 additional historical comparison rows passed. This qualifies bounded serialized metadata scale, not actual 4,096 live native observations or measured whole-organism memory.

## Reproduction and limits

[Raw run summary](summary.json) includes external pins, independent writer/reader PIDs, historical hashes, comparison statuses and raw timing. [Targeted test output](pytest.txt): **166 passed**, including 14 new archive tests, V587/V586, existing native version route, hippocampus, compactor, source qualification and research offline checks. New negative cases include corpus-free roundtrip separate interpreter, corrupted/noncanonical bytes despite repin with prior head, duplicate JSON field, bad schema/clock, malformed nested JSON, symlink/FIFO/overwrite refusals, injected fsync/link errors, competing real subprocess publishers, process death immediately before/after atomic link, source chronology reuse and incompatible step spacing, changed source/value/interval, stale receipt and missing positive source. [Wave42 source gate](source_gate.txt) unchanged. Selected CPU suite, not a full native-suite or power-loss guarantee.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_knowledge_archive_v588.py --out /tmp/v588-summary.json
python -m tools.probes.prepare_wave42_release_source_qualification --record wave42-release-01d21b2
python -m pytest -q tests/test_deep_research_native_knowledge_archive.py tests/test_deep_research_native_knowledge_journal.py tests/test_deep_research_native_dht_version_window.py tests/test_cam_dht_tuple_intern.py tests/test_dual_hippocampus.py tests/test_hippocampus_audit_fixes.py tests/test_v25_hippocampus_i17_regressions.py tests/test_integrated_hippocampus.py tests/test_zano_source_qualification.py tests/test_research_native_version_routes_offline.py tests/test_deep_research_v_offline.py
```

## Next gate

A cross-session source lineage extension with immutable archive generation pins and explicit fresh-source correction/withdrawal transactions, including independent pin retention, Windows durable publisher and interrupted generation pointer tests. Then held-out source document revision with real native language observations, native free recall without answer routing, actual stale-fact suppression and retention of established skills. Compare current native policy against version-aware experimental mechanism, with missing/contested source and real G3/scale gates maintained. A digest archive alone does not grant durable retention of original source content or competence; original knowledge must still come from separately qualified native/source evidence.

## Current-main receiver cross-check (main advanced during V588)

Main advanced independently to `8b062c2f1d95aae4cd34eb0c88a55b65e3a6bc44` during this phase (BG admission, strict Mesh clock, ACL-related native changes and new detached qualification). Rather than claiming that the old native source pin covers this receiver, built a **fresh detached worktree at the exact current-main SHA**, applied the V586–V588 commit series without committing to main, and ran its newly provided P1ACLS source gate. [New gate](main_current_source_gate.txt): passed at runtime package `ceaafb0f9aa23e2abbda6449a7440957215cd3d869b3c5a718dec931f3b2dc7d`. [Expanded targeted tests](main_current_pytest.txt): **236 passed, 5 skipped** (includes changed BG/Mesh/ACL tests; no new native edits from this series). Full cross-process [repeat on current receiver](main_current_summary.json) independently completed all 6 writer/reader pairs and all three metadata format stress sizes; all original comparison counts, exact historical oracle matches, fresh/negative statuses, stale/corrupt refusals and archive sizes reproduced. Independent session hashes intentionally differ. This establishes targeted compatibility with that receiver, not merge or full native qualification. No prior gate was altered.
