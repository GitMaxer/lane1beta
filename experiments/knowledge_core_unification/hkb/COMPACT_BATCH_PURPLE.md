# Purple: generation-pinned compact read and source-local structural repair (P6)

Detached research; no runtime, native model, GPU, source authority promotion or
main/common changes. This builds on the compact precision and fast structural
planner from P3/P5. The goal is to measure complete read/refresh costs, not
assume that better compression makes a geometric memory faster than direct
packed address memory.

## Mechanism and limits

- An immutable compact generation has an address-to-page directory, exact
  epoch/journal tip, manifest of page seals/layout modes, source owner and
  independent raw-layout and actual compressed wire byte budgets. Cold
  allocation uses the existing fast conditioned raw structural planner; this
  is conservative, **not** a newly optimized exact compressed-budget planner.
  Actual compact wire totals (including directory, source fingerprints,
  manifest, page seals and index) are checked before admission.
- Reads validate generation and selected page seal, decode each touched page
  once per bounded batch (1–256 queries), verify each distinct selected source
  slot and its full factual content against current Atlas, then verify the
  epoch again. No decoded fields escape except actual requested results.
  No persistent content cache; missing addresses and stale/invalid generations
  carry no result. Selected bytes are verified at read; unqueried corruption
  is not promised to be detected until full refresh/inspection.
- Optional bounded LRU stores only immutable layout matrices A and validated
  FP64 duals, keyed by width/seed/geometry and exact address/mask structural
  signature. The full rank, conditioning and dual residual gate are checked
  on construction. Re-decoding validates the surviving-coordinate residual
  and current factual gate. Proof revisions and source values are absent
  from cache keys/entries. Every new batch recomputes geometric content.
- Single-writer `SourceTracker` captures the actual `KnowledgeBody.Change`
  from wrapped write/revoke (including cross-context event dependents); no
  caller-supplied invalidation list. Epoch and journal length must advance
  exactly one, or zero on replay. Untracked changes refuse; an immutable
  captured chart journal has an in-memory seal. Old epoch reads refuse.
  Source scan visits active members of only invalidated charts and earlier
  affected address entries. Changed pages still reacquire all their slots.
  Full old page integrity is checked before reuse; generation manifest rebuild
  and existing-page traversal are not O(1). Pruning only after all dependent
  generations advance; no multi-writer atomic snapshot or arbitrary memory
  attacker guarantees. No changes were made to KnowledgeBody or Atlas.
- Three layout locality policies: pooled bucket (same original scopes/time/
  predicate/direction), strict context (no cross-context page), and sticky
  (same pooled initial plan, preserve unaffected pages on structure changes,
  retain prior width/mode if capacity and geometric conditioning allow, else
  plan only surviving affected addresses; new addresses get separate groups).
  Hard budget failure refuses; no silent global rearrangement or eviction.
  Sticky may accumulate fragmentation and require an independently admitted
  maintenance/repack policy over long horizons; not tested as a production policy.

## Matched batch panel

Fresh seeds 21301/21307/21319, typed actual source worlds of 48 skew,
72 mixed and 108 skew identities, independent witness pairs, exact masks,
one actual revision and two-witness revocation per world. For each phase,
same deterministic six 1/4/16-query random and local batches per size and
locality, plus whole addressed corpus audit. Ten arms: compact scalar,
grouped, 1MiB/8MiB factor cache; packed flat grouped on same page layout;
uncompressed FP64 grouped on same layout; stock HKB scalar/grouped with
same source checks and one generation check per batch; packed flat
per-address with global full source refresh; strongest direct packed flat
delta with authentic same source chart tracker and one shared directory header.
All **681/681 positive +12/12 negative** whole-corpus audit, and
**2,239/2,239 positive +29/29 negative** scheduled occurrences per arm.
No native Ziwago free response or EOS claims; typed synthetic sources only.

Median of per-phase/world medians, milliseconds per whole query batch:

| Arm | 1 random / local | 4 random / local | 16 random / local |
|---|---:|---:|---:|
| Compact scalar | 15.95 / 15.08 | 63.41 / 63.25 | 254.22 / 247.65 |
| Compact grouped | 15.61 / 15.70 | 26.25 / 16.44 | 33.95 / 20.37 |
| Compact + 1MiB | 24.80 / 25.10 | 41.67 / 25.14 | 44.24 / 27.64 |
| Compact + 8MiB | 2.18 / 1.96 | 4.66 / 2.44 | 7.12 / 5.08 |
| Packed flat grouped | 1.83 / 1.86 | 3.90 / 2.35 | 10.62 / 5.29 |
| FP64 raw grouped | 15.86 / 15.63 | 32.89 / 15.95 | 34.09 / 20.89 |
| Stock scalar | 3.39 / 3.47 | 14.65 / 15.05 | 56.86 / 51.37 |
| Stock grouped | 3.55 / 3.38 | 11.53 / 3.90 | 23.19 / 8.12 |
| Packed flat address | .30 / .25 | 1.16 / 1.13 | 3.99 / 3.93 |
| Packed flat delta | .26 / .24 | .97 / .94 | 3.32 / 3.89 |

Grouping and a sufficiently large geometry cache materially reduce geometric
decoder work, but the strongest direct packed-flat delta wins every matched
median query workload. Cached compact can beat the grouped flat control for
16 random queries only because grouped flat also decodes whole matched pages;
that is not a win over direct address packing. A 1MiB cache often cannot fit
even one pooled page (48/72 worlds 0 entries), so it actually *slows* reads.
At 72 mixed records, 8MiB cache had 88 misses, 172 hits, 84 evictions,
8,228,960B retained. At 48 skew only 2 misses and 115 hits, 4,029,424B retained.
No content caching crosses a batch.

| Source count | Compact wire | FP64 grouped wire | Stock wire | Grouped flat wire | Direct delta flat wire |
|---:|---:|---:|---:|---:|---:|
| 48 | 11,777 | 13,405 | 17,973 | **10,974** | 13,925 |
| 72 | 25,417 | 33,589 | 48,335 | **21,366** | 23,913 |
| 108 | 27,108 | 31,288 | 38,329 | **24,793** | 31,234 |

Wire includes all page and generation metadata/index. Atlas journal remains
common and required, measured separately in raw data; no claim that geometry
removes source storage. The direct control can have additional per-address
seals compared with grouped flat. Cold compact 2.33/4.83/16.70s versus
direct delta flat 27.2/57.9/62.3ms; stock cold 17.7/69.4/40.9ms.
The grouped flat planner is also expensive because it intentionally retains
the same conditioned geometric layouts, unlike the independent direct
control. Ordinary compact pooled revision 53–62ms; revoke 1.04–6.13s
(repacking whole pooled bucket); direct delta revision 1.08–1.32ms and
revoke .63–.85ms. Source chart scan is small but a changed page still
reacquires all source slots; report both scan and total source checks.

## Independent churn and strict locality

Fresh seeds 21601/21613; 120/300 skew records, six mutations each including
two separate actual two-witness revocations; whole-corpus source audit after
each. All three policies **2,508/2,508 positive and 12/12 absent** across both
worlds. Exact context grouping massively reduces correction replan and
scratch churn, but larger wire.

| N | Pooled / context / direct wire (bytes) | Cold pooled / context / direct (ms) | Median refresh pooled / context / direct (ms) |
|---:|---|---|---|
| 120 | 29,459 / 49,330 / 34,698 | 19,085 / 230 / 63 | 54.58 / 5.76 / 1.37 |
| 300 | 72,683 / 123,341 / 86,658 | 63,666 / 608 / 214 | 60.61 / 7.72 / 1.34 |

Pooled deletion re-plans 3/6 pages. Two 300-record revoke steps took
62.27 and 63.26 seconds and verified 305/304 source slots; context-local
reused 49/50 pages, 11 source checks, 7.70/10.95ms. Flat delta has 6 source
checks, .83/1.00ms. Ordinary corrections context 13 checks vs flat 8.
Cold context layout is 83–105x quicker than pooled because it avoids
combinatorial cross-context candidate layout planning. Full sequential
16-key-batched whole-corpus median at N300: pooled 412ms, context 61.6ms,
direct 68.5ms; context is ~10% quicker on this particular sequential
sweep, but incurs more wire, cold construction, factor cache and updates.
No global speed/storage superiority over packed flat.

## Sticky structural policy

Independent structural panel: seeds 21623/21631, 120/300 records, three
separate revocations and mask growth. This policy starts with identical
pooled page content and avoids the preceding all-bucket structural search.
Local affected page retains width/mode if conditioned; otherwise only local
remaining addresses replan. No global rearrangement; persistent cap still
enforced. All three arms **1,662/1,662 positive and 18/18 absent** across these
two worlds, no wrong admission. At N300, all four changes rebuilt exactly
one of six sticky pages, preserving five untouched persistent page objects.
Three revocations 70.06/66.50/66.33ms with 56/54/54 checks; structural
mask growth 73.05ms with 57 checks. Compare independent pooled 300-record
revocations 62.27/63.26s above: nearly three orders of magnitude reduction
for these distinct but matched-regime worlds. Context still 7–15ms and direct
flat .82–1.64ms. Sticky retains the original compact footprint:
72,692B initial (9-byte locality tag over pooled), 72,113B after churn;
context 123,341→122,758B, direct flat 86,658→85,817B.
At N120 sticky 29,468→28,887B with 21.87–87.96ms repair; all edits
reused two of three pages. Context 49,330→48,748B with 6.58–13.58ms;
direct flat 34,698→33,857B with .82–1.69ms. Sticky gives a genuine
locality/storage tradeoff versus other geometry, not a superiority claim
over direct packed flat; bounded fragmentation after extensive additions
still needs separate testing.

## Isolated full construction and memory cost

Separate fresh processes, independent 48 mixed record seed 21501, same
source generation, no shared process high-water comparison across arms.
Tracemalloc includes visible Python/NumPy allocation, not every BLAS internal
allocation; RSS and process peak independently observed on Linux. All
geometry modes include the 8MiB planner-column cache (+ decision cache)
and optional factor cache. Representative actual traced build peak:
compact 22.58MB; stock 1.58MB; direct packed flat delta .48MB. Compact
8MiB factor cache retained 6.27MB, final RSS 64,176KiB (base35,428);
compact no factor final55,748KiB; stock final37,768KiB; direct delta flat
36,252KiB. Pooling/compact wire saves source memory bytes, but CPU process
memory can increase substantially because reusable geometry is large.
Timing panel and isolated allocation probes before final immutable chart
journal seal guard; all default wire bytes unchanged. The final guarded
independent seed 21619 (48 records) repeats all ten arms, all 143/143
positive and 4/4 negative whole-corpus queries each. Guard overhead is
included in that separate replay, not mixed into original speed medians.

## Reproduce

Run from repository root with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1`:
`python -m experiments.knowledge_core_unification.hkb.compact_batch_benchmark`;
`python -m experiments.knowledge_core_unification.hkb.compact_batch_locality`;
`python -m experiments.knowledge_core_unification.hkb.compact_batch_sticky`;
`python -m experiments.knowledge_core_unification.hkb.compact_batch_memory MODE`
for compact_none, compact_1m, compact_8m, packed_flat_delta,
packed_flat_grouped, stock; then `python -m ...hkb.compact_batch_collect`.
Raw results and summary are plain JSON. 57 focused CPU tests (including nine
new) pass: stale/untracked source, chart journal tamper, cross-context shift,
page forgery, bounded cache, context and sticky locality, exact source
recovery. No full repository CI, GPU, runtime, native organism test, or
production activation claimed.

**Disposition:** retain generation/delta, batched decoder, and sticky/context
locality as optional research mechanisms. For ordinary exact address reads,
the strong direct packed-flat remains preferred; the potential reason to keep
distributed geometry is compositional/relational computation, not a proved
end-to-end storage/latency advantage in this audit.
