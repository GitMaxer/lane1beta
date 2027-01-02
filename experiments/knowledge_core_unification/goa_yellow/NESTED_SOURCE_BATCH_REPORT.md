# Same-call bounded explicit source-exclusion request batches

## Contract

`qualify_nested_source_batch` accepts a single exact current Map/caller
authorized complete Law catalog and typed query, together with a bounded tuple
of unique explicit request IDs, caller exclusion groups, pairwise modes and
producer/independent-table options. No prior base, result, lease or external
qualification can be supplied. The function runs exactly one strict current
unfiltered caller-catalog read and materializes its complete selected actual
Laws once. Every request independently rebuilds source producer masks,
complete independent exclusion tables, and positive source witness replay
against that call's immutable actual base. No source result/table cache:
even two identical settings under different request IDs execute these checks
independently. No reuse across calls or snapshots.

One aggregate logical-work cap, optional explicit per-request incremental
work cap, bounded request count (hard64), aggregate candidate and witness
output caps. Every validated request has an explicit outcome, including
deferred or ineligible requests. A mandatory reserved final current exact
binding/Map/owner/context/scope/query/catalog/law pin check gates **all**
prepared diagnostics. If it fails, all prepared results are revoked. An actual
independent table disagreement aborts/revokes the batch. An ordinary cap or
ineligible request leaves other independently verified requests available.
Unfiltered stale/conflicting base refuses every request before exclusions.
No HKB support, factual writes, source authentication or native execution
authority.

Embedded (\texttt{NestedSourceIndependence}) diagnostics account per-request
producer/witness work only (shared base cost zero in the embedded receipt).
The wrapping batch reports validation, shared strict base, selected Law
materialization, every request producer/table/witness and final-check work
exactly once. The existing external verifier still recomputes strict current
base when independently checking any emitted receipt.

## Reproduction

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_source_batch
python -m goa_yellow.benchmark_nested_source_batch --hkb-core /path/to/core.py --json nested_source_batch_metrics.json
```

Ten actual contract tests: per-request exact oracle/fused parity under changed
exclusions and pairwise modes; instrumented one true strict base and
independently reconstructed producer/table/witness for every identical
request; actual duplicate/sibling fit group and signed-looking source
identities; exact pooled and explicit local cap behavior and aggregate output
shape; current actual conflict/stale refusal; final pin revokes all outputs;
independent table disagreement aborts all; malformed request/ineligible fixed
mode; external current checker rejects omitted or wrong-exclusion batch receipt.
Source group names ending '+'/'-' are opaque actual independence group
identities, not invented negative factual polarity (HKB observations positive).

## Fresh panel with strongest fused per-request control

72 actual fresh HKB Maps (54 valid, nine actual new conflicts, nine stale
catalog),1/4/8/16 ordered explicit requests, 4,212 equal total work comparisons,
zero wrong acceptance. At unrestricted cap 1,564/1,566 opportunities have
exact complete result parity. The one distinct incomplete request was fixed
16-head-group, branch8, request5 strict pairwise, which hit the explicit
`source_antichain_bucket_limit` in BOTH arms; counted in the eight and
sixteen-request batches, not silently substituted. 16-request complete
diagnostics include12,165 positive and9,808 negative candidate groups checked
against exhaustive actual observations/declared-law oracle. All 54 attempted
tampered batch receipts rejected by unchanged public external current
verification. All nine actual conflicts and nine stale catalog snapshots
refused in both modes.

The reference is the strongest *fused* one-current-base qualifier separately
for every request, not the older repeat-base source checker. Both arms share
the exact same actual caller pin/issuance setup charge, query and request
constraints/modes; batch charges request shape validation while reference
single validation is bounded. No source table/result reuse across requests.

### 16 ordered explicit exclusions (864 request opportunities)

| Aggregate cap | Same-call batch qualified | Repeated fused qualified |
|---:|---:|---:|
|2048|33|13|
|4096|136|51|
|8192|293|136|
|16384|420|285|
|32768|571|472|
|65536|641|627|
|262144|724|721|
|10000000|863|863|

Unrestricted median end-to-end logical work 36,995 batch vs59,988.5 repeated
(-38.3%); strict base median1,149 vs18,384 (one vs16 actual strict base
invocations). General median29,340.5 vs45,766.5; fixed median47,970 vs70,322.5.
No claim of CPU/physical energy or native performance.

| Distinct requests | Batch median | Repeated fused median |
|---:|---:|---:|
|1|4,007.5|4,006.5|
|4|8,218.5|11,897.5|
|8|23,980|34,257|
|16|36,995|59,988.5|

Single-request batch overhead is negative (+1 logical validation unit), same
coverage. Keep the existing single-request fused route for single query
diagnostic. Batching saves only shared strictly current unfiltered base,
selected law materialization and repeated final pin work, while every explicit
source constraint recomputes its own source tables and witnesses exactly.
Optional detached optimization only; no persistent cache or HKB/native
support authority.
