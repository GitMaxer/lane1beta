# GOA-YELLOW: recursive revision repair and exact current slot qualification

## Research scope

Primary references: [Gupta, Mumick & Subrahmanian, Maintaining Views Incrementally, SIGMOD 1993](https://www.cs.umd.edu/projects/hermes/publications/abstracts/mvi.html), [Motik et al., Backward/Forward](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2015/MNPH15b.pdf), [Hu et al., Optimised Maintenance of Datalog Materialisations](https://arxiv.org/abs/1711.03987), [Maintenance of Datalog Materialisations Revisited](https://www.sciencedirect.com/science/article/pii/S0004370218307495). Recursive alternatives can produce cyclic self-support, so a simple surviving derivation count is not evidence that a fact is independently grounded. GOA here has a narrower query-local, disposable proof model; these are not global DRed implementations or materialized HKB knowledge maintenance.

## Cold exact control and revision modes

The HKB Map is immutable and separately authoritative; revisions in benchmarks are detached synthetic actual-HKB fixtures. A previous proof is never automatically current. No automatic fit-pin update, no production Map write, no new fact or learned law support.

`recursive_revision.py` offers three research variants for the typed left/right product operators:

- **Scope-equality gate:** if exact same owner/query/context, full catalog digest/count, old and new scope version, construct a metered provisional receipt rebind, then independently perform full current proof and closure verification. Old proof bytes alone never suffice. Other cases cold read+certificate.
- **Unrestricted rebind then cold:** candidate rebind even on changed queried scope, but still full current verification. Any changed-proof mismatch triggers cold rederivation under remaining cap; current semantic stale/conflict refusal never falls back.
- **Current re-grounded structural hint repair:** start from current observed and terminal left seeds (or actual root right product state), discard old semantic values. Traverse old predecessor links in order only as scheduling hints; accept a link only when its parent is currently grounded, its current authorized law/guard valid and its entire ordered path exists in actual current closed slots. Rebuild exact **current** source receipts and parent ranks. All enabled current transitions/terminal alternatives are explored, including invalidated/new paths, then independent full current certificate. A cyclic component with the last external seed deleted cannot survive; an alternate surviving actual base can. Old output values are never used as seeds. Malformed old link structures are ignored, never treated as authority.

6 actual-HKB pytest groups pass, covering deletion/alternate grounding, competing head additions while prior rows unchanged, conflicting guard no fallback, stale law, source deletion, scope changes, malformed old hint, current proof re-verification and integer cap sweeps. Additional earlier 12 revision adversarial pairs already independently rejected deliberately rehashed old proofs in both left/right and generic operators (24 controls).

32 detached sequences, 208 snapshots/176 revisions: all four methods exact against cold current oracle, no unsafe partial value, all costs include actual current catalog pin creation, candidate copy, failed revalidation, read and independent certificate. Scope-equal gate total revised work 445,928 vs same-operator cold 470,095 (5.14% lower), accepting all 18 unrelated-scope revisions at median .586× cold. Unrestricted rebind+fallback 488,409 (+3.90%); structurally re-grounded repair 507,919 (+8.05%, slower on 175/176 revisions despite validating 11,148/11,890 old links). Thus no warm-link repair activation and no unrestricted speculative rebind recommendation. Pooled cap results (incl caller pin):

| Total units | Cold | Scope gate | Unrestricted rebind | Repair |
|---:|---:|---:|---:|---:|
| 1,024 | 78 | 81 | 77 | 77 |
| 4,096 | 126 | 129 | 128 | 126 |
| 16,384 | 172 | 172 | 172 | 172 |
| 65,536 | 172 | 172 | 172 | 172 |

Four refusal snapshots correctly excluded from certified counts.

## Exact demanded slot signature gate (separate optional research)

Additive `capture_slots=True` on independent left/right certificate APIs captures the **actual complete observed slots read by full verification**, including all empty slots, guards, all enabled competing path frontiers, and current observed relation seeds. Default unchanged/no capture. Each signature is exact canonical `(row ID, object, source group)` tuple for that `(subject,predicate)` slot, not a hash or selected witness subset. Capture and sorting are metered. Scope/generation and complete catalog are pinned separately. A failed/omitted proof cannot produce signatures from the independent verifier.

`revision_slot_gate.py` issues an opaque process-local handle only from actual cold read and successful independent current full verification+capture. The weak identity registry holds an immutable, privately isolated proof template and exact signature tuple, not the global HKB Map. No arbitrary caller certificate/signature list can be registered, no serialization, no cross-process or owner/binding use. Public proof dataclasses are isolated from the private template; even deliberately bypassing a frozen setter on the public nested state cannot alter the accepted private template. The caller must explicitly retain a handle; no background/persistent memory or global cache is created.

On refresh:

1. Independently validate the complete supplied current catalog (all definitions, exact current Map/scope, relevant fit pins) and selected typed grammar. Changes in query scope/grammar/catalog trigger a fresh cold path, never automatic law re-pin.
2. Re-read **every previous demanded slot** from the actual current immutable HKB Map. Stream its canonical complete rows, validate current row identity/type/source/origin, exact compare against the private prior signature (including emptiness), detect actual functional ambiguity before fallback. No trusted external revision delta. A changed slot triggers full cold read+independent verifier+new capture/handle; stale/current conflict refuses and no old proof survives. All failed gate work counted.
3. If all exact slot signatures match and the exact declared catalog remains current, independently qualify the old proof *shape* for this new snapshot: every old grounding still exists with all source rows, guards unchanged, and the previous verified reachable product closure remains closed. A new enabled transition would require a first changed observed slot from an old reachable state, impossible under exact complete slot equality. Thus the same rooted proof structure is sound and complete now, including missing-guard/empty-slot semantics. Reconstruct current public proof with **current** generation/scope receipts and new current pin; never emit prior generation receipts. The private template is reused solely as immutable structure, with separate current qualification pin. Repeated successful refresh reconstructs the isolated public result once, not duplicate private proof copies.

This is independent exact current qualification by unchanged complete demanded inputs plus prior privately issued proof of their closure; no semantic result from a scope hash, old witness hash, stale facts, or unverified alleged delta alone.

7 actual pytest groups pass: empty required slots, omitted states cannot capture, fake opaque handle and serialization refusal, public proof mutation isolated, actual current catalog omission, ABA restoration with new global generation (actual equality required), stale fit pin in other scope even though queried scope unchanged, conflict/removed-source/new-output fallback, current cap sweeps and structural caps.

## Slot-gate economics: initial negative and optimized held panel

Initial regrouping+private double-copy prototype retained as `REVISION_SLOT_GATE_V1_RESULTS.json`: 18 fresh long narrow-grammar sequences, 306 snapshots, exact correctness but total 2,657,445 vs cold 1,937,622 and scope-only 1,769,637; disconnected same-scope refresh median .673× cold, changed-slot/issue overhead dominates. No default activation.

Optimized direct canonical row streaming and immutable private template with one isolated current public reconstruction tested on **30 fresh long sequences, 510 snapshots/480 revisions**, 18 narrow and 12 new genuinely multi-role mixed-type complex left/right programs. Three independent update regimes (mostly unrelated, mixed, mostly relevant). Strong known narrow cold comparator included wherever narrow grammar remains exactly eligible; otherwise same strong specialized cold. All results match independent actual-HKB oracle, no errors or partial output. Every cost included: caller pin, cold read, capture, private proof isolation, complete gate, receipt reconstruction, failed gate, cold fallback, new handle issue. Total slot gate reuse 200 current snapshots; no cross-process handle.

| Grammar/update regime | Cold same operator | Strong cold | Scope-only gate | Slot gate |
|---|---:|---:|---:|---:|
| Narrow, unrelated heavy | 459,123 | 287,451 | 386,432 | 323,185 |
| Narrow, mixed | 641,583 | 432,755 | 568,321 | 702,574 |
| Narrow, relevant heavy | 878,069 | 607,795 | 851,747 | 1,420,115 |
| Complex, unrelated heavy | 511,351 | 511,351 | 431,342 | 364,325 |
| Complex, mixed | 622,849 | 622,849 | 553,775 | 638,768 |
| Complex, relevant heavy | 778,049 | 778,049 | 755,613 | 1,131,910 |
| **Total** | **3,891,024** | **3,240,250** | **3,547,230** | **4,580,877** |

For complex unrelated-heavy workloads exact slot gate saves 28.8% aggregate vs cold, median sequence .735× (scope-only .843×); individual same-scope disconnected refreshes median .376× cold. But mixed complex is median 1.066×, relevant-heavy complex 1.431×. For narrow grammar the stronger narrow cold reader still wins overall. Across all regimes slot gate costs 17.7% more than same-operator cold and 41.4% more than strong cold. Exact cap counts including current pin on 480 revised snapshots:

| Cap | Cold same | Strong cold | Scope-only | Slot gate |
|---:|---:|---:|---:|---:|
| 1,024 | 50 | 94 | 61 | 41 |
| 4,096 | 160 | 206 | 202 | 241 |
| 16,384 | 416 | 446 | 426 | 389 |
| 65,536 | 480 | 480 | 480 | 480 |

**Recommendation:** retain strongest cold as default; exact scope-equality rebind is cheap and promising for repeated same query/current unchanged scope when supported. Exact slot gate is conditional research candidate only when caller explicitly owns a repeatedly queried, high-reuse complex grammar with frequent irrelevant changes and can amortize issuance; do not activate persistent cache or infer learned selector from this panel. Warm re-grounding and unrestricted speculative rebind remain negative. No native execution/energy/runtime proof, no HKB support assertion, no global graph scan or persistent memory.

## Reproduction

External actual HKB Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31` (never vendored):

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_revision_repair.py goa_yellow/test_revision_slot_gate.py
python -m goa_yellow.benchmark_revision_repair --hkb-core /authorized/core.py --out REVISION_REPAIR_RESULTS.json
python -m goa_yellow.benchmark_revision_slot_gate --hkb-core /authorized/core.py --out REVISION_SLOT_GATE_RESULTS.json
```

All metrics are explicit logical-work receipts on synthetic actual-HKB fixtures; no physical organism, elapsed latency, persistent knowledge or native runtime qualification.
