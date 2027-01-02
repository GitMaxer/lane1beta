# GOA-YELLOW — optional canonical HKB Map integrity admission lease
## Boundary and why separate
The prior local observed-component guard rejects exposed malformed HKB Fact/Role subclasses, but cannot detect a malformed observation moved into another index slot during upstream Map construction. This explicit **one-time owner-side integrity admission** is a separate optional operation, not default extraction, general authorization, authentication or HKB truth. It verifies the complete canonical Map snapshot under caller-provided bounds without copying the complete Map/facts or retaining a second knowledge base. It requires the already issued actual pinned HKB read binding and caller's expected Map generation/owner. No HKB write, native or geometry. Prior query-local VerifiedMapLease is different: that optimizes one local query and retains its local view; this admission checks canonical global owner integrity once and retains no rows.

Original counterexample: pinned HKB Map constructor accepts subclass of Fact whose __getattribute__('subject') returns b though stored vars(row)['subject']='a'. An actual exact Map stores that row in lookup('scope','b','r') (the same row identity), while lookup('scope','a','r') is empty. Canonical Map.load(w.dump()) has the same version **6bba5d1836143e3f8d7e6c57f046df976a8fa16c10f544ddc7c899c32ca68e48** and scope hash **4c120c33e20826945379187e5f63b54357b300c34d3234faae8d5c24f5da39c4**, yet has actual observation in the canonical a slot and no corresponding moved b-slot row. This is a genuine same-hash malformed owner Map input, not a trusted internal monkeypatch. The admission scans exact canonical Fact/Role components and rejects this hidden subtype before accessing overridden fields (also rejects exposed source spoof and functional Role spoof); canonical reload admits. Local query guard stays narrow; upstream HKB Ultimate **should enforce exact immutable Role/Fact classes and consistent canonical index construction itself**. No upstream change/issue made.

## Exact algorithm and resource discipline
Preflight exact Map class and mappingproxy/tuple containers, exact expected generation and exact role/row/entity/index/scope count caps before expensive work. Exact canonical role/Fact dataclass fields, nonempty bounded exact string values, bool role functionality, observation origin, sorted unique canonical keys/identity against schema/records and actual typed subjects/objects. Stream exact canonical outer JSON SHA256 (entities, facts, format, roles in sorted key order) without a full dict copy or serialized Map. A bounded transient entity-reference-key ordering and per-row canonical encoding only. Independently compute each canonical scope digest using copied SHA state of shared exact roles prefix, then scope fact rows in original canonical order; verify complete scope inventory and value digests. Check exact schema/record/scope mapping key types and identity. Separately traverse actual index once: each exact Fact row identity in records, exact canonical slot key, strict row key order, total indexed row count equals canonical fact count, which proves complete coverage without a full fact-ID set. One-time O(world) row/index scan plus bounded entity-key sort, not billed as a local query. No global facts retained.

Declared logical admission units: identity and shape checks, precharged bounded string-character/encoding work, entity sorting, record validation/lookups, independent index checks, scope state setup/read/update, actual bytes fed to SHA256. Byte quota exact hash input bytes, shared prefix fed only once and SHA states copied. Fixed field bound constrains temporary per-row encoding. Shape, work or byte shortage defers with no lease/no partial integrity flags. Invalid class/hash/identity/index/scope refuses. Final same-instance class/container/shape/generation check before registry issuance. All actual stored reference hashes and original index independently validated, no digest-only authority.

Lease is exact issued object in weak-key registry with separate immutable receipt metadata, weak references to world/binding (neither Map nor actual records retained), caller owner/generation, shape counts, container identity IDs and exact core class pins. Forged/copied/replaced token, another exact Map with identical content/hash, new revised Map, foreign owner/binding/context/scope pin, detected container or lease-field reflection replacement refused. Detected same-instance container corruption revokes lease; releasing lease removes weak registry entry. Queries still perform full existing independently verified local observed read and exact final scope cut. No storage of global slot lists or proof reuse.

**Trust limitation:** after admission, O(1) identity checks assume normal trusted immutable runtime and honest owner supplies actual current instance. Arbitrary same-process in-place Fact mutation retaining object/container identity and stale version is not detectable without revalidation and is explicitly outside the guarantee. Test demonstrates identity check may remain valid after hostile object.__setattr__ on a Fact; fresh admission refuses hash mismatch. No claim of hostile Python sandbox/authentication, empirical independence or newest external owner state.

## Explicit caller contract (detached, no default dispatch changes)
Example for the measured author worlds; caller chooses actual finite shape/work/byte caps rather than implicitly authorizing owner scan:

    binding = bind_hkb_read(actual_core.read)
    admitted = issue_canonical_map_lease(
        binding, world, owner=pattern.owner, generation=pattern.generation,
        limits=CanonicalAdmissionBudget(
            max_work_units=4_000_000, max_hash_bytes=3_000_000,
            max_entities=3000, max_roles=16, max_records=10000,
            max_index_slots=10000, max_scopes=64, max_field_chars=256))
    if admitted.status != "issued":
        # No canonical integrity receipt; fail closed for this strict path.
        # Ordinary HKB trust contract is unchanged, no automatic fallback.
        return admitted
    lease = admitted.lease
    checked = check_canonical_map_lease(
        binding, world, lease, owner=pattern.owner,
        generation=pattern.generation, context=pattern.context,
        scope_version=pattern.scope_version, budget=1024)
    if not checked.ok:
        return checked
    read = dispatch_admitted_observed(
        binding, world, lease, explicit_observed_intent, budget=100000)

The detached wrapper accepts exact explicit observed conjunctive/factorized/width2/cutset/source allocation intents only, no stock/navigation/native/proof action and no auto-selection. It reserves both checks, performs precheck, calls ordinary public dispatcher with remaining cap, exact final recheck; result/charge equals ordinary read at that effective cap plus two explicit lease checks. If cap cannot reserve both, defer without query; on failed check no result. Scope pins and all local row/source/contradiction qualification remain unchanged. Admission cannot be resumed from serialized token/hash. New Map object needs new explicit admission. No first-use implicit scan.

## Actual author transfer and comparison
Exact unchanged U16 source pins62, actual pinned HKB core SHA256 68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998, all9 original generator worlds SIZES1000/5000/10000 seeds1701/1717/1741 and original Unicode chess Map. Across10 distinct author snapshots:39,308 visible exact canonical rows,39,308 indexed rows,9,623 entity entries,195 scope hashes; zero mismatches;40 deliberately insufficient shape/work/byte cases deferred with no lease;10 exact work+byte boundary issuances. No authored hidden facts, no copied original source committed into GOA. Additional unit tests valid Unicode/escaping/empty Maps.

Detached reference controls only, actual trusted ordinary maps: full materialized read-only canonical dump/JSON and scope digests + original index identity/order/coverage; actual native Map.dump/Map.load full reconstruction and equality of original schema/records/index/facts/scope plus independent original index coverage. These temporary full-copy baselines not production admission methods. Wall time separately median of3 runs; Python tracemalloc additional peak measured separately, not whole-process RSS/physical memory. HKB native internal work not instrumented as GOA logical units; no equal-work speed claims.

| Author size (visible records) | Stream work | Actual SHA input bytes | Materialized SHA bytes | Stream additional peak | Materialized peak | Full reconstruction peak |
|---:|---:|---:|---:|---:|---:|---:|
|1000 (900)|357,320|258,491|259,457|5,308 B|420,156 B|1,049,072 B|
|5000 (4100)|1,651,048|1,188,727|1,194,845|13,944 B|1,917,720 B|4,704,820 B|
|10000 (8100)|3,284,330|2,360,147|2,372,705|21,272 B|3,802,640 B|9,318,400 B|
|original Unicode chess (8)|4,014|3,098|3,688|4,952 B|10,229 B|18,968 B|

At 8100 rows stream additional peak ~179× smaller than materialized canonical dump/hash and ~438× smaller than full native reconstruction (separate Python heap peak, fixture-specific). SHA bytes save repeated role prefix. **Time negative:** final measured median stream 12.46/88.33/115.26 ms (author sizes1000/5000/10000) versus materialized7.09/15.86/37.86 ms and reconstruction10.56/40.79/89.71 ms. Streaming Python structural checks/hash calls slower; benefit bounded memory and explicit integrity semantics, not faster than native reconstruction in this panel.

Each actual generator wrapper query pre/post173+173 work, ordinary local read356→admitted702; exact8 actual lookup calls and8 actual row validations unchanged. Original chess check167 each, ordinary261→595, exact4 lookup/row validations. No global mapping enumeration/non-get methods, no Map.dump, Map construction or core digest in admitted query. Four fact-container metadata length/type/identity loads per wrapper are O(1), not iteration. One-time admission cost can be amortized over explicitly admitted queries, not a performance improvement over ordinary trusted local query without owner-integrity requirement.

## Tests/artifacts
Six dedicated tests pass: exact actual hash and shape/work/byte boundary and Unicode/empty; exposed/hidden malformed subclasses same canonical hash all refused; copied/unissued/foreign/revised/owner/context, weak registry disposal without retaining world or binding; exact corrupted scope hash/records/schema/index/version and malformed Map/field cap; detected reflection container/altered lease revocation and explicit in-place limitation; 18 observed method arms ×5 caps=90 wrapper checks (54 admitted direct/charge parity and36 pre/post cap deferrals), plus5 further conjunction wrapper checks. No external mutation or native action. Benchmark rerun final after explicit scope-state and record-work meter tightening, prior pre_meter JSON historical only.

Final source SHA256 50a4332ca3b6c44e749cf01e8a78f6168699413962117d13e2dda0cfeb26ba38 (check current file before integration; tests added only afterward). Exact report/protocol/raw JSON and detached modules canonical_map_admission.py, test_canonical_map_admission.py, benchmark_canonical_map_admission.py, canonical_map_admission_metrics.json. Root may integrate detached only. Keep upstream constructor recommendation and hidden-index counterexample; no default/public menu changes.
