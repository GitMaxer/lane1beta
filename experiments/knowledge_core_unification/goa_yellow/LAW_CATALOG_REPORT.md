# Complete scoped law catalog for nested GOA

The pinned HKB Ultimate Map remains the sole observation authority. HKB's
current `Law` declarations are supplied separately by a trusted caller; the Map
has no authoritative law inventory API. The caller must explicitly supply the
complete authorized tuple and its exact canonical catalog snapshot pin. A hash
does not establish that the caller actually supplied all relevant laws. The
catalog contains only immutable typed declarations, never HKB facts,
hypervectors, geometry, inference results or physical state.

## Mechanism and constraints

- Issuance validates the actual pinned HKB class binding, exact owner/Map
  generation/context/scope, all law shapes/types, unique declaration keys,
  canonical content and declared count before any selection. Pin and issued
  handle are tied to the exact local Map object; revisions/new catalog pins
  require reissuance. Handle is not serializable or an authentication sandbox.
- Indexed selection computes finite directed **intensional** role closure
  from the requested head using every competing law for each reachable role.
  All body dependencies are traversed. Guards are observation-only and are
  **not** pre-pruned using root-subject chemistry or guard facts; a nested
  application may ground the same role on different subjects. All selected
  alternatives remain for the nested proof operator to evaluate.
- Selected stale fit pins, reachable dependency cycles or caps refuse/defer
  atomically (no partial declarations). Stale/cyclic laws outside the exact
  reachable structural closure do not affect a query. Every catalog declaration
  must nevertheless be well typed at issuance.
- Independent raw full-catalog verifier checks an expected query predicate,
  exact snapshot, all reachable alternatives, recursively closed body roles,
  declaration contents, and independently computed topological depth. It does
  not trust a serialized selection digest. It is an optional costlier external
  receipt verifier, not an uncharged cost in the indexed throughput comparison.
- `nested_from_catalog` always selects from a freshly pinned trusted handle or
  explicitly supplied cold complete catalog, materializes actual upstream
  Law objects, and binds both selected law digest and complete selection digest
  into the nested reasoner's receipt. Remaining work is passed to the proof
  engine only after selection/materialization. No positively qualified answer
  from incomplete selection. Nested outcomes are still conditional logical
  inference, never newly verified HKB facts, physical execution, or native
  geometry. No HKB writes.

## Reproduction and tests

Actual external HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998, not vendored.
Test with integrated current `nested_reasoning.py`:

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_law_catalog
python -m goa_yellow.benchmark_law_catalog --hkb-core /path/to/core.py --json law_catalog_metrics.json
```

48 fresh actual Maps with independent subject/source cases and shuffled full
catalogs (12/24/76/268 declarations, including unrelated noise roles).
There are 16 distinct predicate/subject queries per map, not cached repeated
answers. Independent finite bottom-up closure oracle over actual HKB
observations (evaluation-only), 768/768 selection parity with independent raw
full scan, 3,072/3,072 tampered selections rejected. Ten dedicated current
contract tests, including competing active alternatives, external omission and
extra declaration, order-independent canonical digest, stale owner/pins,
reachable cycles, atomic budget and type denial; additionally 60 independently randomized acyclic dependency catalogs and an active intermediate-subject guard conflict (root guard inactive). Zero wrong definitive outcomes
in 3,888 equal aggregate budget runs. Every counted nested outcome includes
actual independent current witness verification.

## Budget-matched controls

The benchmark charges caller authorization pin preparation, complete
catalog admission, selection, materialization, nested proof and current witness
verification. Warm scan shares exactly the same verified immutable declarations
and builds a transient all-law head index on each query, rather than repeatedly
validating all laws. Cold scan validates the full catalog every query. Indexed
mode builds one retained declaration-only index per authorized snapshot.

For 16 distinct queries per Map (768 opportunities across 48 Maps):

| Aggregate cap | Indexed | Warm all-law scan | Cold scan |
|---:|---:|---:|---:|
| 1024 |15|15|12|
| 2048 |96|87|55|
| 4096 |292|246|135|
| 8192 |576|499|302|
| 16384 |753|624|480|
| 32768 |768|768|600|
| 65536 |768|768|672|
| 1000000 |768|768|768|

Unrestricted median logical work: 6,838 index vs 9,028 warm scan (-24.3%),
24,238 cold scan (-71.8%). By unrelated declaration count 0/12/64/256, indexed
16-query medians 5,294/5,750/7,926/16,678 versus strongest warm scan
5,774/6,770/11,286/28,678. Single-query total work is *identical* to warm/cold
on every fixture, so there is no claimed one-shot gain. At four distinct
queries unrestricted median work 3,214 vs 3,652 warm scan (-12.0%).
Independent current witnesses are checked identically in all arms.

Conclusion: reusable complete declaration indexing is an engineering
improvement for multiple questions against a common authorized snapshot,
particularly with many irrelevant declarations. It cannot confer epistemic
authority absent an explicit complete law authority list, and is not a native
integration or proof quality gain. Keep standalone and explicit opt-in.
