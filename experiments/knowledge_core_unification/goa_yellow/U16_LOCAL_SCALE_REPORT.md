# Actual authored U16 HKB index / GOA query-local scaling audit

Reference commit 8cfbb195f8884e46a73074b7478d3adc4c03ca13, all 62 external
Git blob pins verified before and after. Actual immutable HKB Map core SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.
Current integrated GOA operator source snapshot copied read-only to temporary
audit package; exact hashes in metrics:
- hkb_direct e65c777b9e7ea7df43f84a16210d8e0ac60729d30cbc8a268200c068bc60880f
- extraction fbf8af39fa0c4ed95328c00301e2fbc407036f51233daa60997c52c150eb7a83
- path_extraction 450998a966d1699d2d5757613579e450ba8e7018f5a3fc1feb3d91b89966d704
- linear_path_extraction 46d914dffde741f79a0c521fcd74e9836d618d9159791ab108fd68fb94f5260f
- path_plan_verify 3a155dac0ec7030bae14c0369aea4ad5caf63605772ce4c13d4e1f3781975e43

No source/map mutation, synthetic world replacement, invented geometry,
cross-scope entity mapping, direct inference audit, HKB write or native
execution. Exact original worlds.generate and benchmark.learn called with
**all nine authored settings**, SIZES=(1000,5000,10000),
SEEDS=(1701,1717,1741), including original GeometryTests 1000/1701.
Authors' own discovery used unchanged only for its actual Law declarations;
GOA local queries do not consume Chart coordinates. No new geometry.

## Same local queries, increasing actual global Map size

For each original seed, use identical named vocabulary in area/00 (fit)
and area/02 (held) at every authored size; same explicit roles, depth and
output semantics. Fit/held: first four published named subjects, all five
actual roles; held depth2: first named subject, same five directed roles.
Compare actual static indexed extraction (domain_dispatch=False) and
domain-dispatched current exact extraction; both independently verify current
typed slots. Declared single active guarded author path: actual first
learned Law explicitly supplied, first held named subject with its observed
current guard value, compare exact trie vs unique-linear operator with
independent declared path-plan verification. This is a declared single
path extraction, **not** a unique conclusion or suppression of competitors.
Two-author-law guarded trie separately. Current guard still read and
verified; subject selection from actual visible author vocabulary/mode,
not hidden truth. No head inference on missing held observation.

Independent raw current HKB lookup oracle records exact applicable
reachable (scope,subject,role) slots and rows with key/source/value/context;
path oracle traverses explicit current actual guards and ordered path.
All complete outputs exactly match raw oracle; every partial slot/row is
also checked and no unreferenced edge emitted. Actual global Map generation
always checked for each EdgeRef. Within each seed, same local scope pin,
same actual local slot/row footprint and actual semantic law declarations
across sizes (global Map generation differs). Zero local topology/degree
mismatches. This isolates growth in global Map rather than silently changing
the local task.

| authored total links | actual visible Map rows/index slots | actual entities | authored scopes |
|---:|---:|---:|---:|
|1000|900|202|4|
|5000|4100|1002|20|
|10000|8100|2002|40|

## Nonmutating authoritative instrumentation

Python sys.setprofile captures exact original Map.lookup call keys and returned
tuple cardinality, actual mappingproxy.get C calls on current Map.index,
records, entities, schema and scope_versions, and actual GOA EdgeRef row
validation. Opcode trace (CPython3.12 active-frame opcode flag) observes
executed GOA/current core attribute access and immediate indexed get
operations. No monkeypatch/wrapper of Map lookup/index/records or source.
Trace/profile restored; instrumentation-only bytecode metadata cache no
HKB data. All actual lookup keys and record-validation row IDs checked
against independent local oracle footprint. Every lookup/row counter equals
actual extraction + independent verification logical receipts, distinguishing
returned tuple cardinality from physically inspected/validated rows.
45 independent local footprint oracles, 486 instrumented equal-cap runs,
45 separately instrumented bare actual Map.lookup controls, zero errors or
false definitive. Actual GOA totals: 10,656 exact Map.lookup/index.get,
9,108 returned rows,9,036 actual row/record.get validations; 72 returned
but not validated under bound (not hidden global copy); 18,576 entity.get,
8,370 schema.get,3,006 scope-version.get. Zero nonlocal row/lookup keys,
facts attribute loads, non-get Map mapping operations, direct GOA index
access (index.get only actual Map.lookup), Map.dump/construction or full
core.digest during these local operations. All map attribute loads matched
actual immediate mappingproxy.get calls. Bare lower-trust controls612 index
lookups/522 returned rows/zero record validations, no independently verified
GOA current closure claim. Dynamic evidence restricted to executed audited
operators, not universal absence proof for every other module.

## Logical scaling, fixed current request and independent verification

Identical work for all three authored sizes and every seed:

| local request | exact raw slots / observed rows | verified Map lookup / record validations | static / stronger local logical work |
|---|---:|---:|---|
|4 fit subjects ×5 roles, depth1|20 /20|40 /40|static198, dispatch208|
|4 held subjects ×5 roles, depth1|20 /16|40 /32|static186, dispatch196|
|1 held subject,5 roles, depth2|20 /16|40 /32|static190, dispatch190|
|one explicit active guarded author path|4 /3|8 /6|trie106, linear100|
|both explicit guarded author paths|4 /3|8 /6|trie132|

At cap128, single-path trie/linear complete9/9; graph and two-path not
complete. At cap256 all nine worlds for each operator complete; caps32/64
no false completed query. Static indexed per-role homogeneous domain
control wins depth1 (dispatch table overhead); depth2 dispatch savings on
flag domain merely offset setup cost. Linear exact unique-predicate path
saves6 units (5.66%), not universal, no hidden law search. Two author
declarations same active local rows but more declared-plan verification
work; different explicit objective. Global visible index grew9× with
exactly constant bounded local work; if actual local degree, menu or depth
changes, this result does not imply constant work. No claim on arbitrary
query topology, internal author discovery cost, or physical energy.

## Separate descriptive wall time and global construction/version cost

Uninstrumented timing separate from trace (nine repeated exact local
operations, per-world median); actual raw lookup timing over exact explicit
local slot keys (five repeated loops, lower trust). Actual generator time
includes original Fact generation and Map/index/version construction.
Same-content actual original Map constructor benchmark (three repeats,
same exact version and scope pins, discard duplicate) includes index,
scope hashes and whole version. Global dump+digest separately recomputed
from actual immutable Map and checked equal to Map.version. One separate
profiled same-content construction observes actual scope/global digest and
dump calls (instrumented timings not subtracted as exact index-only cost).
No overhead of global generation/hashing charged as GOA local lookup work.

Medians across three seeds, milliseconds except bare lookup:

| authored size | author generate incl Map | same-content Map rebuild incl index/hash | global dump+digest only | actual author learn | bare lookup ns (median across request modes) |
|---:|---:|---:|---:|---:|---:|
|1000|5.794|2.401|0.875|16.502|71.1|
|5000|19.427|11.226|3.775|38.798|70.6|
|10000|68.146|37.459|11.288|60.097|70.5|

Separate profiled original reconstruction scope digest calls4/20/40,
one global digest each; scope digest total0.849/3.517/7.690ms, global
digest0.972/3.590/8.873ms, global dump0.560/2.274/5.425ms. Wall times noisy
(shared CPU/cache); actual local exact work is invariant, wall not an
asymptotic guarantee. Median local full verified operation range across
modes/sizes roughly140–217 microseconds; bare exact index lookup lower
trust does not perform record closure verification. Construction, global
version hashing and author discovery are nonlocal tasks and visibly grow,
never mixed into local logical work or claimed accelerated.

Main finding: actual pinned author scale transfer validates bounded
query-local indexed access and independent current verification over fixed
observed topology. No global snapshot copy/hash inside audited local
GOA modes. This qualifies logical locality, not a new speedup, native
energy, geometry or inference authority. No default activation or branch
changes.

Reproduce benchmark_u16_local_scale --reference actual external 62-file
reference --pins U16_TRANSFER_SOURCE_PINS.json --json output.

Root integration replay against exact GY22 current package (operator source SHA pins unchanged): all non-timing fields in original result exactly equal, including all 486 instrumented checks,45 bare controls, every actual current lookup/rows/record/footprint counter, world topology/version/source pins and all zero-error/global-scan counters. Only eleven field patterns measured nanoseconds differ (generation, rebuild, digest, author learning, local/bare medians). Original and integrated raw losslessly archived with SHA in GY23_BENCHMARK_ARCHIVES.json. No second independent world panel or wall-time guarantee claimed.
