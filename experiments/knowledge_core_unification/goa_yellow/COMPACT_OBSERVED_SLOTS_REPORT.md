# GOA-Yellow — exact compact finite depth-one observed intake (opt-in)

## Mechanism and qualification

The existing bounded finite observed-count/source grammar contains explicit
variables, finite typed subject domains and named directed atoms. `_slots`
requests a separate generic depth-one graph traversal for each requested role,
then verifies generic reachability and materializes each current `EdgeRef`
again during that independent replay. For this particular grammar, the complete
required slot inventory is known from the declaration, not discovered by BFS.
`compact_observed_slots.py` uses that stronger precondition. It independently
validates exact current PatternIntent/domain/role type and bound, builds one
canonical `EdgeRef` per actual observed row from the exact HKB Map index, and
retains exact ordered `SlotEvidence` including all unfiltered contradictions and
empty slots. A separate raw replay reconstructs ordered required role/subject
inventory from caller declarations (not producer coverage) and re-reads every
actual HKB slot under the same cap. It compares current canonical exact Fact
class, all actual fields, source, record identity, typed role/domain/target,
strict sorted row IDs, all EdgeRef fields, owner generation and scope version,
complete cardinality, exact missing/conflict status, no omitted/duplicate or
unreferenced edge, and final pin. It does not construct duplicate EdgeRefs or a
BFS queue. Ordinary independent relation projection, exact count, witness,
selection, optional all-expansion and source-label algorithms remain unchanged.
No external navigation, whole-owner/fact copy or graph inference. Local exact
component defense does not authenticate a malformed owner hidden displaced row;
explicit owner canonical admission/upstream constructor integrity still needed.

New additive direct API keyword `slot_intake='compact_depth_one'` on existing
width2, factorized and cutset count and selected source-control entrypoints;
**generic remains default**. No public dispatcher, FAST/native, stock runtime or
automatic routing change. Source-specific opt-in is a retained experimental
negative control, not recommended default. All existing operator statuses,
source identities, witness ordering and current pin checks retained. No change
to the explicit all-assignment enumeration/proof algorithms: tests compare any
optional expansion through the same existing exact proof and output. Compact
intake refuses nonexact grammar or overbudget closure (no partial slots or
transport). Both methods require actual HKB binding, no substitute provider.

Actual current upstream core SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.
Exact baseline and patched source pins: `compact_slots_patch/COMPACT_SLOT_SOURCE_PINS.txt`
(GY40 commit `46bbcd0080528424c639b582f87d4b6202f0a905`). New code SHA256
`6fa5fe77ffa8b6deef7acefb5075e4ae159c3317835b5c4e1d71095636a9e473`.
Only contextual direct patches (7 files) in that folder; apply atomically with
new module and tests if retaining explicit opt-in. No branch push by child.

## Fresh actual HKB panel, fixed same output/cap

Preregistered `COMPACT_OBSERVED_SLOTS_PROTOCOL.md`: CAL/HELD36 each,72 actual
Map owners, finite domain sizes8/32/64/128, fanouts1/4/8, clean/source-rich/
functional conflict-or-missing-filtered regimes; unrelated scope records exist.
288 panels ×2 methods ×6 caps =3,456 matched trials. All576 full arms exact
same output excluding measured cost (includes selected witness and complete
source/role/version refs); independent raw slot/row and triangle count oracle
(and exhaustive finite source matching) checked every complete arm. Zero
wrong count, source capacity, witness, cap or unqualified partial output.
No weakened count or source method: same width2 bucket, same factorized
adaptive separator + support_keys, same grouped cutset, same source capacity
Kuhn free-first. Partial exact count with separately deferred selected output
keeps existing status and does not count as complete requested output.

HELD 36 per objective (generic → compact):

| Objective | Median full logical work | Median paired ratio | Complete at cap32768 | Full work wins |
|---|---:|---:|---:|---:|
| width2 bucket | 27,345 → 25,509 | .9317 | 20→20 | 36/36 |
| factorized adaptive/support | 20,034.5 → 18,058.5 | .9053 | 23→25 | 36/36 |
| cutset grouped | 73,355 → 71,843 | .9741 | 12→13 | 36/36 |
| source capacity | 599 → 595 | .9759 | 36→36 | 28/36 |

Intake-only paired median work ratio **.6247** (−37.5%); median4,919→2,998.
Strong full downstream exact count proofs still dominate work, so no whole
operator −37.5% claim. At matched cap8192 width2 7→7, factorized9→10,
grouped6→6, source36→36. At cap131072 factorized33→35; width2 31→31,
grouped21→21. At cap512 source14→15 (all count arms deferred). All36 qualify
both at10M. In source capacity, eight held cases do not reduce logical work;
no sparse/default advantage claim.

Actual descriptive Python measurements (HELD n≥64 only,18 panels, 3 repeated
full runs alternating order; no native energy or hardware claim): width2
median20.260→16.221ms, factorized15.766→11.892ms, grouped45.398→39.067ms,
source .373→.224ms. Python `tracemalloc` additional peak width2 median
1,167,030→1,117,544 bytes (paired .9604), compact intake only520,292→506,116
bytes (paired .9124). Peak is Python allocated transient/output memory, not
whole HKB/physical memory. Exact output transport still contains all canonical
EdgeRefs by contract; savings come from no duplicate replay construction and
more specialized declared pair verification.

## External unchanged U16 author scope transfer

Pinned62 original Git blobs at U16 commit
`8cfbb195f8884e46a73074b7478d3adc4c03ca13`: unchanged original chess
ScopeTests, GeometryTests visible Map and benchmark.audit variants as previously
collected. No source modifications, extra geometry, hidden truth, trained law
answers or native simulation. Actual observed typed scope triangle from original
vocabulary only. 23 actual Maps,81 original scope panels×2 objectives (162),
1,944 matched cap trials,324 full observed exact count/source completions, no
wrong fields/count/cap/refusal. Count median7,673→7,047, compact wins48/81;
source capacity negative267→278, compact wins0/81. At cap8192 both count45/81,
source81/81; all qualify by32768. Sparse chess count/selected source negative.

Actual CPython opcode/profile probes on each authored family verify exact
actual index lookups, raw row and record gets, no global facts load, non-get
mapping access, Map construction/dump/digest. For each of geometry/audit,
150 actual requested slots,150 observations, both perform300 actual HKB
lookups,300 record gets and300 actual raw row returns (producer and independent
replay), but canonical `EdgeRef.__init__` calls exactly300→150. Intake work
2571→1845. Chess4 requested slots,2 observed rows: 8 lookups/4 record gets
unchanged, EdgeRef construction4→2, but intake82→93 due fixed stricter
qualification overhead. This supports local extraction performance, not
readout/native or materialized reduced HKB storage.

## Regression and safeguards

Dedicated 4 tests pass: 44 fresh actual intake+dual projection parity across
path/triangle/square/skew/repeated/self/missing/conflict/functional/filtered;
21 fresh actual maps totaling147 full count/selected/all expansion/source
allocation/stability/resilience result parity plus 735 compact exact cap
checks; forged current owner/gen/scope/role/subject/object/source/order/omitted
or duplicate edge/slot receipt tamper, current revision and exact cap refusals;
actual same-hash malformed local Fact/Role subclasses fail closed, malformed
shape and resource bounds. 56 selected existing+new tests pass under exact
actual core (13.27s, no skips). Existing generic result/charge paths not edited
except exact additive keyword with unchanged default call; no default/public.

**Recommendation:** retain explicit compact count intake in GOA research.
Meaningful exact same-output work/time improvement on larger declared finite
counts, no hidden global scan or new memory. Do not select automatically:
sparse/source author negative remains. Continue to require cold independent
current replay of all raw slots; neither source version equality nor previous
receipt permits skipping them. Do not extend to arbitrary depth/recurrent/
geometry until independently deriving and verifying an equally complete
requested slot grammar. All existing native/stock boundaries unchanged.

Artifacts: `compact_observed_slots.py`, `test_compact_observed_slots.py`,
`benchmark_compact_observed_slots.py`, `benchmark_u16_compact_slots.py`,
`compact_observed_slots_metrics.json`, `u16_compact_observed_slots_metrics.json`,
protocol and contextual patch/source pin folder.

## Explicit public count-only opt-in admission (separate contextual patch)

Root approved an optional public field on only
`ObservedTreewidthCountIntent`, `ObservedFactorizedIntent`, and
`ObservedCutsetCountIntent`: `slot_intake='compact_depth_one'` (exact str
and literal enum, generic default). No source-allocation or all-conjunctive
intent gains a new mode; direct source compact control remains research only.
Default branches call the original exact operator signature/logic, preserve
positional compatibility and untouched stock/FAST generic gate. The optional
compact branch invokes the existing corresponding direct operator, same
chemistry resource cap and result/charge. FAST menu already delegates these
non-fast named count intents to the full dispatcher, no edits required. New
field rejects bool/str-subclass/unknown method at constructor and rejects
malformed tampered invalid mode at dispatcher before work. No stock fingerprint
or navigation/automatic mode. Existing independent count/condition, selected
witness, table and optional all expansion algorithm is unchanged.

`test_public_compact_observed_slots.py`: 3 dedicated tests pass (2.86s),14 fresh
actual HKB Maps ×3 objectives count/selected/all ×8 methods ×6 caps = **2,016
exact public/direct and FAST full output+charge parity checks**, 336 complete
same-output generic comparator checks; independent raw exact pattern count,
slot status, selected and all expansion retained. Additional actual public
missing binding/unissued clone, invalid resource cap, stale generation and
scope, foreign scope pin, true chemistry reduction exact direct cap, forged
mode, stock/navigation and forbidden source/conjunctive admission. All eight
count arms refused injected otherwise valid current foreign smaller producer
view through independent declaration replay; actual exposed malformed Fact/
Role subclass same canonical hash all arms refuse, actual unfiltered functional
conflict retained. No partial current transport or runtime execution.

Public patch `compact_slots_patch/cognitive_menu.patch` against exact generic
source hash in pins (GY40 and unchanged in GY41 cb2f7074). Apply contextual hunks
with count modules/new reader/test; no other dispatcher/source-allocation
public modifications. Direct source optional patches are needed only to retain
historical benchmark controls, not public promotion.
