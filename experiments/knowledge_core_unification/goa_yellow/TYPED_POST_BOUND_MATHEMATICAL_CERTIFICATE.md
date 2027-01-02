# Exact narrow post-query logical-meter upper, versioned

This derivation applies to the actual imported source pins listed in TYPED_POST_BOUND_PROTOCOL.md; not a statement about CPU time, memory, physics, or unseen code. It bounds successful completion in the narrow post-shape contract and all attempted work when the post guard refuses. It does not assert all future external observations satisfy this contract.

## Shape and upper counts

Three independent requested open h queries; exact source-checked current functional roles a,b,h: node→node and mode:node→flag. Exactly two current declarations, both h, paths (a,b)/(b,a), guards mode=day/mode=night, each exactly10 named fit sources and2 current distinct fit scopes outside query context, all same source/fit inventory. Actual queried h slot missing, mode has zero or one positive exact row and if present its value is day/night; each demanded active body slot has zero or one current exact observed row. At most one law active. The only possible per-query demand footprint: h, mode, first body slot, second body slot (latter only if first observed). Distinct predicates, so ≤4 unique slots and ≤3 edges (head missing); h+mode+body call count≤5 because both rules check mode, one cache hit; at most1 first→second transition; at most1 derived endpoint. Aliasing subject/endpoints cannot increase any cardinality.
Independent shape guard must check actual fresh Map after provider reveal; unknown first-hop target not assumed to satisfy this contract. Exact admissibility bound is conditional; failure returns no new result. All exact supplied source IDs/fit pins and actual rows are checked by normal original full proof, not certificate inferred from these counts.

## Catalog and routing work (exact on admitted shape)

- caller_catalog_pin: _declare = 1+2+path2+sources10+2*fit2+guard2=21 each, sort2*(1+bit_length(2))=6, digest inventory2*(1+2+10+2+1)=32. Total 2*21+6+32=80.
- _catalog_declarations: pin6 +2*(declare21+duplicate-check1+type-check(1+2+path2)=5) + sort6 + digest32 =98. issue_law_catalog indexed head inventory 2+3=5, total103.
- paid walk (_walk): base8 + BFS nodes3 + declaration/fit6 + path edges4 + indegrees3 + parent edges4 + leaf setup3 + visits3 + decrement4 + sorting(6+9)=53. Guard is type-validated but not a body dependency.
- independent selection scan: declarations98 + pin/status2 + two raw passes over two laws4 + fit checks4 + body edges4 + sorts15 + result shapes5 + dependency nodes3 + path edges4 + topological elimination6 =145.
- materialize selected declarations: 2+2*(3+2+10+2+1)+3=41.
- orchestrate_reused admission total103+53+145+41=342. No recursive/nested/diagnostics path: no head in body, one-level flat, none diagnostics.

## _flat upper and nested grant split

Fixed preparation: 4+2*(3+path2+fit2+guard1)=20, dispatch2+paths2=4, total24.

Path extraction (shared trie; two paths so no linear unique-path optimization): declaration tokens11, schema4, seed1, role+cache 2*5=10, distinct lookups4, inspected rows3, fit pins4, guard checks2, active trie steps2, body states2, transition rows1 => upper44.

Independent path-plan verification:
initial declaration11 + expected-law inventory2 + pin1 + roles4 + head type1 + 2*(body2+guard type2+fit2)=31.
current view verifier: edges validated and rows reinspected 2*3=6, each slot checked/schema/lookup/reachable role 4*4=16, seed1, role schemas4 =>27. No dispatch construction: path view explicitly incomplete outside requested directed footprint.
independent per-law traversal: slot+edge index 4+3=7, head1, per-law dispatch2, both guard reads/status/ref 2*(1+1+1)=6, active body two states each read+ref+transition ≤3 =>6, final supplied/required footprint compare ≤4+4=8 =>30.
Total ≤31+27+30=88.

Conditional path reason: ephemeral edge/slot/receipt index 3+4+3=10; missing head get1; prefix count4 (no shared distinct a/b chain), rule checks2, fit pins4, guard gets2, guard hop construction2, one active chain body costs 2*(get1+hop1+advance1)=6, endpoint witness1 =>32.

Independent endpoint set union: view slot/edge index7, head get1, two law declarations6, both guard reads4, active two body steps ≤6, active frontier final1, endpoint/witness union2, sort singleton2 =>29.

Total flat actual maximum24+44+88+32+29=217. Existing _flat does not simply spend actual max; it gives half remaining to extraction and half later to reason. Sufficient flat grant:
max(24+2*44,24+44+88,24+44+88+2*32,217) =220.
Hence hard original successful query proof grant80+342+220=642 including caller pin; actual completed work ≤80+342+217=639. Full-chain actual test demonstrates requiring 642 (641 gives reason grant31 and refuses).
Post menu exact worst-case (1+slots+4*missing): guard missing S2,M2→11; first missing S3,M2→12; second missing S4,M2→13; full chain S4,M1→9. Reserve13 separate. Per-query grant655. No claim count of operations approximates latency.

## Post guard and whole batch reserve

Fresh post caller pin80, typed grammar admission5+8+2*(5+10+4)+3*3=60, exact two guard declaration map2; each query dispatch2, h missing lookup4, mode≤9, selected guard lookup1, two body slots≤9 each => ≤34 per query (3*34=102). Final binding/generation/context/fit check8. Successful guard upper80+60+2+102+8=252, reserve256. If malformed/multirow slot, exact _slot charges four before lookup and refuses before reading a multirow tuple; no unbounded inspection. Other failures bounded by hard ledger.
Then original exact three independent full query reads, independently qualify current guard endpoint set, each grant642 plus menu13, original proof still checked. Final batch pin/materialization8. Hard post reserve256+3*655+8=2229. External quote17 => ACTION_RESERVE2246. Budget checked before external action by detached fixture controller. No partial new count/quality if any post query refuses. Actual prior current proof may be known but cannot be relabeled as current after revision.

## Information barrier and limitations

Actual fixture producer's menu authorizes one withheld typed row in an exact empty current slot, not the value of its future target or a bound on every possible downstream slot. There is no global max-row metadata in pinned Map; functional role does not prevent duplicate supporting rows or conflict. Counterexample actual Maps produce identical visible advisory features/choice for a missing first-hop; hidden target's suffix has one row in one Map and 801 in another. Shape gate qualifies first, refuses second. No mathematical guarantee of successful full narrow proof for general arbitrary future row from current observable admission alone. For actual fixture author generator (one row per relevant role/node, removal and single original reinsertion), shape contract follows from generator construction, not from externally asserted digest alone. New runtime guard still checks actual reached current slots, no global scan. No hidden object/source usage before action. If source meter/grammar changes, re-audit and requalify; no runtime activation or physical claim.
