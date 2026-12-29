# Interim independent pilot: repeated acquisition failure and seed302 null gate

This snapshot extends the previous six-arm seed301 matched analysis with three negative seed302 primary arms and seed303 stock. There are now 11 complete native archived runs out of the 24 registered; the remaining runs are in progress or queued. No filtering, seed substitution, held-out optimization, or production source change.

**All four preregistered seeds have failed the fixed old acquisition qualification** (all 6 free literal controls complete with exact bytes plus learned EOS):
- 301 disjoint 1/3 token, 5/6: one longer response gets two correct decisions, then no_mesh_event at third content; no learned EOS. The six-arm dose-controlled content writer gain is conditional, as previously reported.
- 302 shared-suffix 2/3 token, 2/6: all three shorter responses begin eventfully with quiet instead of garden (expected rank2), one later no_mesh_event, two later learned EOS; one longer response later no_mesh_event.
- 303 repeated independent seed with disjoint 1/3 token, 4/6: all short correct. Both longer failures output winter blue blue + learned EOS rather than winter blue lantern, all decisions eventful and target rank2 at the wrong third content.
- 304 shared-suffix 2/3 token, 0/6 from completed pre-acquisition/role-bank receipt (stock post evaluation still ongoing; no new fully archived run counted for seed304 in this snapshot). See pre_304_stock.json separate initial qualification evidence.

## New negative gate result: seed302 four primary arms

| Arm | Factor known complete | Off known complete | Post old lexical | Negative content /10 | Actual mesh writes |
|---|---:|---:|---:|---:|---:|
| Full writer, protected W | 0/6 | 0/6 | 1/6 | 10 | 28 |
| Content-only | 0/6 | 0/6 | 1/6 | 10 | 20 |
| EOS-only | 0/6 | 0/6 | 1/6 | 9 | 8 |
| Zero/freeze single writer | 0/6 | 0/6 | 1/6 | 9 | 0 |

All native 302 arm pre-states identical. Factor-cue correct known source owner 6/6 in every arm; negatives owner/head absent. Stock/content/freeze after on all three shorter aliases emit full longer payload [quiet,garden,path,EOS]; all three longer aliases emit [quiet,path,EOS]. EOS-only has one shorter alias emit [quiet,EOS], all six fail. Hence content gating does not rescue this shared-suffix identity collapse. This is separate from the seed301 EOS-margin recovery; a correct source is not equivalent to correct representation/readout. Count/norm controls in flight.

Seed303 stock after role known 0/6 on both factor/off, old post4/6, 2,136 actual simulation ticks and SLL93. Its repeated-token error demonstrates a further non-EOS problem even in an independent disjoint suffix seed.

**Accounting:** 21,448 physical simulation ticks, SLL1,083 (280 new role SLL), 121 repeated owner replay instances, 32 native focused and 3 gate unit tests passed previously. 11 completed raw results; full local receipts SHA manifest, deterministic compact public summary/excerpts only. Not a complete pilot, not GPU-ready and no production default. Higher priority: separate pre-GPU acquisition diagnosis (native eventless recovery vs eventful wrong identity vs true early EOS) while fixed pilot finishes. Keep 305–308 extension unrun until a distinct fixed acquisition gate is developed.
