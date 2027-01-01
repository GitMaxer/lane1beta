# Y212 incremental column-norm certificate for efficient awake credit
Initialize from actual complete pre-dose W, then advance per-column
upper norms only after exact observed native rank-one writes, with
original arithmetic error envelope. All83 actual native W updates,
4,171,331 actual column bounds checked offline: zero violation.
Maximum bound/actual norm ratio1.05141, max absolute slack .46026.
O(V) maintenance median .673ms across actual observed writes.

Independent Y211 comparison: all46 actual scalar and46 actual Pareto
clone receipts exact; all92 strict/tolerant floor decisions unchanged,
strict33/35, tolerant46 each, zero observed bound violation or false
certification. Max bound2.496e-6 and observed error/bound ratio .11307.
Actual full certificate component including all-rival margin arithmetic
median13.82/13.02ms tracked vs80.16/80.41ms original (separate archived
replay runs, approximate 5.8–6.2×).

Independent alternating fixed actual receiver benchmark, original
norm-scan + error envelope vs tracked-envelope-only:
| seed | original bound ms | tracked bound ms | maintenance ms |
|---|---:|---:|---:|
|3803|69.52|.774|.476|
|3809|71.26|.956|.489|
13 alternating reps per actual matrix, initial exact norms. This is
the isolated bound construction (74.6–89.8×), excludes score/rival
evaluation, original write, native ownership, and other runtime.
One focused 20-update arithmetic test PASS. Need exact native source
and revision continuity across external mutations, checkpoint restore,
GPU/TF32 separate, refresh if unknown write or bound grows.
Not user semantic authority, no native live hook or default.
