# Round 17 — cumulative branch ordinary native parity against pinned main

Pinned main `f1e893dfaef141b40d05b36c35f930352d2c9fbb` vs complete
Round16 runtime `7e72626fd730b9c0cef1be363265b69b188d6f8e`. Detached
separate actual CPU checkouts, same probe and PyTorch2.6.0 CPU.
Eight configurations: two actual Cortex/SON/SLL owner seeds 19/73,
chemistry actuation OFF/ON, unlocked/explicit route [0,1], 3×128 tiny
native Flat, two physical ticks/window, read-only (local learning off).
No real checkpoint, no external trainer or language-quality claim.

Three ordinary windows per configuration; after each, twice execute
the same branch window inside existing evaluation context. Both repeats
must have exact same complete raw physical/output/state receipt, and
must restore identical actual complete before-state digest on that
same owner. 144 physical ticks per revision including both repeated
branches (288 actual combined); compare all 48 distinct window
observations (96 physical ticks), including eight silent windows.
Every final owner retains exactly six physical ticks after rollback.
All eight initial state digests exact across main/candidate.

## Observed difference localized, not ignored

The initial comparison found 108 differing SHA fields, while every
physical source frame field, raw scores/read features, exposed routes,
source/raster and all other top-level state bytes matched. An
independent second pass added SLL per-field checks: all 152 differences
were localized to **one** serialized SLL value and its derived digests,
`last_mesh_winner_count`. This was the previously demonstrated R10
bug: default verbose telemetry OFF erroneously suppressed the native
winner count without changing actual event gating. A third pass
directly counts real final zonal sources from each physical frame.

| Metric across 48 compared windows | Main | Night Lab |
|---|---:|---:|
| Actual physical final zonal winners | 5,789 | 5,789 |
| Reported SLL winner count sum | 0 | 5,789 |
| Mismatched reported count | 40/48 | **0/48** |
| Actual eventful windows | 40/48 | 40/48 |
| Every other physical/frame/feature/raw score field | Exact | Exact |
| Exact same-owner rollback + duplicate branch receipt | 24/24 | 24/24 |

All 192 differing final JSON fields are this one intended count and
the aggregate/section/field/rollback SHA derived from it, identified
by exact path allowlist and validated against native raw observed count.
No state was excluded from runtime integrity checks, neither SHA was
rewritten or weakened, no tolerance was used. Full cross-source runtime
SHA is **not** identical where the corrected metadata differs. This is
expected, and an external artifact bound to old source must not be
assumed transferable. All other SLL component SHA, all other
serialized top-level component SHA and all compared raw physical and
score fields are identical. These reduced ordinary fixtures support
integration readiness, not proof for every path, G3, GPU or learning.

[Baseline raw receipts](round-17-main-ordinary-baseline.json) SHA
`cb7540e1b7a2a8671229e6e30fbd588cc238e454da10a1eba57d0e279bb563ed`;
[candidate](round-17-main-ordinary-candidate.json) SHA
`c01358494955b2607f236ac80662165e98a3272cbdd8eb65feeb4ce6feb64edc`;
[explicit comparison](round-17-main-ordinary-summary.json).

Reproduce by copying `tools/probes/nightlab_round17_main_ordinary.py`
to a temporary shared path and running with
`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` from
both detached revisions. Then use `--compare baseline.json candidate.json`.
No source edits; archive integrity regression recomputes comparison.

E5 I4 C1 R0 = **17**, independent cumulative ordinary parity with an
intentional R10 metadata correction, not a new patch.
