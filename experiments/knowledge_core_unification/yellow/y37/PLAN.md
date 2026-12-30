# Y37: actual per-source apical write attribution
Y32 traced sleep-induced degradation to shared SWR learned apical context,
with trace fallback exactly recovering observer output. Source gating
alone still harms the four replayed sources. Test whether shared matrix
cross-source gradients are the culprit even at a correct selected row.

Capture actual represented FP32 pre/post row snapshots around each true
qualified callback, no extra native updates. For source s, define its
telescoping attributable update in FP64: D_s=sum_{callback with s}
(W_after-W_before). Preserve baseline B and require B+sum_s D_s reconstructs
actual global final W bit-exact (FP32). Source-specific read uses native
sparse score path on B+D_s, no global W write. Only exact current query
source/actual native selected row/current fact/callback marker allowed.
Others fall back to original trace cue. No target, decoder or token
selection hook. Test other-source sham (cyclic actually replayed row,
norm-matched delta; never deploy or confer authority), stock and repeat,
trace fallback, scoped global, source-specific, and full SWR ablation.
All same-owner, same original chemistry and physical ticks. Independent
audit verifies source callback row snapshots, full matrices and native
score receipts and exact nonreplayed fallback protection. Known seed
3461 is causal localization only, fresh source-owner seeds needed later
if useful.
