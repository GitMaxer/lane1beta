# CAM LXXIV: bounded native online retained-union gradient coreset

**Experimental mixed result; default off.**

At each actual old native CE write, retain at most m=16 historical feature events. If full, consider only the m current resident entries plus the one newly observed actual event; at the actual post-write projector W, form local historical grad g_i=x_i e_iᵀ with exact current local CE e_i. The factorized gradient Gram K_ij=(x_i·x_j)(e_i·e_j) avoids materializing past full projector-gradient matrices. For n=m+1, the cost of evicting candidate v while approximating the scaled retained-union sum is

J_v = || (1/n) Σ_i g_i − g_v ||² = Σ_ij K_ij/n² − 2 Σ_j K_vj/n + K_vv.

Choose minimum exact cost deterministically, breaking ties by physical source tick. No future samples or full historical owner bank retained by online mechanism. The actual probe retains independent mistake-event source diagnostics and a separate real full-bank control for audit; this is not whole-process memory measurement. Greedy one-candidate union optimum does not guarantee global history or later-projector objective.

## Fresh 607/613/617 actual native event streams

125 actual distinct historical owner events across the three common matched fixtures (41/44/40). Full owner125 vs bounded48 entries (16 each; all bounded strategies same cardinality). 77 actual online union eviction decisions, exact post-native-write W reconstructed for each and every selected minimum/victim verified. Largest union Gram 2,312 bytes versus 1,087,728 bytes for hypothetical materialized FP32 per-event W gradients (Gram only, excludes feature/error scratch). Bounded online stored raw features 99,072 vs full258,000 bytes; actual accounted owner bytes177,552 vs427,133, excluding audit receipts. 2,360 actual old learning ticks and 6,420 actual new learning ticks across five arms, 5,943 actual evaluation ticks, 240 actual historical readout-only CE writes (zero physical replay ticks, non-readout owners unchanged). All old/new native source schedules and complete normalized state before replay equal except actual treatment bank and explicitly declared wall record/process-local cache identities.

| Method | Global actual full-history gradient approximation objective after new learning | Old correct /72 | New correct /102 | Fresh correct /66 | Free old/new/fresh |
|---|---:|---:|---:|---:|---:|
|No replay|—|42|50|29|5/3/0|
|Full bank, 16 highest-error replay each|129.505|53|57|34|8/5/2|
|Delta-ranked 16 retained|71.251|41|46|28|5/3/1|
|Uniform 16 retained|72.496|48|56|31|7/5/1|
|Recent 16 retained|35.004|43|50|30|5/3/1|
|Online Gram 16 retained|119.495|50|55|32|7/4/1|

All observed positions eventful, no both-correct pairs. Global current-W objective computed offline against independently matched full historical bank; for full-bank method it evaluates actual 16 selected replay entries (not the entire bank). The online Gram retains the exact optimum of each local union eviction, but later global objective is **much worse** than recent/uniform/delta. Live outcomes are mixed: slightly better old/fresh than uniform, lower new conditional and free new, still worse than full control. Fixed retained-local loss before/after replay also higher for Gram (mean1.988→1.710) than uniform (1.367→1.154). Do not promote solely for local objective or small live count advantage; a bounded aggregate historical gradient sketch or independent larger validation may address this discrepancy.

Source SHA bf1269529c4b4fc1d6ae2545b32a29c3c5a410d3ff110712e75e03d903a29108; [raw gzip JSON](cam_phase74_native_online_gram_2026-12-28.json.gz) SHA 8790df1fb0bbf16b5654294548362ded3197a17910f4d92663859bb3cd2484e0; [independent audit](cam_phase74_native_online_gram_audit_2026-12-28.json) SHA 7ca97f42e8cb66d372fb2856a3a54c4dcf95137bb20fd7c9a8bfa58d6b6fc549.

Research context: [online task interrelations/Pareto optimization](https://proceedings.mlr.press/v235/wu24ab.html), [replay and gradient alignment in continual LLM pretraining](https://proceedings.mlr.press/v330/abbes26a.html), [online curvature-aware replay](https://proceedings.mlr.press/v267/urettini25a.html), [layerwise proximal replay](https://proceedings.mlr.press/v235/yoo24a.html). These motivate gradient geometry and memory budgeting; this native one-candidate factored union selection is a distinct mechanism, no large-model pretraining or global-gradient claim.

## Regression gates

Focused 1 passed. CPU contract + CAM: 3,409 passed, 8 skipped, 15 subtests passed (413.04 seconds); NightLab/native generation: 1,007 passed (88.16 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
