# CAM LVI: factorized two-anchor native gradient coreset
**Default-off local historical replay; promising objective, bounded language evidence.**

Use only actual native historical event features X and known historical training target IDs, with real native projector W at the post-old and post-new learning anchors. Compute the local per-event rank-one proposal g_i=x_i e_i^T, e_i=onehot(y_i)−softmax(x_i W), matching actual float32 native error construction. The exact gradient-inner-product identity K_ij=(x_i·x_j)(e_i·e_j) avoids materializing a full d×v gradient per event. Select a fixed cardinality budget by representative-prefix greedy squared residual against the full observed bank gradient, followed by at most four exact improving swaps. Current-only K and dual normalized K_current/trace(K_current)+K_old/trace(K_old) compare against uniform sampled events and static largest historical loss; replay every selected set in chronological owner order to isolate selection rather than changing learned order. No newly created target, derivative through time or extra physical credit. Each selected event uses the actual existing native readout-only SGD call, never fabricated Mesh eligibility. Independent audit materializes full local gradients only for reference and reconstructs every actual native W update.

## Results
Fresh seeds281/283/293, 133 actual historical source events. Four equal-budget arms ×16 writes per seed =192 actual native local readout writes, no extra physical ticks/Mesh events. Exact protected owner and source feature proofs. Source anchors are actual old/new trained states, no evaluation labels in selection.

| Fixed anchor squared matching error (sum across seeds) | Uniform | Largest static loss | Current Gram | Dual Gram |
|---|---:|---:|---:|---:|
| Current gradient |57.041|194.695|15.463|16.491|
| Reference gradient |72.011|224.850|21.837|21.219|
| Normalized dual |1.1160|3.6630|.3213|.3266|

Current Gram reduces current matching error 72.89% vs uniform and 92.06% vs static largest loss; dual Gram reduces reference error 70.53% vs uniform. Three Gram arrays accounted 44,376–48,600B per fixture vs 2,751,312–2,879,280B for hypothetical materialized float32 full gradients (only this algebraic allocation comparison, not process RSS or full model memory). The actual downstream efficacy is more modest:

| Actual conditional correct | No replay | Uniform | Static error | Current Gram | Dual Gram |
|---|---:|---:|---:|---:|---:|
|Old (/72)|36|36|35|36|37|
|New probe (/102)|37|39|36|39|40|
|Fresh (/66)|13|16|17|18|15|

Free old/new/fresh correct: no replay4/3/0, uniform4/3/0, error5/3/1, current Gram4/3/0, dual Gram5/4/0. No both-correct pairs in any arm. Dual Gram shows modest old/new gains; current-only Gram best fresh conditional count, not free competence. Event availability fixed in each matched evaluation (old57/72,new76/102,fresh47/66). Keep mechanism experimental; stronger fresh public geometry and actual G3 acceptance are required.

Source SHA d77260e1658c57af51a547fa13eb28a8f090ccc006fc31cfee09a5b8553f08a4; [raw gzip JSON](cam_phase56_native_gradient_coreset_2026-12-28.json.gz) SHA 0b98e2c70a68cff772d7b68237d46daf98daa7e4971b7c8f58960f8bf25e57; [audit](cam_phase56_native_gradient_coreset_audit_2026-12-28.json) SHA d83792aaf32950b1661b11faae964f6ef0c0c3c93080c7387dffd495352cb5c5. Unit3 passed.

## Research
- [Google Gradient Coreset Replay](https://research.google/pubs/gcr-gradient-coreset-based-replay-buffer-selection-for-continual-learning/), [Amazon gradient matching coresets](https://www.amazon.science/publications/gradient-matching-coresets-for-continual-learning), [gradient diversity](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e562cd9c0768d5464b64cf61da7fc6bb-Abstract.html).
- [GLOBE trajectory-aligned gradient matching](https://arxiv.org/abs/2608.02690), [2026 CoLLAs replay/alignment](https://proceedings.mlr.press/v330/abbes26a.html). These motivate candidate selection and independent outcomes; this uses only actual local rank-one SLL geometry, not their full learning procedures.

G3_tested=false; release_permitted=false.

Local CPU contract: 3369 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
