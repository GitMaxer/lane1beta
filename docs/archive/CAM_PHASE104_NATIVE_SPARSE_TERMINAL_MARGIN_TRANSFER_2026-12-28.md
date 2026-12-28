# CAM CIV — explicit native disposable W-only sparse credit and transfer

## Contract and design

CIII proved detached feasibility on five actual frozen TRAIN banks with 25 independently verified numerical stress trials, including artificial 50,257-column lifts. That result cannot establish native training or generation quality. CIV applies the sparse correction **only on a small actual native research receiver**, comparing it against the original dense terminal-margin solver from identical observed TRAIN banks and exact initial W, not from large synthetic lifts.

Explicit `apply_sparse_terminal_margin` requires disposable=True, exact idle owner and source hash, exact TRAIN bank hash, quiescent prediction credit, normal SGD mode, no adaptation/optimizer side path, and complete frozen-feature witness from the sparse solver. One atomic W-only copy only for certified feasible positive full-rival margin and drift checks; no copy otherwise, exact before/after state identity for all nonprojector state, physical clock and native update count preserved, exact rollback on exception. Negative foreign-bank hash is deliberately exercised on each actual native owner before sparse write and must be pre-mutation no-op. No default training/inference hook, no live context/event activation, no G3, no production permission. Native owner write receipt is separate from zero-write detached numerical solver receipt.

Compare dense max8192 iterations versus sparse active-set bounded inner2048/outer8 (same R2/m.15/relative EOS fraction.5/drift cap1.5, full vocabulary), same observed TRAIN key split and all actual naturally EOS-winning terminal rows. The sparse algorithm exits on feasibility, not equivalent optimal slack; different W may change held transfer. Same reconstructed native geometry4×256/top2, 31 actual decoder columns. Each arm independently restored to exact origin; two explicit W-only training corrections are separate counterfactuals, not accumulated native learning. Evaluation uses no-retry, learned phase-aligned retry, and eligible phase-aligned control, same exact first warm/availability receipts across W-only arms, actual raw eventful next/EOS/halt/content and positive consumed scoped source scored independently without injecting answers. Preserve all known/invalid denominators and negative outcomes. Repeat seeds1153/1181 and locked fresh1261/1277/1279; no held-key labels in fit.

Main boundary: [maintainer #43 note](https://github.com/GitMaxer/lane1beta/issues/43#issuecomment-8157226672) confirms main 66bd740 completes the narrow #30 current-receiver lease reconciliation, not any live CAM hook. Historic research owner/capture contract is not current-main admission. Future promotion requires exact-current compatible owner/scope/clock/transaction/thread/task/resource and capture budget requalification, including nested, foreign, revoked, exception and overbudget controls on current source. #43 remains open. This branch is explicitly experimental; no main changes.

## Actual native results

Exact runtime SHA `68b72d2993dd8662bceeaa4e83a5cecf861fde412bef86b09368dd87ead6356f`. All 5/5 actual banks certified by dense and sparse independently, 10 actual single W-only atomic writes across counterfactuals, no native learn_batch updates/ticks from installation, all 5/5 wrong bank hashes rejected without state change. 5 reconstructed organisms,120 actual acquired terminal records,720 acquisition ticks. **524 actual free rollouts,5816 physical probe ticks,1952 physical free decoder frames** including unique TRAIN captures and independently repeated held arms.

| Same 60 held queries per arm (30 known /30 invalid) | retries | raw known exact | supported known exact | invalid halt | invalid unsupported content | invalid empty | sources recovered | correct recovered | physical ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense/none | 0 | 8 | 7 | 24 | 2 | 4 | 0 | 0 | 608 |
| dense/learned | 12 | 18 | 17 | 24 | 2 | 4 | 12 | 10 | 744 |
| dense/eligible | 18 | 22 | 22 | 24 | 2 | 4 | 18 | 15 | 828 |
| sparse/none | 0 | 8 | 7 | 24 | 2 | 4 | 0 | 0 | 608 |
| sparse/learned | 12 | 17 | 16 | 24 | 2 | 4 | 12 | 9 | 744 |
| sparse/eligible | 18 | 21 | 21 | 24 | 2 | 4 | 18 | 14 | 828 |

Both solvers identical actual search cost/physical tick counts per arm, 12/18 exact learned action triggers, six missed, no false trips, no repeat-next after retry. All physically admitted phase-aligned retries acquired positive sources (12/12 learned,18/18 eligible); positive true source still does not guarantee correct token. Sparse loses one supported known answer on repeat1153 key4/B (dense actual top-down, sparse actual bottom-up), even though action and source acquisition were physically identical. All measured aggregate arm metrics identical between sparse and dense on **three locked fresh seeds**: learned known raw exact9/18, supported8/18, invalid halt14/18 (four silent invalid, not explicit halt), actual retry4/8 eligible, four misses, three supported correct recoveries. Eligible control supported12/18 with eight actual retries, seven correct recoveries. Fresh physical ticks400/458 learned/eligible. Repeat1181 still has two unsupported invalid outputs. This is not a no-regression or production promotion: actual fresh transfer aggregate parity, one repeat regression, incomplete refusal/action reliability. Keep dense default; sparse explicit experimental path.

Native-style FP32 frozen bank min slack dense vs sparse by seed:
1153 .081984→.012815, 1181 .012770→.012769, 1261 .117399→.042072, 1277 .181087→.092535, 1279 .188752→.145322. Sparse peak active constraints 72–147. Actual local solver-plus-owner wall times dense [4.613,5.243,2.490,1.245,1.118]s versus sparse [1.099,1.443,1.057,1.253,.757]s across independent same-bank arms, includes negative bank preflight in sparse; different optimization stopping condition, not equal maximum-margin or guaranteed speed. Four of five observed faster; 1277 similar/slightly slower. No full-vocab native owner >31 columns and no actual G3.

Next CV: independently qualify the **required correction radius** on five already observed genuine TRAIN banks using only positive full-primal witnesses and negative sparse-dual proof, not inferring no-feasibility from an iteration cap. This addresses norm/safety budget planning, while subsequent held transfer needs actual native validation and matched current-main gates.

## Evidence

- [Repeat raw](cam_phase104_sparse_terminal_native_repeat_2026-12-28.json.gz) SHA256 uncompressed `705b7dbb1de337dc8269ff186c5f420154a55bb5883b69174313130664dda8d9`; [audit](cam_phase104_sparse_terminal_native_repeat_audit_2026-12-28.json).
- [Fresh raw](cam_phase104_sparse_terminal_native_fresh_2026-12-28.json.gz) SHA256 uncompressed `113e537a2f2f282eb012799d2ca0432c8e3963898c084b53548b850c6e942feb`; [audit](cam_phase104_sparse_terminal_native_fresh_audit_2026-12-28.json).
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.cam_sparse_terminal_native_probe --seeds 1261 1277 1279 --out /tmp/civ.json`; `python -m tools.probes.cam_sparse_terminal_native_audit /tmp/civ.json --out /tmp/civ-audit.json`.
- G3_tested=false; release_permitted=false.

Cloud CPU validation: **3472 passed, 8 skipped, 15 subtests** (464.50s); **1006 NightLab** (100.10s); final focused sparse native transfer and solver **6 passed** including independent raw archive re-audit. Compile/diff check PASS. Research branch only.
