# GOA-YELLOW – controlled stock multi-source readout diagnostic (negative)

`test_stock_multisource_readout_optional.py`: stock **only**, no HKB/GOA source mapping or GOA execution, no runtime modifications. CPU opt-in with existing fresh tiny Flat fixture, seed20261206, fixed synthetic vocabulary, no model files/checkpoints. GOA-yellow stock source unchanged. One test passes (8.900s last run, committed package 9f1b9b2a). Test success means protocol/receipt checks passed, **not** semantic utility.

## Exact parent and acquisition

The same two predeclared lessons acquire the two actual stock pages/events: 2/2 (no retries), 34 ticks each, 5/3 native updates, selected Event tick22 zone0 with 32 local spikes/18 own Mesh tags and tick68 zone1 with 19 spikes/29 tags. 128 actual Event rows across acquisition, 27 eventful. Both distinct source code/Page/Event pins verified; two actual source zones differ. No manual Events.

After acquisition, clone full `export_runtime_state()` in memory; before **each** stock arm, `load_runtime_state(...remove_missing_attributes=True)` restores exact complete digest including RNG, clock, bank and exported weights; after each arm restore is checked again. Both literal teaching inputs (`neurons sensory` and `signals basal`) use their matched acquired source, other acquired source, same-source zero-dose stock `observe`, and exact repeated same-source CB. Declared same seed, stock budget2, max_gain=.1, max_tokens3, no forced zone/extra dwell/sham lease. No fabricated same-zone source or matched-dose scaling; acquired lease disallows source-only flat sham, deliberately not bypassed.

Symmetric observer captures actual `life.tick` call/frames and per-event zone/source counts, chemistry (`zone_state` ATP/ADO/load, global inputs and post-tick pools), and actual native score rows via stock `predict`. Actual `RoleWindow.plan` objects and `plan_role_read` independently verify ordered Page/role/Event/geometry pins, exact stock role selection chronology and delivered dose formula. No raw tensors/weights written; compact hashes/counts only. Each of 8 arms actually ran 6 ticks (6 frames), 1 role window, 4 source-qualified role delivery rows, 4 actual local Event objects, one 17-ID score row. This is the tiny stock decoder's observed score width, **not 50,257 full vocabulary**.

| Query | Arm | Actual ticks | Positive dose rows | Sum actual dose | Eventful local rows | Generated tokens / natural EOS |
|---|---|---:|---:|---:|---:|---|
| 0 | matched CB | 6 | 4 | 0.02927106238 | 0/4 | 0 / false |
| 0 | other CB | 6 | 4 | 0.02922906968 | 0/4 | 0 / false |
| 0 | zero observe | 6 | 0 | 0 | 0/4 | 0 / false |
| 0 | matched repeat | 6 | 4 | 0.02927106238 | 0/4 | 0 / false |
| 1 | matched CB | 6 | 4 | 0.02922906968 | 0/4 | 0 / false |
| 1 | other CB | 6 | 4 | 0.02927106238 | 0/4 | 0 / false |
| 1 | zero observe | 6 | 0 | 0 | 0/4 | 0 / false |
| 1 | matched repeat | 6 | 4 | 0.02922906968 | 0/4 | 0 / false |

**116 actual stock ticks** (68 acquisition, 48 reads). Read-out result negative: **0/32 Eventful local Events, 0 local spikes and Mesh tags in delivered Event rows, 0/8 eventful score rows, 0/8 generated content or natural EOS**. All 32 ordered role delivery rows/actual Event source and local count/chemistry checks passed (24 positive-dose CB; 8 zero-dose observe). Exact score pins and empty output are descriptively same between matched/other/zero observe for both queries. This is a silent receiver, not a null semantic effect under adequate causal control.

## Strict dose comparability and full-state negative

For matched vs other CB, total dose differs only ~0.14%, but the two acquired sources reside in **different local physical zones**. Require exact same position/start/CA3, previous selected token prefix, actual tick+zone+role, base afferent, and dose tolerance `1e-7` relative. **0/4 eligible same-prefix-zone-role-base slots and 0 equal-dose slots for each comparison; 0/2 dose-comparable causal comparisons.** Similar aggregate dose alone does not qualify; no claim that other-source dose caused changed or unchanged cognitive output.

Same-source repeat: **2/2 exact physical frame, chemistry, activation-feature bytes, ordered receipts, local Event values, score and whole generation output excluding wall latency**. Strict full post-runtime digest equality is **1/2 on last run**, not 2/2. For query0 the only two integer byte differences occur at `core._apical_episode_cache.memory_stamp.items[0].items[1/2]`. Stock `_language_apical_memory_stamp` records `id(value)` and `value.data_ptr()` (plus shape/dtype/version), and restores create fresh tensors; these two allocator stamps differ, **all other exported post-state paths exact**. Test retains the full digest mismatch and verifies the exact differing paths; no live normalization, no claim of full final byte identity. Exact pre-arm/common parent and restored post-arm parent checks passed for all 8 arms. Native weights and bank unchanged by reads.

This negative localizes the blocker to receiver activity and matched physical intervention in addition to the still-missing HKB↔native source association. No GOA scheduler, ZAP/plasticity/Blue or runtime modifications; no semantic proof or production activation.

## Reproduction

Same optional CPU deps/test checkout as native fixture tests; no HKB source required since this is stock-only. Default detached CI explicit skip.

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_STOCK_TEST_DIR=tests \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_multisource_readout_optional -v
```
