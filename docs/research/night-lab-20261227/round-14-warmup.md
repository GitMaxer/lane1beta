# Round 14 — physical warmup ownership and exact stage chronology

Base `dc442fcebc97d23aa29ef7a722ead54165440213`. CPU PyTorch 2.6.0; actual reduced Flat 2 × 32 native `IntegratedOrganism.tick` with 64-wide stimulus. No G3/checkpoint/GPU/trainer edit. No new learning rule, physiological constants or acceptance policy.

## E/I/C/R: 5/4/1/1 = 15 — frozen local receivers were learning during legacy knowledge-pack warmup

`Flat.freeze_internal_warmup()` explicitly promises an SLL/Mesh/apical-gate adaptation context while freezing column-local synaptic and basal dendritic learners. Its existing synapse flags only close `GenesisSynapse.learn`; the `inject_apical_error` branch also respects the column's warmup flag. However, the actual `CorticalColumn.step` receives `learn=True` on an admitted physical training tick and independently teaches PV/SST and `DendriticTree.w_syn/alpha`, without consulting that flag.

Reproduction: three ordinary physical training ticks on the same core, then six ticks within `freeze_internal_warmup` using `route_lock_ids=[0,1]`, `training_active=True`. Physical clock 3 → 9 and both zones chemically admitted on each tick. Absolute max coefficient change by receiver (actual old baseline):

| Zone | PV | SST | basal alpha | basal w_syn | sampled w_ff slow | apical gate |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.0013637766 | 0.00000341237 | 0.0018384457 | 0.0006207228 | 0 | 0 |
| 1 | 0.0024938434 | 0 | 0.0033379793 | 0.0011735708 | 0 | 0 |

An explicit context with no physical ticks also added a previously absent `_knowledge_pack_warmup_active=False` to serialized runtime, changing the raw SHA even on an empty or exceptional exit. Existing false markers were preserved by the baseline; absent markers were not. E/I/C/R 5/3/1/0=14 for that separate ownership bug.

Candidate: let the warmed column's *local forward learner* see `learn=False`, after the existing physical/receptor admission. Keep external `_mod_ctx.learning_enabled`, current chemical exposure, ordinary physical dynamics and SLL-owned apical-credit dispatch intact. Restore marker presence/value on exit instead of synthesizing a serialized flag. Clarify the reported frozen PV/SST receivers. No change to behavior outside the explicit warmup flag. Current fixture did not produce actual positive apical-gate update under the optional direct gate probe; this is **availability**, not evidence the SLL adaptation succeeded. The existing credit API and its admission are not modified. Other integrated learners outside these promised frozen column receivers are not globally frozen by this historical warmup context, and this fix does not claim that they are.

Candidate comparison: steady native training across six warmup ticks changes **zero** frozen local weights (PV/SST/basal alpha/w_syn and every column synapse fast/slow array). Both zone chemical availability flags still true, six exact physical frame IDs 4–9. Training after exit again changes a local receiver. Empty and exceptional context exact aggregate raw-state rollback passes with marker absent and explicitly false. Ordinary non-warmup `training_active=False` and `True` runs independently compared to exact pinned pre-patch `CorticalColumn.step`, restoring the same actual owner anchor between runs: 12/12 tick-level raw runtime SHA, source spike SHA and mesh activity SHA equal. No projection or weaker comparison.

## Native physical corridor vs useful transfer — observation only

The existing staged chemistry-gain-only contract (`run_staged_trial`) and legacy `freeze_internal_warmup` are different modes: former is independent rollback evaluation with *all learning disabled*, latter permits specific internal learning. Neither is authorization to release a foreign-rule candidate into online learning. The manifest validates foreign rule ↔ `chemistry_gain_only`, and reports `assimilation_claimed=False` / `online_continuation_tested=False`; no production release API established by this study.

1. Actual same-owner four-tick `evaluation_context` produces exact frame receipts from source zones `[0,1]`: broad physical rate interval [0,1] and mesh norm [0,100] passes 4 active samples per zone. Impossible narrow interval zone0 [1,1] rejects. All frozen local weights and exact aggregate SHA roll back. This is native physical evidence, not a held-out language score. Active-but-silent is measured separately from inactive (the native corridor gate skips inactive observations and counts exposure).
2. A true `export_module`/`make_candidate` no-op `cortex/0` candidate (`external-probe`, `chemistry_gain_only`) on exact same tiny owner plus `run_staged_trial` under fixed 2+2 physical tick windows demonstrates why corridor alone is insufficient. Real callbacks consume actual native `ZoneEventFrame` data, score mean spike activity solely as an eventful fixture (not language competence), case IDs independently assigned, and the fit callbacks return continuous tick IDs 1–4. All-tick broad corridor passes [4,4] exposure, but endpoint gates are [True,False,False] because initial physical activity is followed by silence/retention failure. Result `REJECTED_STAGED_GATES`, `x_ticks=None`, no learning or assimilation claim, exact entire original runtime SHA restored. This suffices to falsify the notion that corridor admission alone proves successful language transfer. It is not representative of actual G3, estimates no true x, and artificial fixture IDs do not measure held-out task generalization. Chemistry/physical trajectory is deliberately not rewritten to force a pass.

### Regression evidence

`tests/test_nightlab_round14_warmup.py`: initial 8 tests, candidate 8/8; exact baseline 5/8 (three expected failures: two absent-marker exit forms and forbidden local weight updates); broad focused suite 79/79 including initial 8 (knowledge pack, handoff, trace acceptance and prior Wave29/39 tests). Additional full native staged no-op test independently reproduced as standalone before being added; final dedicated suite 9/9 (80 distinct focused tests including the previous 71).
