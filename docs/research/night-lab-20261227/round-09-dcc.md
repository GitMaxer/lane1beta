# Round 09 — Current-observation admission of deferred DCC closure

**Pinned source:** `6a96b858cf2ecc0ca84bc3a9ee229e640f9ae02f`. One runtime condition changed in `ziwago/cortex/dcc.py`. No trainer, Flat, integrated physical clock, ACL, retention policy, eta/maturity law, checkpoint, main or GPU changes.

## Reproduced defect and contract

The archived stage-E specification in `docs/archive/2026-11/REFACTORING_BLUEPRINT_2026-11-13.md` (§3.5 / sixth stage) explicitly describes the ready-tick threshold `R≥theta_r AND ITPC_gated≥itpc_threshold`, decrements the hysteresis counter on failed evidence, separates retention authorization, requires a plastic reserve and forbids closure in silence. The current implementation computes `ready_now` and decrements previous count on failure, but admits new closures using only the retained count and not the current readiness predicate. If earlier ready ticks could not close a zone because of retention or a filled quota, the deferred closure can occur on a later completely unready observation.

Actual DCC public tick, 4 zones, window 3, 25% reserve, 8 ready observations with retention=false: age/counters increase to 8, no closures. Next observation fully silent, retention=true:

| Evidence | Old | Patched |
|---|---|---|
| Current readiness | [0,0,0,0] | [0,0,0,0] |
| Hysteresis counts | [7,7,7,7] | [7,7,7,7] |
| New closed mask | [1,1,1,0] | [0,0,0,0] |
| Closure age | [9,9,9,0] | [0,0,0,0] |

The next genuinely ready observation may still use retained hysteresis credit. The patched controller closes three eligible zones then (age 10), not on the failed observation. Already closed zones are not automatically reopened. The controller's leaky count is not replaced with a strict reset-to-zero consecutive counter. This only enforces current admissibility when making a **new** closure.

## Native readout consequence with a dormant tile

This is real legacy dendritic readout training, not a forged DCC tensor passed around the organism. A controlled `DendriticPlateauMatrixReadout` (64 real computed NMDA rows, 4 tiles of 16, 6-token fixture) receives two independent query directions. Only the fixture basal weights and explicit DCC closure thresholds are chosen to exercise the admitted mechanism: window 2, theta_r .02, ITPC threshold .01, minimum events 1, reserve 25%; ACL/Fisher/MCA are disabled in this isolated test so that the local DCC weight gain is observable. The actual native plateau kernel computes L2-normalized drives and actual `_learn_readout_token` performs real local updates, no mocked logits/drives.

- Query A produces nonzero row counts [8,8,8,8]; after 5 supervised updates, DCC closure [1,1,1,0], counters [5,5,5,5]. The open fourth tile is the adaptation reserve.
- Explicitly reopen tile 0, preserving age. Query B produces genuine counts [16,16,0,0]. Tile 3 receives no active NMDA row, excitation/ITPC/event support are zero, yet shared prediction proxy yields readiness .39999759197. It fails the ITPC readiness condition. Historical count remains 4.
- **Old:** tile 3 closes on that dormant observation, closure age advances to 300. **Patched:** tile 3 remains open, closure_age3 is 0 and no fabricated closure reason is emitted. Both owners have the same age, readiness and hysteresis counts [1,6,4,4].
- A renewed query A with supervised target 2 is then actually learned. Old mistakenly allocated the reserve to tile 0 and keeps tile 3 closed; its applied readout weight delta L2 by tile is [2.77034831047,0,0,0]. Patched admits the highest currently ready tile 0 on this genuinely ready observation, preserving tile 3 as the writable reserve; applied delta is [0,0,0,2.02816557884]. Equal local readiness before allocation, different physical row gains from the previously stale closure. This is a causal weight-update distinction, not a result about language performance.

## Correction

```python
candidates = ready_now & (consecutive >= self.window_w) & ~closed
```

All existing history accumulation, retention gate, stable ranking, reserve quota, age/reopen semantics and plasticity equations remain unchanged. The new conjunct simply prohibits a newly committed closure on the very observation that failed its declared readiness predicate. Explicit zero thresholds still follow the existing configurable threshold definitions; the patch does not invent an additional threshold. No new state, tensor allocation class, counter, or clock owner.

## Actual ownership boundary and further research

Native DCC is **not** per-physical-tick Cortex-zone development in this revision. It is readout tile supervision, accessed by `ReadoutRegulators.dcc_readiness` from the legacy dendritic token learner; the primary production SLL is a separate path. Tested on actual integrated tiny Flat:

1. Initial DCC absent. One genuine physical `life.tick` with training_active advances tick 0→1, DCC still absent.
2. Explicit dendritic-only `train_wave_with_neuromodulator_reward` makes 4 actual readout token updates; physical clock advances 1→19, DCC age becomes [200]×4 = 4×acl_dt50, not elapsed physical 18. Another physical tick does not change DCC owner state.
3. Normal old/new paired execution on the **same restored owner** restores the exact full cold anchor SHA before candidate execution. All readout owner and DCC SHA, clock and observed update receipts match. Full post-training raw export SHA differs by six process-local object-identity paths inside `core._apical_episode_cache.memory_stamp` due to actual memory reallocation. Raw hashes and exact paths are retained; removing **only** that exact process-local stamp from the *comparison snapshots* makes the complete remaining data tree byte-identical. This is a bounded diagnostic comparison, not a relaxed runtime SHA guard; no full raw post-training integrated identity claim is made.

Default readout closure feasibility deserves independent calibration, not a silent change: native plateau returns L2-normalized nonnegative (d), so for tile width 16, `exc=sum(d_tile)/16 ≤ sqrt(16)/16=.25`; current proxy `itpc=exc/(exc+.5)≤1/3`, events≤16 and sufficiency≤16/20=.8. Thus `itpc_gated≤4/15≈.2667 < .55` at defaults; no default native normalized plateau can satisfy the ITPC closure threshold. Here the regulator's activity-derived proxy is not observed physical Cortex ITPC. Also retention_ok is currently default-true at this legacy call site, not a calibrated native retention check. These issues, and effective eta saturation with open labels, are separate research decisions. This patch neither changes default thresholds nor claims readiness, retention or long-lived learning is solved.

## Validation

- **75 passed, 4 skipped, 1 pre-existing pytest deprecation warning**, final selected CPU regression gate, 3.78s (7 new test cases). Four skips are CUDA.
- **480/480 exact full DCC state SHA** ordinary old/new schedules (4,7,16 tiles ×2 seeds ×80 steps; nonuniform taus, ready/silent transitions, retention, reopened zones and varied dt). These schedules respect current admission when authorized.
- **200 independently paired one-step valid state comparisons** on mixed readiness/retention/reopen, from equal owner snapshots: **194/200 whole-state identical**, exactly six changes corresponding to six previously stale new closures. All non-closure fields byte-identical in 200/200; patch never closes a currently failed tile. This identifies the intentional boundary, not a broad behavior drift.
- Actual readout controlled consequence and integrated ownership control above, with pinned old function body run on the same runtime source. Same-owner full anchor verified; post-run process-local cache stamp difference disclosed.
- Evidence: `round-09-dcc-evidence.json`. CPU PyTorch 2.6.0; no G3, GPU, actual language quality or performance claim.

```bash
git show 6a96b85:ziwago/cortex/dcc.py > /tmp/round09-dcc-baseline.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  tools/probes/nightlab_round09_dcc_closure.py --baseline-source /tmp/round09-dcc-baseline.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_nightlab_09_dcc_closure.py tests/test_v21_dcc.py tests/test_v22_readout_wiring.py \
  tests/test_wave40_development_integrity.py tests/test_v21_acl.py tests/test_v21_acl_wiring.py
```

**E/I/C/R (0–5): 5/3/1/1 ⇒ 13** using 2E+2I−C−2R. Actual reproducible invalid deferred closure affects actual legacy readout learning allocation under admitted explicit calibration. Impact is not proven on default SLL/G3, but the one-condition fix is constrained by existing readiness contract and exact ordinary DCC parity.
