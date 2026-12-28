# Native Mesh temporal contraction: shared-suffix isolation (seed 71)

**Decision:** qualify the detached diagnostic; do not activate or change a runtime rule. The observed physical population loses its prefix distinction very quickly under a shared suffix, but the Mesh credit traces and Coincidence SLL history do **not** vanish on the same clock. A larger recurrent retention is not yet a justified fix. No learned-language claim, no GPU or hardware work.

## Exact scope and source

- Runtime parent `4aa429014f4a06ddc96b5140081389e98d477b6b`, runtime-source SHA-256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. No tracked source edits. Linux, Torch 2.16.0+cpu, one thread, all fresh public BPE assets checked by SHA. Public code paths only, no master/private checkpoint.
- Fresh stock Flat 4×256, true integrated physical driver `IntegratedOrganism.present`, default `CoincidenceLanguageLoop`. Directly encode single native BPE token vectors through `get_vec64` and the existing `_transmit_temporal_vector`; 8 fixed token-vector presentations: green/yellow/orange/purple twice (IDs 4077/7872/10912/14032). Four observed physical ticks each, exactly ticks 1–32, all awake. No training, no full dialogue/CA3 route or free-generation experiment: this is an actual sensory-vector native owner/receiver experiment.
- 50,257 actual native BPE registered columns, initial token-VSA projector (not acquired/fit W), fixed encoder/axis/W and topology throughout. Score each actual real window with the original native SLL predictor. Independently check full raw scores equal native decoder-input times W exactly. No output mask, target label, alternative decoder or timing claim. All raw score rows are full-vocabulary; any eventless comparisons abstain on rank rather than claiming accuracy.
- Real observed native source tape retains source raster, routes, direct afferents, prediction error, physical time, chemistry phase/local/global/reference, owner support and raw winner/final source. 12/32 ticks have raw source and fresh final zonal events, 19/32 recurrent-only, one initial silent tick. Actual eight native SLL windows are all eventful, which does not make all ticks fresh. Final-source counts across ticks: 2,522 fresh / 5,413 recurrent / 257 silent (8,192 destination samples).
- Three detached actual native Mesh replay arms from the same before-image: (a) stock exact original tape; (b) **reverse the first 16 captured complete frame bundles** and retime only their tick field and chemistry tick to observed slots, then consume the same original 16-tick suffix; (c) keep stock prefix, explicitly set only population_state to zero once at the suffix boundary (eligibility retained, no fake silent gap), then use the same suffix. Reverse is a receiver-level counterfactual, **not** an observed reversed upstream Cortex trajectory or pure source-only intervention: complete prefix bundles move together, so prefix chemistry moves with them. Preserve exact payload multiset; no fabricated external samples, no omitted ticks. On the shared suffix all original input payloads/route/chemistry/phase/time and actual qualified zonal winner vector are identical across each pair.
- The stock replay matches every observed native frame's activity, raw winner, final source, NE gain and optional eligibility tensor byte-for-byte; eight native SLL feature/read/score windows and full final exported Mesh/SLL dynamic state byte-identical to the actual producer. Three detached native Mesh and SLL restores to exact initial digest; producing SLL post-capture state restored, producer Mesh unchanged, replay global RNG unchanged. No claim of whole Flat restore; producer is a disposable fresh instance, never reused for subsequent learning. Alternative replay state is never installed into the real owner.

## Conditional bound: fixed shared-input causality

See pinned [native Mesh integrator](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/moe_cortex.py#L2269-L2319) and [native SLL final-source gating](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/spiking_language.py#L415-L486). Define M_{ij} as the sum of all actual recurrent connection weights from i to j (count duplicate slots); T=.85 I + .15 M; rho_t = clamp(base_retention*(.75+.5*ACh),.35,.92). For row-vector population x, given identical already-qualified zonal proposal z_t and fixed nonnegative map:

```
x(t+1) = clip_[0,2]( max(z_t, rho_t * x(t) T) )
||x' - y'||_1 <= rho_t * max_i sum_j(T_ij) * ||x-y||_1
||x' - y'||_inf <= rho_t * max_j sum_i(T_ij) * ||x-y||_inf
```

Coordinatewise max with **the same** z and clipping are 1-Lipschitz. Triangle inequality gives the induced row-vector norm bounds. Unit outgoing row sums imply L1 coefficient rho_t for this nonnegative map; they do **not** imply normalized incoming columns or L∞ contraction in another topology (explicit counterexample test). Different route/chemistry/learned weight or topology, hidden eligibility-dependent learning and variable SLL history invalidate any whole-organism contraction inference. Absence of a fresh event is a separate observation, not evidence of no information. Bounds are real-arithmetic, not bit-exact FP32 identities.

On the observed same-input suffix, compare actual FP32 receiver outputs against a detached FP64 reference with identical already-qualified zonal proposal and actual represented map, then add the separately measured per-step residual of each arm to its bound. This explicitly permits rounding, rather than silently accepting a relative tolerance. All **32 paired native suffix-tick inequalities** (both L1 and L∞) passed. Largest summed L1 rounding budget 1.3293632e-5; L∞ 2.1747041e-7. Actual initialized outgoing maximum =1; incoming maximum =3.5. Observed L1 coefficients .703276–.706339, L∞ .967005–.971216. These are native snapshot parameters and this input, not an always-contractive theorem for every trained map.

## Physical difference and credit traces

Raw population L1 difference relative to stock at actual same-input suffix ticks (the pre-suffix value in reset is measured after the explicit state intervention):

| Tick | Reversed-prefix | Zero-boundary |
| --- | ---: | ---: |
| prefix boundary, before suffix | 66.59856139 | 160.97679436 |
| 17 | 38.56267712 | 61.49030501 |
| 18 | 25.87207600 | 43.25726057 |
| 19 | 17.64633983 | 30.43950129 |
| 20 | .15099024 | .19268607 |
| 24 | .0000593960 | .0001221895 |
| 28 | 4.0233e-7 | 9.6858e-7 |
| 30–32 | 0 exact bytes | 0 exact bytes |

Reverse drops below half initial at tick 18 (2 suffix ticks) and 1% at tick 20 (4 ticks); reset half at tick 17, 1% at tick 20. Both first reach exact raw population equality at 30 (14 actual suffix ticks). At suffix tick 32, however, zonal/recurrent eligibility L1 differences remain 39.0641/6.1461 for reverse, 7.6491/11.0711 for reset. The final exported Mesh states are distinct; equality of population is not equality of pending credit/learning state. No biological timescale extrapolation or durable retention claim from these 32 ticks.

## SLL: history vs current gated Mesh

Two kinds of read, both using identical original full vocabulary W. **Longitudinal:** native SLL replay with each arm's own earlier observed history, same initial state. **Shared-history diagnostic:** for each suffix window, restore exactly the same actual pre-window native SLL dynamic state from stock, then score the two different Mesh outputs. This is detached causal isolation, no proposal to feed stored history into live inference. Compare full raw linear scores and the exact native features, not an external similarity model.

| Suffix window (ticks) | Reverse longitudinal scores L2 | Reverse shared-history scores L2 | Reset longitudinal scores L2 | Reset shared-history scores L2 |
| --- | ---: | ---: | ---: | ---: |
| 17–20 | 13.220716 | .022186 | .080404 | .080404 |
| 21–24 | 11.827184 | 0 exact | .073772 | 0 exact |
| 25–28 | 5.578531 | 0 exact | .051526 | 0 exact |
| 29–32 | 5.636751 | 0 exact | .032829 | 0 exact |

All 4/4 suffix windows each arm have real final zonal-event support somewhere in the window, but 10/16 suffix ticks of stock are recurrence-only and gated to zero in the SLL population-feature path, with no invented direct source. On reverse, 2/4 longitudinal initialized top-1 IDs differ and 0/4 with shared history; on reset, 0/4 top-1 IDs differ either way. These are untrained full raw scores, **not language correctness**. In shared-history windows 21–24 and 25–28 the feature vectors still differ slightly (e.g. reverse L2 .00106246 and 1.5279e-7), but full raw scores already equal. The stock [token projector initializer](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cognition/language/role_vsa.py#L242-L261) places initialized weight only in the binding block 128:384 and zeros other coordinates: observed residual feature differences in population/rate are invisible to this **untrained** W. A trained W may use those dimensions. On the final window, equal shared-history raw features, yet distinct longitudinal history/binding and raw scores, provide an actual causal separation between Mesh population dynamics and continuing SLL history.

**Interpretation:** in this fixed initialized native receiver, common input can quickly extinguish population distinctions; old information can remain in credit traces and SLL history. Do not equate prompt/order collapse with a globally insufficient recurrent retention constant. The same source tape can produce different transient Mesh/SLL state depending on prior order/boundary; the live sensory/CA3 pathways are not tested by this receiver-only experiment. Next prospective quality gate: independently acquired true A/B role/lexical responses and real eventful STOP, then repeat the exact diagnostic with trained immutable W and separate read history; test actual learning eligibility and no-event cases, not residual scores alone. No default parameter or implementation change justified.

## Reproduce

From repository checkout at the pinned runtime source (the shared research branch adds detached files only), public GPT-2 assets under `<assets>/data/gpt2/`, SHA checked in script. No package or source installation from third parties. Use one CPU thread in a fresh disposable process; on the user's Windows follow AGENTS resource limits. Exact pin is explicitly checked by probe: the recorded test used the actual pin and loaded the unchanged script in memory; for rerun keep the research scripts outside the clean tracked pin checkout or invoke their absolute path from the clean pinned checkout. Do not alter the pin.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=$PWD python /path/to/mesh_temporal_probe.py --assets /path/to/public-assets --seed 71 > receipts.json
# separate small unit/control tests, no full owner initialization:
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:/path/to/research python /path/to/test_mesh_temporal_probe.py
```

Eight standalone CPU unit/control tests passed (actual tiny native map/duplicate slots and clock refusal, analytical positive-map inequalities, counterexample incoming gain >1, nonfinite/negative refusal, whole-bundle retime, actual native receiver recurrence-only state). All 32 actual integrated physical ticks and eight native read windows observed; zero partial rows. Full native tests/GPU or training efficacy not run. `receipts.json` retains unaggregated native capture hashes/counts, all per-tick shared-suffix deltas and rounding budgets, raw scores/read hashes and end/restore identities. 
