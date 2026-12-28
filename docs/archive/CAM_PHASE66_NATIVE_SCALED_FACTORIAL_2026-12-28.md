# CAM LXVI: native earlier-only spike credit correctness fix and scaled 4×256 factorial
**Native correctness defect reproduced and repaired on research branch; larger public CPU fixture validation, no G3 or general language claim.**

## Actual bug, not bypass of evidence check

A larger native coincidence-v1 pilot exposed `ValueError: episode credit disagrees with captured physical spikes` during ordinary terminal episode storage after representation gating. Existing native MoE deliberately clears dormant column `_last_s` each physical tick to prevent replay as current local recurrent input, but `record_credit` compared an earlier-only zone's **last active** captured frame to this current dormant zero buffer. Zero-spike prior fixtures could not reveal the mismatch.

Independent real two-tick native reproduction: explicit valid routes [0,1] then [1,2], zone0 real strong FF input and native nonstochastic spiking, 32 observed spikes when zone0 was active at tick1, zero current dormant spikes at tick2. No fabricated frame, no fake clock. Old runtime rejected. The fix uses the native MoE's existing independent last-active spike cache `_last_col_spikes[cid]` and exact `column_last_active_tick[cid]` to authenticate the earlier actual physical frame, separately checks the current dormant live buffer against the actual **final inactive zero frame**, and stores the authenticated last-active spikes as the episode trace. It does not keep dormant spikes as current recurrent input, skip an evidence check, or change final-active or legacy no-frame paths. The actual reproduction now accepts and stores nonzero zone0 trace with current dormant zero preserved.

Five actual negative controls mutate earlier active cache, current dormant buffer, earlier captured frame, last-active clock, or final inactive frame: each independently rejects before state/episode mutation. Six new actual regression cases + one scaled geometry preflight + twelve existing credit-owner tests = 19 focused passed. The same contradictory source pattern is visible at current main pin [integrated.py lines 2711–2716](https://github.com/GitMaxer/lane1beta/blob/5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f/ziwago/organism/integrated.py#L2711-L2716) and [moe_cortex.py lines 3432–3435](https://github.com/GitMaxer/lane1beta/blob/5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f/ziwago/cortex/moe_cortex.py#L3432-L3435). The exact current-main pin was then fetched read-only and reproduced independently in an untouched detached source tree: 32 earlier active spikes, zero dormant current spikes, and the same rejection. A disposable copy received only the minimal spike fix plus the regression tests; actual native reproduction accepted and 18 focused tests passed (including the five tamper cases). The [portable minimal patch](CAM_PHASE66_MAIN_PIN_MINIMAL_SPIKE_FIX.patch) SHA-256 cf40bcd1453d4972d3d83709aa4dcdc98c2c3f736c1785a9d65c007895b098f1 is supplied for review; main itself has not been modified.

## Larger actual native fixture and factorial

Fresh449/457/461 at actual 4 columns ×256 neurons (1,024 total, top-k2), actual chemistry/SON/Life at clock0, native permitted coincidence-v1 online credit, synthetic public paired language inventory. Common actual old training192 ticks across fixtures; 712 matched true new-wave training ticks across four arms; 3,142 actual post-training evaluation ticks. Factorize actual existing native `representation_updates_enabled` (temporal and Mesh vector encoders) and `mesh_synapse_updates_enabled` (direct supervised zonal/recurrent Mesh credit). Disabled encoders and disabled Mesh weights respectively have exact unchanged hashes and zero norms, verified independently; native other physiological dynamics, dendritic/STDP mechanisms, hippocampal owner and projector learning are not frozen. Router showed zero changes in all observed arms, not evidence that all cortical weights are frozen.

| Actual fresh native result | Native | Representation off | Mesh credit off | Both off |
|---|---:|---:|---:|---:|
|Old conditional correct /72|24|29|24|29|
|Old eventful /72|54|71|54|71|
|New conditional correct /30|13|17|13|17|
|New eventful /30|22|30|22|30|
|Fresh conditional correct /66|24|30|24|30|
|Fresh eventful /66|49|66|49|66|
|Free old/new/fresh correct|2/2/2|3/3/3|2/2/2|3/3/3|

Common old conditional baseline40/72 before actual new-wave training. Representation freeze improves unconditional retention/observed conditional counts on seed449 only; seeds457/461 are unchanged. Important: eventful-only conditional fractions **decline** with freeze (old24/54→29/71, new13/22→17/30, fresh24/49→30/66), so improved unconditional counts reflect greater event availability rather than proven higher discrimination on available events. No both-correct pairs in any arm; free outputs remain weak, no architecture-wide language competence claim. Mesh supervised plasticity off has exactly zero zonal/recurrent weight change and same observed counts as corresponding representation control. This motivates a later bounded representation-update trust study, not automatic freeze or disable-and-release.

Independent audit verifies all actual matched preparation and physical frame schedules, identical common start hashes, disabled component exact state, actual native language counts and larger fixture geometry. Source SHA efbab8844fe9fd339173df2936863a62647448a2d1582c6e48959e8e8ecaec73; [raw gzip JSON](cam_phase66_native_scaled_factorial_2026-12-28.json.gz) SHA 17f85768e459736e65b110152f525def6dcae898e2049a9e31bbd7bdfae28748; [independent audit](cam_phase66_native_scaled_factorial_audit_2026-12-28.json) SHA 5f8e362c246b090baa8a29e8effe8bd2943b016f78d310f73bc7b6cfca371a5e. Actual regression tests in `tests/test_cam_last_active_spikes.py`.

## Research context
[BrainTrace linear-memory online SNN learning](https://www.nature.com/articles/s41467-026-68453-w), [Intrinsic stabilization of synaptic plasticity](https://www.nature.com/articles/s41467-026-70920-3), [plasticity of growing and elastic neural networks](https://arxiv.org/abs/2608.01475). These motivate separating plasticity mechanisms and verifying actual state; the present factorial and bug fix are native implementation evidence, not reproductions of external models.

## Local regression gates

CPU contract + CAM: 3,397 passed, 8 skipped, 15 subtests passed (382.37 seconds); NightLab/native generation: 1,007 passed (81.76 seconds). Separate test selections, not additive. Detached current-main minimal patch: 18 passed (3.23 seconds).

G3_tested=false; release_permitted=false.
