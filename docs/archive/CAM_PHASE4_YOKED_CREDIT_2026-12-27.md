# CAM Phase IV — exposure-matched native recovery credit and EOS

**Status: synthetic native scientific diagnostic, not G3 acceptance, not deployment.** Parent: `edacab1` (Phase III). Phase III found that plastic recovery doubled update coverage but worsened free generation; it had also consumed 18 extra physical training ticks across three seeds. This study tests a matched cadence and selective **training-only** credit, rather than adding an inference EOS bias.

## Implementation and causal design

- `cam_yoked_training.py` scopes a frozen `ExposurePlan` to one explicitly disposable exact receiver and source. The actual native training waveform, curriculum (including sources, response IDs, reward, split, boundary flags), module scope, wave number and query protocol are bound by a typed manifest digest. The fixture constructs the plan from complete training-only pilot rows and applies at the original native physical presentation. Its window count/placement is fixed before matched arms are run; all actual chronological frame IDs must match. The supplied plan cannot be stacked with adaptive recovery, and a mismatch or incomplete credit receipt rejects the run. No persistent switch is serialized. The scope restores its context and discards only its failed attempt's outstanding credit, so the disposable caller can restore the full before-image.
- The new native `Flat` hooks have **no effect outside this research scope**. Inside it, fixed recovery uses actual `life.present` with the original physical onset (only first window), original cortical plasticity, physiology, memory, full-vocabulary decoder, and current single-use SLL forward. A hold operation calls the valid native `learn` with gain zero only when the first window lacked any fresh final zonal winner and extra windows provided one. The SLL still consumes its real forward receipt; projector, mesh vector encoder and temporal encoder digests are verified unchanged on held credit. No fake logits, target replacement, inference gate or artificial success. All ordinary-event supervised credit keeps its native gain. Downstream loss-dependent replay/hippocampal records can change as a consequence of withholding target credit; no claim that those are independently fixed.
- `cam_eos_opportunities.py` scores the actually reached native free prefix against all declared accepted alternatives **after** generation. An exact possible stop and possible continue at the same prefix is ambiguous. Divergence, silence and ambiguity are not EOS-margin observations. For an eventful legal stop or continue, margin `m = logit(EOS) − max(logit(non-EOS))` uses the full genuine registered vocabulary. A positive margin helps a true stop; it harms a genuine continuation. Report both the unconditional case outcome and conditional denominators. A correct content sequence cut by budget is not learned-EOS completion.
- `cam_native_phase4.py` compares ordinary/no-recovery baseline, adaptive pilot, then the four fixed-schedule credit arms below; each uses the same complete initial tiny runtime and RNG. Posttraining evaluations use the ordinary new-utterance release, both without recovery and with a preregistered one-window cap. Each is a separate read-only native rollout. No label informs a free decision. Exact posttraining and initial state restores are verified. No G3/master checkpoint or Connectome archive was used.

Let `e0` denote an observed fresh final zonal event in the first physical window and `e+` a fresh event in a later one. Direct-recovery indicator `d = (not e0) and e+`. The experimental **supervised SLL gain** is `g_eff = g × (1 − d × hold(class))`, where `hold` is either never, both classes, EOS only, or content only. Class is the already-declared training target's EOS/content identity, not an inference-time mask. The conditional effects compare equal schedule arms, e.g. recovered EOS credit at retained content credit = `active − hold_eos`. Interaction = `active − hold_eos − hold_content + sham`. Raw paired contrast rows are reported without choosing a winner using reserve data. The ordinary baseline vs sham contrasts added physical exposure **plus all its other native consequences**, not only elapsed time, and not a clean isolation of a single biochemical state.

## Measured traces

Seeds 17, 31, 53; each starts with 2×128 tiny native Flat and three synthetic training pairs, eight target positions including EOS. Four reserve prompt strings from three semantic families per seed (same families repeated across seeds, not 12 independent families). Six training arms × two posttraining inference policies × four cases × three seeds = **144 native free rollouts**. Totals: 486 measured training ticks, 812 measured free ticks. Source SHA256 `872164e36382b85469f76ac74b14c9ce5c5c90af547588ac3446d39e2303c6de`.

### Exact matched exposure is real, not a count approximation

The pilot all three seeds produced the same eight-window plan: `[2+2, 2, 2+2, 2, 2, 2, 2, 2+2]` ticks (zero-based target indices 0, 2, 7 receive extra windows). Across each seed, all fixed arms and the pilot exactly matched **every native training frame ID by target**, as well as total physical clock. The adaptive pilot and fixed active arms also matched the SHA-256 of **all** source spikes, raw/final mesh winners and mesh activity tensors at every target. There were no matched-arm extra windows applied to first-window-eventful targets. The first observed active–sham source-tensor divergence was at index 1 in every seed, after the first held credit at index 0. Equal cadence does not assert equal later physiology or exact source tensors. Aggregate spike counts alone concealed this divergence.

| Training arm | Updates / 24 | Eventless targets | Held direct credit | Ordinary first-window updates | Train physical ticks |
|---|---:|---:|---:|---:|---:|
| Ordinary baseline | 12 | 12 | 0 | 12 | 66 |
| Adaptive pilot | 24 | 0 | 0 | 15 | 84 |
| Yoked active (EOS+content) | 24 | 0 | 0 | 15 | 84 |
| Yoked sham (hold both) | 15 | 0 | 9 | 15 | 84 |
| Yoked hold EOS only | 21 | 0 | 3 | 15 | 84 |
| Yoked hold content only | 18 | 0 | 6 | 15 | 84 |

All matched arms had nine direct recovered exposures; three were EOS and six content. Holding nine target credits did **not** make their physical presentations eventless. Each held update was observed as zero effective gain, no loss, no update count delta and unchanged three named decoder/encoder tensors. The first-window ordinary credit rule remains identical in all four matched arms.

### Native free outcome (all 12 exposures per cell)

| Train arm | Standard inference: silence / premature EOS / correct+EOS | Release + cap 1: silence / premature EOS / correct+EOS | Eventful legal onset EOS margin, release+cap 1 | Legal-stop EOS wins / scored opportunities, release+cap 1 |
|---|---:|---:|---:|---:|
| Ordinary baseline | 0 / 0 / 0 | 0 / 0 / 0 | −0.62334 | 0/6 |
| Pilot | 8 / 4 / 0 | 0 / 12 / 0 | +0.49930 | 0/0 (unavailable) |
| Yoked active | 8 / 4 / 0 | 0 / 12 / 0 | +0.49930 | 0/0 (unavailable) |
| Yoked sham | 8 / 3 / 1 | 0 / 10 / 2 | +0.14476 | 2/2 |
| Yoked hold EOS | 8 / 3 / 1 | 0 / 10 / 2 | +0.12168 | 2/2 |
| Yoked hold content | 8 / 4 / 0 | 0 / 12 / 0 | +0.52214 | 0/0 (unavailable) |

The remaining 12/12 baseline free outputs ran to the token budget after divergence, not successful responses. Standard inference retained eight silent onsets in **every** matched exposure arm, including the sham. Those had no cortical spikes; holding only target credit is insufficient to fix posttraining onset. Release+cap 1 restored 12/12 onsets in every arm, making the competing termination decision observable. EOS at the legal continuation (empty content) won 12/12 with all recovered EOS credit, both when content credit was retained and when held. Holding only the three directly recovered EOS lessons reduced mean onset EOS margin from +0.49930 to +0.12168 and lowered premature EOS from 12 to 10. Standard free: 1/12 exact completion; with one recovery window at inference: 2/12 (versus 0/12 in active and baseline). On the two actually reached legal-stop prefixes under hold-EOS plus recovery, mean EOS margin was +0.12700 and EOS won both; active had zero such opportunities. Baseline had six legal-stop opportunities, mean −0.45309 and zero EOS wins. These conditional means have different opportunity sets and are not directly causal paired effects; the onset margin comparisons under eventful release+cap 1 are paired across the same 12 prompts. The correct answers were the literal native `predictions` for reserve-apical (seed 53 standard; seeds 17 and 53 recovery). This is one repeated toy family, not broad language quality or retention.

### Physiological explanation to test, not yet established causality

The posttraining measured refractory fraction of cortical pyramidal cells was 0 on all three ordinary baseline fixtures and approximately 0.750, 0.746, 0.406 on matched-exposure arms. Mean somatic voltage was around −57.7 mV baseline versus −66.9 mV matched. Both active and sham show this changed physiological state and eight silent onsets despite release of fast ALIF adaptation. The exposure can also change intrinsic gain, local plasticity, chemistry and memory. This motivates a next **clamped exposure/state intervention** or native bounded quiet-time study (with real elapsed clock, no target and no learning) to test whether settling refractory/membrane state restores onset; do not arbitrarily reset live physiology. After onset, selective recovered EOS credit is a measurable training candidate but still premature in 10/12. Do not deploy it.

## Artifacts and reproduction

- Full receipts: [`cam_phase4_yoked_credit_2026-12-27.json`](cam_phase4_yoked_credit_2026-12-27.json), `fixtures[].arms.*.training_rows`, `.posttraining_physiology`, `.free.rows`, `.recovery_free.rows`, `.credit_factorial`. Counts are actual observed case-seed exposures; silence and absence are retained. The receipt includes independent raw per-case outputs and score denominators.
- Cross-checkout no-scope default native training parity (parent `edacab1` vs Phase IV): [`cam_phase4_default_training_parity_2026-12-27.json`](cam_phase4_default_training_parity_2026-12-27.json). Across seeds 17, 31, 53, exact initial runtime, full cortex component, full SLL component, RNG digest, physical clock, spiking metrics and strict native free rollout receipt all match. Complete posttraining raw runtime hashes differ across process runs; no full cross-process runtime equality claim. Each checkout restored its own raw posttraining hash exactly after evaluation (3/3 each). Default production behavior was not switched.

```sh
python -m tools.probes.cam_native_phase4 --seeds 17 31 53 --out phase4.json
python -m pytest -q tests/test_cam_yoked_training.py tests/test_cam_delivery.py tests/test_nightlab_07_generation_receipts.py
# Run from each exact source checkout; copy the same parity probe into the parent checkout:
python -m tools.probes.cam_training_default_parity > phase4-default.json
```

This is a research-only mechanism on an explicitly disposable native receiver with an exact owner and frozen training schedule. It does not authorize applying a plan to a live/private G3 receiver or changing master weights. No G3 test or retention acceptance was performed.

Validation on the cloud CPU: 15 new Phase IV tests (188 CAM tests total), selected CPU contract gate plus all CAM tests **3075 passed, 8 skipped, 15 subtests passed**. Separate Night Lab/native generation seam gate **1007 passed** (not additive as unique test count). Python source compilation and exact source-receipt binding passed. GitHub CI includes a bounded one-seed Phase IV fixture and publishes its raw receipts.
