# Wave37 — memory owner identity, CA3 receipts and research-role reachability

Exact base `a18c5f03423eeaf1bc414ccc47d6cdca9fa34d0a`. CPU PyTorch 2.16; two OMP/MKL threads. No live G3, GPU, external push, checkpoint migration, native DHT basis change or experimental memory activation.

## Reproduced actual defects and narrow fixes

| Entry point | Baseline witness | Correction |
|---|---|---|
| `DualHippocampus.language_evidence` | One unique language row's legacy pointer was changed to a **different live DHT ID**; the three physical address codes were demonstrably different, but a recalled ID still gave target17 a ~0.9999998 vote. The existing stale/contested-owner checks did not cover this case. | For each otherwise eligible recalled owner, recompute its sampled EC/DG/CA3 codes and historical temporal code if explicitly present. Compare with the live bound-code receipt unbound through the existing role basis and with its explicit source address if available. Bound-only legacy receipts can be checked; the current context is never substituted for missing history. Abstain on mismatch or malformed owner; independent valid owner remains usable. No index mutation or automatic repair. |
| `Hippocampus.ca3_retrieve` | Legitimate inhibitory `cue_gain=-0.1` produced `cue_bias_rms=-0.1` and `attractor_share=1.1209`. | Preserve signed gain in the recurrence, report its RMS magnitude. Default nonnegative gain dynamics and receipts unchanged. |
| `Hippocampus.ca3_predict_next` | Injected legacy NaN sequence weight caused a NaN mean threshold and all-zero apparent prediction. | Reject nonfinite threshold before the binary comparison; no corrupted-drive result masquerades as valid zero. This does not claim waking rollback for a corrupt weight encountered later in the tick. |
| Experimental `ThetaGammaStoryBinder.learn_role/step` | NaN active-role input wrote nonfinite lexical weights; step lacked finite modulator/input/hint admission. | Preflight active role input/control and step input/control before changing device, clock, role state or writing weights. Native architecture does not call this experimental binder; WLC dynamics unchanged. |
| Experimental `NarrativeSelfModule.additive_prior` | NaN gain returned a nonfinite additive prior despite bounded-output contract. | Validate gain/time and retry only invalid arithmetic from finite huge gains with FP64, preserving ordinary output. No future-time retrieval policy change. |
| Experimental `ToroidalRelationAttractor` | NaN angle poisoned the activity matrix. Identical encoded anchors with two labels were decoded by insertion order even when logical state SHA matched. | Validate finite bump/drive before state mutation; when nearest-anchor distances tie exactly, return an explicit sorted ambiguous-label receipt instead of arbitrary identity. Unique-anchor behavior unchanged. |

## Address consistency is necessary, not sufficient for identity

The existing sparse modular binding mechanism has exact `unbind(bind(code,role),role)=code`. This allows read-only identity *consistency* checks; it does not invert the lossy EC/DG/CA3 sampling/quantization. Wave34–35 showed blind coordinates and same-address ambiguity. A matching address still cannot prove a particular semantic owner among true collisions. See Frady et al., [Variable Binding for Sparse Distributed Representations: Theory and Applications](https://arxiv.org/abs/2009.06734), and Frady et al., [Theory of the superposition principle for randomized connectionist representations](https://arxiv.org/abs/1707.01429). Neither binding invertibility nor high-dimensional capacity bounds establish the correctness of a low-dimensional address lookup on this organism.

Suggested future external transfer ledger (not an automatic schema/migration): bind exact source organism SHA, stable episode ID, observed physical trace/payload SHA, native role-basis SHA, address and chronology receipt independently. Use a digest to attest owner identity, not to measure similarity; use actual geometry/recall for retrieval. Existing snapshots without such receipts remain explicitly limited to address consistency, and unresolved true address aliases remain a scientific gate.

### Exact quantizer implementation and measurements

`vector_to_block_codes` groups sampled values by device and caches identical sampling-index arithmetic within a call. It uses precisely the old FP32 flatten, sample positions, Python `math.tanh` and rounding; no extra projection or role code. Old individual method remains available; custom overrides retain the original dispatch. Accelerator path transfers once per device; CPU retains individual list readback without stack overhead. No GPU measurements.

Old-function comparison (`git show a18c5f0`), same physical fixtures:

- 20 actual public Dual waking ticks, FP32 and CPU BF16 autocast: **all output and runtime state SHA equal**.
- 24 actual episode stores with present/absent historical contexts followed by valid five-owner token evidence and diagnostic: full state/receipt SHA equal.
- 512-row memory, five eligible recalled owners, 16 language-evidence calls, 12 alternating pairs: exact output and unchanged state SHA; median 11.230→18.181 ms, **0.62×**. Correct owner verification costs ~0.434 ms per evidence call in this CPU fixture. Safety cost, not claimed optimization of full recall.
- Actual 256 sampled addresses, 12 alternating code-list pairs: median 6.793→3.628 ms (**1.87×**) by local sampling-index reuse; exact ordered code lists. This is operation-level timing under concurrent CPU work, not end-to-end or GPU speedup.
- Experimental PhaseVSA 20 valid steps, NSM valid prior and TCC unique decode: exact state/output SHA against baseline.

Broad combined memory/training-credit/optional research regression suite: **351 passed, 1 skipped**. Includes new single-live-ID mismatch, bound-only legacy receipt, stale explicit address, historical context, independent malformed-owner isolation, low-/high-precision exact quantizer, CA3 guard, and optional memory guard tests. No claim beyond tested valid paths.

## Research-only PhaseVSA reachability finding (not enabled or patched dynamics)

The implemented winnerless-competition update is `u_i←clamp(u_i+Δt·u_i·(σ_i−Σ_j A_ij u_j),0,1)`. For any coordinate `u_i=0`, this finite update remains exactly zero by induction, regardless of a positive input or role hint. Construction/reset/boundary starts with only role0 nonzero. Thus all other role populations are unreachable from that initial support under the deterministic implemented update. This is an actual representational bottleneck in the standalone experimental module, not proof of failure in the current production language loop (which does not use this binder).

Actual CPU same-seed isolated-copy experiment, 60 repeated nonzero inputs, strong role4 hint, no learning/weight changes. Only initial non-winner floor varied on copies; original owner's SHA unchanged:

| Noninitial positive floor | Distinct reported roles (−1 = no winner) | Role4 hits | First role4 |
|---|---|---:|---:|
| 0 (existing) | −1,0 |0|—|
| 1e−6 | −1,0,1 |0|—|
| .001 | −1,0,1,2,3 |0|—|
| .01 | −1,0,1,2,3,4 |10|51|
| .05 | −1,0,1,2,3,4,5 |1|34|
| .1 | −1,0,1,2,3,4,5 |13|29|

Positive seeding breaks the exact zero-support invariant but does **not** solve role inference; target-role latency/hits are highly sensitive. Do not silently add an arbitrary floor, noise or forcing cue in production; preserve current unused research dynamics. A suitable future isolated candidate family is small input-dependent birth/source term or controlled perturbation at heteroclinic transitions, benchmarked against role-labelled native observations with no oracle role clamp, same role basis/organism seed, test confusion matrix/transition coverage, no-stimulus false activity, stable boundary reset and retention/free-generation before activation. Rabinovich et al., [Dynamical Encoding by Networks of Competing Neuron Groups: Winnerless Competition](https://doi.org/10.1103/PhysRevLett.87.068102) studies trajectories near heteroclinic saddle connections; mathematical existence does not guarantee departure from the exact invariant coordinate planes of this numerical implementation. This is a new bounded research direction, not a restored language claim.
