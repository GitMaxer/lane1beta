# Block III — structured neural memory and interference control (v0.3)

**Lab-only, no protected job authorization.** No production, checkpoint, dependency or marker writes. No change to native membrane, recurrent Mesh or learner. All new forward views use the same SLL W, width 516. These are prospective readout states, not proof of autonomous memory/semantics. Old development datasets already inspected; do not promote results to fresh confirmation.

## 1. Contractive memory in native Mesh

Use the actual pinned `reference/pinned/ziwago/cortex/moe_cortex.py` integrate method, lines 1691–1732. Let `q[k,j]` be chemically qualified sparse zonal input, `a=max_k q[k]`, `R` a nonnegative row-stochastic recurrent matrix, `alpha=.15` and `rho` the chemistry retention. With row vector convention:

    h' = clip(max(a, rho*((1-alpha)*h + alpha*h@R)),0,2)

For fixed shared q, R and rho, elementwise max against a and clipping are 1-Lipschitz. For signed row-vector differences d, `||d@R||_1 <= sum_i |d_i| sum_j R_ij = ||d||_1`. Therefore `||h'-g'||_1 <= rho ||h-g||_1`; over k steps the bound is the product of rho. Float32 row-normalization has rounding error; theorem assumes exact row sums. With rho=.70, 4/16/32 ticks retain at most .2401/.0033233/.00001104 of initial L1 separation. This is NOT a theorem about full organism, feedback, distinct chemistry or different input. Increasing alpha alone cannot remove this bound. A nonzero tiny normalized vector does not imply useful memory. Retention and readable information must be measured independently.

## 2. Innovation J — zonally separated qualified memory

Preserve each zone's actual sparse projection BEFORE Max competition, including chemically permitted losing proposals. Compute q exactly from actual binary spikes, live sparse targets, weights, zone gate, ATP/adenosine, NE and release (same formula as source). No token/label or extra logits. `proposal_from_frame` reconstructs and checks pre-recurrent winner and final selected source; missing telemetry fails closed. It does NOT reinterpret a losing proposal as a fresh event. Every nonzero decoder vector requires an actual fresh selected source somewhere in current span.

For two zones, two time scales, four N-dimensional banks:

    m[k,b,t] = rho[b] m[k,b,t-1] + (1-rho[b]) q[k,t]
    rho = (.70,.95)

The state is bounded coordinatewise by the largest preceding q. With common suffix, the difference per bank decays exactly as rho^k; no overwrite by another zone. Compare to same-sized fused mean and max banks with the same two time scales repeated, as well as fused four distinct time scales .70/.85/.95/.98. This separates effects of zone identity and time scale. No new recurrent pathways in physiology; a candidate memory view after actual Mesh.

Implementation: `structured_memory.py`: sparse q reconstruction (NumPy reference, O(Z*N*K)), `traces`, `ProposalMemory`. All 4 banks are packed into the existing 4x128 + 4 width of the SLL, no parallel head. Restricted to batch 1, two zones, N<=128. State only is 4N floats; graph copies and intermediate reconstruction are additional costs. Do not promise speedup. Memory is independent of native Mesh eligibility and cannot be passed into SLL.learn. Current integration adapter creates state at each new prompt, consumes each current physical span exactly once, reports version/sequence/tail tick, rejects gap/duplicate/onset mismatch. Snapshot/restore unit-tested; actual beam transaction not wired. No cross-sequence leakage or persistent production memory.

## 3. Innovation K — novelty-controlled write

Separate stored activity from the decision to overwrite it. For each zone define a target-free bounded relative input-change gate:

    g = ||q_t-q_(t-1)||_1 / max(||q_t+q_(t-1)||_1,eps)
    g = 0 if q_t is zero
    m_t = rho*(1-g)*m_(t-1) + g*q_t
    rho = (.70,.98)

q nonnegative => g in [0,1]. Coefficients sum <=1. Constant repeated input gives g=0 after first change: memory decays at rho but is not repeatedly overwritten. This is not a permanent memory or proof of forgetting immunity. A variable common input or high noise can cause unintended writes; different previous q yields different g for the first common tick. Slow bank half-life about 34.3 physical ticks. Extra 2N floats for previous q (6N total, not equal storage to J); no claims of equal cost vs J. This mechanism records real qualified events, not labels; zero input still leaks state. Compare no-change/variable common suffix controls and eventually repeated real BPE prefixes. `zone_change` is off by default. Need later compare matched retention and change gate ablation with identical rho=(.70,.98) before attributing gain exclusively to novelty.

## 4. Innovation L — across-token spike memory

`SpikeMemory`: preserve zone identity via flat actual raw zonal binary raster. Per-cell fast and slow causal exponential traces with rho=.70/.95; current count, fast, slow, fast-minus-slow form 4 banks padded to 128; `memory_only` exposes fast, slow, prior slow and delta. Reset control computes same map but resets traces per token. All emit exactly zero if current span has no fresh zonal final source; still evolve state on actual silent ticks. Physical chronology, sequence ownership, representation version, branch snapshots are explicit. No arbitrary memory recall or old eligibility. For 2x32 or 2x64, state 2P floats (P total zonal cells), plus current-span workspace. Not a replacement for raw counts; note negative results below.

## 5. Real archive study A — composition and common suffix

Source `SPEECH-019R_evidence.zip`. Reconstructed all 384 Max train/heldout/reserved trajectories (2 seeds x 192, 4 ticks each) from actual sparse Z/R, gates and input raster. Max absolute native activity reconstruction errors 3.29198e-8 and 2.93691e-8. For each context, all four labels have identical final qualified probe (asserted). Append 0/4/16/32 synthetic physical-Mesh steps with common q. Two counterfactuals: repeat exact final q; repeat same q with fixed shared amplitude sequence [1,.5,1.5,0,1,.8,1.2,0]. These are NOT new physiological ticks, no event or token commits, no natural text. No external model. Each representation uses its own ridge diagnostic head with fixed lambda=.1, trained only on original TRAIN contexts for frozen-head tests, or same-delay TRAIN for refit. Features unit-normalized flattened state (native raw h, not SLL E/T; baseline therefore not exact previous S019R head). Heldout/reserved aggregate denominator 256; refit reports accessible information, fixed head reports transfer. No hyperparameter search on eval.

Constant common suffix, refitted heads:

| Delay | Native | Fused Max | Fused mean matched | Separated | Novelty write |
|---:|---:|---:|---:|---:|---:|
| 0 | 114 | 83 | 100 | 167 | 95 |
| 4 | 88 | 74 | 82 | 98 | 95 |
| 16 | 64 | 74 | 70 | 64 | 95 |
| 32 | 64 | 69 | 68 | 64 | 95 |

At delay 0 J vs matched mean: seed 20263100 heldout/reserved 44/43 vs 27/28, seed 20263101 42/38 vs 24/21. Equal 4N state and identical rho; evidence zone identity helps *this* synthetic short composition task. Native 114/256 is a new raw h diagnostic, not old 112/256 SLL comparison. Separate head fit at each delay is NOT durable recall with unchanged weights. Under constant suffix all non-novelty frozen heads reach exactly 64/256 by delay4 (chance 25%); novelty fixed head 93/90/90 at delays4/16/32. Under varied suffix novelty refit/fixed at delay32=96/77 (fixed seed 20263100 12+17; seed 20263101 24+24). It preserves more than native in aggregate but is not robust, may underperform chance in some slice, has extra state and higher rho. No selected production candidate. Need compare rho-matched gate/no-gate and real sequence controls before action. Raw state separation and actual logits must both be reported.

## 6. Real archive study B — language token spans

Source `SPEECH-025_evidence.zip`: all 480 actual teacher-forced token positions, 2634 actual ticks, six configurations. Compare same physical data, unchanged dynamics, one train-only ridge per map, grouped train CV selects shared lambda from (.1,.01,.001) for each map independently. No fit or choice using evaluation labels. Already-seen development splits aggregate 192 heldout+reserved positions, eventless counted wrong. Results:

| map | correct/192 | subject/verb (correct counts) | mean eventful NLL |
|---|---:|---:|---:|
| span | 64 | 17/13 | 1.6881 |
| history | 53 | 15/10 | 1.8897 |
| count | 70 | 18/14 | 1.6444 |
| memory_reset | 62 | 11/9 | 1.7200 |
| memory_continuous | 53 | 12/13 | 1.7068 |
| memory_only | 55 | 12/12 | 1.6962 |

Current count is strongest of these archive variants. Persistent traces do not improve language generalization here; they may retain nuisance and interfere with current content. Do not make them default. In particular S025 had exactly one selected tick on 445 eventful spans. Investigate with evidence clock multiple events in new language families, use count as a serious baseline. Real qualified proposals are not archived with actual Z weights in S025, so J/K are not evaluated on that language archive. Do not substitute invented weights. Actual runtime must capture live weights/proposals and source parity.

## 7. Decision protocol for future combined session

- Prefer Block I information acquisition and actual input order first; simple count baseline mandatory. Use fresh text families and genuine BPE. Use actual full token span, no artificial spikes, no position-dependent vocab mask.
- When useful, enable only one memory mode at a time through `core._innovation_memory_modes`; same frozen physical route for paired teacher traces, independently fit heads only on TRAIN. Include same-sized mean control and count. Capture memory state/gains or reconstruct from full trace and pinned Z. Measure raw mass, selectivity, first token, full free outputs, EOS, fresh support, tick cost and observed RAM.
- For a memory experiment, require common-prefix/physical parity and test different true continuation types; split by text family; evaluate retained earlier content under distractors, not just immediate class fit. Include old/fresh gate and reset controls. No unapproved learning, no full checkpoint. Physical rollout may diverge after different chosen token, that is expected.
- Only after a genuinely better representation consider Block II W-only bridge, with versioned observations and anchor/margin retention. Never feed these altered features or old frames to native SLL.learn. Later integrate explicit credit/eligibility if warranted.
- Actual Torch/Windows route not executed here, branch snapshots in existing Flat beam not integrated; guard before model use. No new slot authorized by staging.

## 8. Reproduction

    python -B lab/test_memory.py
    python -B lab/audit_mesh_memory.py <SPEECH-019R_evidence.zip> review/recomputed_memory.json
    python -B lab/audit_mesh_memory.py <SPEECH-019R_evidence.zip> review/recomputed_varied.json --varied
    python -B lab/audit_sequence_memory.py <SPEECH-025_evidence.zip> review/recomputed_sequence_memory.json

Results in review/mesh_memory_audit.json, mesh_memory_varied.json, sequence_memory_audit.json. All use bounded NumPy only. Set one BLAS thread. Audit scripts explicitly set env before importing NumPy; direct test commands should set thread count before launch. New tests 10/10, previous 25/25. No wall-time performance claim.
