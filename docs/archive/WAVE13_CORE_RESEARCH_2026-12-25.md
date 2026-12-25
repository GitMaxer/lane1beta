# Wave 13 — exact capture, EOS rank, memory integrity and native throughput

This is an experimental research branch based on Wave 12. No production reset, native weight deployment, GPU fit, or new corpus upload was performed. The physical SNN remains the only generator. A successful CPU contract is not evidence that a 16×1024 organism speaks.

## 1. Negative result and next falsifiable experiment

Wave 10 tested a new exact G3 recipient (16×1024, full 50,257-column BPE), 50,000 external positions. Same-time four-arm native attribution: 28 teacher positions × four arms, native NLL 10.83357 no-op, 10.61235 decoder-only, 10.83357 Cortex+Mesh only, 10.61189 full. Only two scored positions correct in the trained arms; token identity was not logged. The two free-generation arm pairs produced identical token sequences; full gave four immediate EOS and only six content tokens across six prompts. Native free generation not accepted; x unmeasured.

The four one-decision immediate-EOS cases had winning token probabilities 6.021e-5, 5.060e-5, 6.280e-5, 5.529e-5, versus 1.990e-5 uniform. **Rank collapse is not high absolute confidence.** Merely reducing EOS probability may give tiny learning signal while it remains the argmax. Possible causes include unbalanced supervision, altered recurrent states, insufficient eventful coverage, and flat distributions; the record does not identify a causal factor.

## 2. Implemented / tested

### F0 exact native capture

- Repaired interaction of observational SLL wrappers and the runtime read-only learning guard: preserve original method signatures instead of advertising arbitrary kwargs (which caused injection of unsupported learn=False at the event-code call).
- New `capture_native_replay_cases` uses production teacher-forced likelihood with full native windows. It pins the exact private anchor, validates complete native response + EOS, pre-role/post-role features, four Mesh bins, per-frame winner/grounding, contiguous physical tick IDs and decision evidence. Each case restores clock and the entire source digest is verified before return. It accounts for prefill ticks, not just answer dwells.
- `capture_native_replay_split` prechecks exact case/family/literal duplicate leakage, shares bounded physical/wall budgets, returns a pinned capture digest. Semantic-family dedup still belongs to the compiler. These are cooperative limits per case, not hard preemption.
- Native teacher diagnostics optionally report actual token ID, EOS raw rank/probability/margin and tick IDs, preserving the legacy default and never altering logits. Evaluation is teacher-forced, not free generation.
- Actual integrated CPU fixture (2 zones ×128, 32 token stand-in, 2 physical ticks/token) exercised real F0 capture → external frozen fit → changed decoder-only slot → exact restoration. Three positions including EOS, eight actual physical ticks including two prefill. This tests plumbing, not language quality, not full G3.

### Alternative-aware external termination objective

Let a canonical content response be y, and A the attested set of acceptable complete responses. At prefix p, choose class Continue only if all compatible accepted responses extend p, Stop only if all matching responses terminate there, otherwise Unknown. Unknown is not a negative EOS label. No target-derived feature, no inference suppression; labels attached after observations. F0 opt-in loss adds separate class-averaged raw margin terms:

L = L_mixed_CE + λ_c mean[ m − z_gold + z_EOS ]_+ + λ_s mean[ m − z_EOS + max(z_nonEOS) ]_+.

Silence and ambiguous supervision have no margin contribution. Full CE remains. Terminal competitor selected by a bounded chunked traversal, with gradients on the selected raw column. All EOS supervision is anchored to the actual recipient token ID. Objective manifest version changes only when enabled; default digest and fit behavior preserved. Report content/termination classes separately, including denominators, eventless, rank, top1 and probability. No EOS bias added to native inference.

### Memory and organism integrity

- Legacy SWS reorder previously moved only the CA3 pole/SDR/salience triplet, leaving answer trace, status and graph links at old indices. Use one address remap, including optional contrast records and stale cache invalidation. The same helper is used when existing SWS pruning compacts rows. No new memory fabricated or learned.
- Apical episodic SWR's previous trust region incorrectly based the step on the existing weight magnitude. At zero W it did not limit the actual projected update. For ΔW = η·d⊗err with row shielding a∈[0,1], same-cue |Δz|max ≤ |gain|·η·Σd²·||err||∞. Scale the step to ≤0.5. Removes an unnecessary scan over the active matrix and bounds measured replay training logits, not native decoder logits or future free generation. Other readout matrices are unchanged; shared shield state can still change.
- Acceptance now demands both time-matched and initial old-memory retention, reporting common-mode baseline drift separately. Matched arms require identical stimulus case schedules. Optional frozen schedule, intermediate checkpoints and rolling exposure (minimum per-zone samples every W ticks) prevent sporadic zone observation from establishing stable corridor. Retention measured only at declared endpoints; x>0 remains sampled upper bound. No claim of online plasticity stability.

### Optimization

Minicolumn HOT/WARM/COLD decision reads coalesced by independent tile. Python scalar threshold comparisons remain in exact source order, preserving rounding and wake order; the normal path no longer performs 3+ per-tile host readbacks, while fallback remains available. State and telemetry exact in 128-tick tests, including nonmultiple tile widths and NaN, missing/known conductances, wake transitions and multibatch. Independent CPU microbenchmark (1024, 8 alternating reps) 1.881→0.859 ms/tick (2.19×); repeatable root run from `python -m tools.benchmark_multirate_host` 1.437→0.790 ms/tick (1.82×). Not a whole-organism or GPU performance result. Next PDSR gather-first experiment shows crossover; no drop-in sparse path installed without native use-site provenance and hardware-specific measurement.

## 3. Research synthesis and training roadmap

- **Termination:** [Newman et al., The EOS Decision and Length Extrapolation](https://aclanthology.org/2020.blackboxnlp-1.26/) and [Kulikov et al. 2022, oversmoothing](https://aclanthology.org/2022.aacl-main.82/) motivate explicit continuation/termination evaluation. Their architectures are not Lane1; the raw margin is a local hypothesis, not a replication.
- **Transfer fidelity:** [Direct-to-Event SNN Transfer, Luu et al. 2026](https://arxiv.org/abs/2605.07207) treats continuous-surrogate to event transfer as its own optimization problem; actionable for F1: collect matched native trajectories with all-zone active/silent distinction, optimize dynamics alignment and a protected subspace (CCL), validate native raw scores and free-generation independently. No rewriting native physics to make training easy.
- **Alternative credit assignment:** [SpikingGamma, Koopman et al. 2026](https://arxiv.org/abs/2602.01978) uses internal recursive memory and smoothed delays; as a research comparator only, since replacing neuron equations violates current parity. [Gradient tunneling / lead-lag expansion, Zhang et al. 2026](https://arxiv.org/abs/2609.08070) suggests local history separation as an external credit feature. Both are preprints; require matched exact native slot export.
- **Parallel temporal optimization:** [Length-Independent State Tracking Under a Parallel Scan, Brandoit et al. 2026](https://arxiv.org/abs/2609.32447) highlights perturbation of long states under finite precision. Parallelize eligible affine subrecurrences and independent examples, not nonlinear whole-organism ticks unless measured parity. Test state/gradient and margin across sequence lengths.
- **Memory:** [Zenke et al. 2015](https://www.nature.com/articles/ncomms7922) illustrates multi-timescale plasticity; [MIR, Aljundi et al. 2019](https://arxiv.org/abs/1908.04742) suggests interference-aware replay selection. Neither demonstrates Lane1 assimilation. Measure actual post-tick trace and zero-transfer replay attempts before changing selection policy.
- **Hardware:** [NVIDIA CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) motivates batching small transfers; profile GPU syncs and memory allocation on matched traces before making throughput claims.

Next pilot, only with new exact private recipient anchor: (i) predeclare disjoint training/validation/reserve families and closed-answer classes; (ii) F0 matched native captures, no candidate installation; report true capture overhead; (iii) equal-budget decoder-only F0 with & without EOS objective, separate independently fit F1/full candidate, ablations as attribution rather than separately trained models; (iv) raw answer quality including premature EOS & content NLL, free generation, paired case-level bootstrap (not IID tokens), event coverage, native anchor; (v) all-zone rolling corridor, early checkpoint probes, x cost / pretrain cost, independent observed retention. Only if native meaningful generation, full-vs-decoder gain and stable retention evidence pass, evaluate reserve once then consider larger corpus budget. Distinct live learning trial required; if learning rules differ, chemistry_gain_only remains locked during staged trial.

## 4. Explicit nonclaims

No evidence yet that the new objective solves EOS collapse on G3, that the full SNN accepts weights, that x=0, that the entire organism is faster, or that GPU utilization is improved. Wave10 checkpoint remains incompatible with a changed runtime source unless a separate exact new anchor is produced; do not silently rebase candidate weights.

## 5. Verification

Final combined local suite: 378 passed, 1 CUDA-dependent skipped, 2 explicitly deselected in 41.26 s (CPU Torch 2.6.0; Python 3.12). The two deselected legacy tests were independently reproduced failing at unmodified Wave12: old expectation that apical feedback defaults off, and removed _language_js_divergence method. No claim that the historical full suite is green. New Wave13 tests exercise the real native F0 integration and retain trust/identity checks. The GitHub CI recipe includes these new tests.
