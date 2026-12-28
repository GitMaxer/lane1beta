# Frontier 01 — source integrity and causal-context admission

Base: `66bd740a94804974921c4d4e96e6f6cfeeb805ce` (STEPGUARD-qualified main).
Related: #38 (checkpoint byte provenance), #40 and #44 (native context/read
aliasing and retention), #22 (independent verification).

## What this candidate changes

* `tools.probes.frontier_checkpoint_transport`: bounded disk-backed exact-byte
  snapshot with hash validation before parsing. The non-mmap Torch adapter
  consumes the same verified stream with `weights_only=True` and CPU map.
  Final symlinks/nonregular files, malformed pins, empty input, over-budget
  data and detectable source changes are refused. No native loader or
  checkpoint is modified. This does not cover mmap/adoption, a preloaded
  payload, untrusted decompression/allocation size, or hostile modification
  by another process with the same principal.
* `tools.probes.frontier_tdr_ablation`: paired target-free greedy native
  generation using the actual `Flat.tdr_enabled` configuration, rather than
  the previously ineffective `ablation["tdr"]` key. The intervention removes
  both context and TDR-selected dendritic addressing, so it is **not**
  cue-only attribution. The observer binds genuine proposal calls, actual
  pre-Mesh TDR norms, full registered vocabulary, read/score SHA-256 and
  physical decoder receipts. Source pin and full native-state digest are
  required; evaluation uses strict-content rollback. A changed eventful
  argmax is not silently equated with a missing event.

No `ziwago/` bytes, Wave42 source qualification, default policies, archive
lab, weights, dataset, or master checkpoint are changed. This candidate
does not claim to solve #38 in production, #40/#44, general language ability,
or native assimilation.

## Reproduce

From the exact candidate checkout with the repository's existing CPU
dependencies:

```bash
python -m unittest discover -s tests -p 'test_frontier_*.py' -v
python -m pytest -q tests/test_frontier_checkpoint_transport.py tests/test_frontier_tdr_ablation.py
```

The unittest command exercises detached contracts; the pytest command also
selects the real tiny native CPU fixture and actual Torch parser. Neither
tests a private or full 16×1024 master. Local execution environment lacked
Torch and could not clone from the repository directly; local qualification
therefore only covers the standard-library contracts and Python compilation.
Native/parser results must be recorded from CI or an independent exact
checkout, not inferred from the component tests.

## Prospective integration and research gates

1. Reproduce Issue #38 at the **actual** Flat loader's prevalidation boundary
   using disposable synthetic payloads; inspect every caller using
   `trusted_sha256`, `preloaded_payload`, `mmap` and adoption separately.
   Do not imply that a hash of a pathname authenticates an unrelated object.
   Adopt the non-mmap stream path only in a separately qualified native
   patch, with canonical validation, state identity and rollback evidence.
2. Run the paired TDR probe on the exact current `ca3-fix` A-acquired owner
   (not a fitted replacement) and on the fixed B checkpoints. Include on/on
   repeated controls and a separately scoped cue-only intervention before
   attributing any change to the cue rather than the address proposal.
   Use identical held-out cases across arms, no held-out fit/tuning, full
   vocabulary, explicit seed, elapsed model ticks, raw free responses and
   exact EOS. A silent outcome is unavailable, not categorical forgetting.
3. If observed read-drift attribution is positive, design a bounded
   *training-only* trust region over the old **training-family** context/read
   trajectory and native local eligibility, rather than freezing stored
   old read vectors during inference. Compare no-op, cost-matched sham,
   W-only protection, context stability and combined arms. The existing
   #44 static read-span negative result remains a veto against mere span
   expansion. Require prospective A→B→C joint acquisition/retention with
   at least three fixed independent seeds and explicit failure denominators.
4. On the actual 16×1024 disposable CPU/CUDA receiver, separately measure
   p50/p95 tick latency, physical ticks per complete generation, peak
   RSS/VRAM, availability, full-score/decision and rollback parity. No
   optimization may quietly skip physical time or change the learning law.

Native integration requires independent actual qualification of changed
runtime bytes and explicit review; historical qualification records stay
intact and are never relabeled.
