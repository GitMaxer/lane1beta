# CAM-Flat / CAM-Dynamics research integration

Base main `22816b81c119e959197e725738e33077202fbba5`. This is a separate research branch, not permission to alter the original G3 receiver or announce restored speech. All 12 Deep Research V mechanism families have executable references and tests. The earlier CAM-Flat diagnostic, capacity, retention, curriculum, adaptive-rank and resource proposals are covered by the same portfolio and existing native handoff tools. Only two reversible native intervention seams are connected here (pre-Mesh source weighting and CA3 read iteration). Both are disabled in ordinary operation. All other candidates remain detached until a genuine same-receiver experiment justifies a native implementation or a protected staged update.

## Run the reference portfolio

```sh
python -m ziwago.research references --seed 20261227 --out cam-reference.json
python -m pytest -q tests/test_cam_*.py
```

The JSON is synthetic math/control evidence. It does not contain a checkpoint, learned weights, production traces, or claims of native speech. `references` refuses to overwrite an existing report. CI runs the CAM tests and emits the reference JSON as a separate artifact.

## Implementation map

| Research family | Runnable code / existing owner seam | Admission boundary |
| --- | --- | --- |
| D1 transient CA3, D2 state gating, D3 symmetric/antisymmetric flow | `cam_retrieval.py`: actual native read-only torch trajectory, dev-selected fixed read index, five gated controls, sequence variants and paired Hebb/delta capacity frontier | Reference gated dynamics not native physiology. D1 fixed early read is optional evaluation-only in `Hippocampus.ca3_retrieve`; nominal dynamics outside that scope unchanged. |
| D4 STP-sensitive credit, D5 vector feedback, D6 burst/fast-slow consolidation | `cam_credit.py`: state sensitivity chain, native Genesis snapshot and receipt-bound traces, finite differences, multiscale eligibility, reduced-rank feedback, exact represented-sum transfer proposals | No new owner writes, no missing-receipt teaching, no global chemistry or timing changes. Native clamp/kink ambiguity is reported. |
| D7 context modularity, D8 stable scaffold, D10 temporal superposition; source reliability and bitemporal memory | `cam_context.py`: weighted mixed cues, explicit provenance groups, bitemporal fact versions, stable-address alignment, native DHT receipt, cross-lag Gram | No DHT migration or answer injection. Native static cue controls only in `Flat._language_token_components`, preserve CA3 resonance, never add logits. Fixed group-control arm is a hypothesis; optional `group_by_observed_overlap` only groups when an actual positive Pool-C lineage supports a possible shared dependency, not an independence certificate. |
| D9 predictive compression; P2 adaptive rank and curriculum | `cam_compression.py`: predictive/PCA/random/full controls, protected rare span, family-disjoint rank selection, exact event codec, budgeted curriculum, SLL factor frontier | No reserve labels in fit/selection; detached materialized candidate only, full-vocabulary score is not native rollout. Lossy view never replaces original observation. |
| D11 dynamics response, P0-A representation/STOP/CONTINUE | `cam_response.py`: finite-time LTI/LTV Gramian, nonnormal gain, matched detached perturbation with exact rollback, margin bound, legal termination coverage, safe delay ring and MR audit | No automatic criticality/delay target changes. Missing route or event not a measured zero. |
| D12 chronological replay, resource-aware plasticity and E/I | `cam_replay.py`: attested windows, deterministic utility/recency/uniform plans, rare/exploration budget, E/I shadow credit and predictive allocator | Not native sleep scheduling, ATP debit or weight write. Unknown utility abstains. Compare actual event and transition counts, not assume equal budgets imply equal exposures. |
| Joint native attribution | `cam_policy.py`, `cam_native.py`; already existing `native_replay_capture`, `native_generation_probe`, `trace_anchor`, `trace_acceptance` | Exact paused recipient, truth from native events, explicit disposable scope, restored owner/RNG/clock. Same initial anchor is NOT same pretarget-state intervention; no use of trajectory NLLs as calibrator labels. |

Earlier research on Engram, Mamba, Titans, external LLMs, predictive coding, nested learning, modern Hopfield and hardware packing is inspiration, not a instruction to transplant a full architecture. The implemented context/address scaffold, recurrence references, local credit and replay/optimizer paths let the laboratory measure the actual principles. Explicitly defer any live new neural chemistry, synapse rule, learned controller, pruning, changed token coordinates, dense rank migration, or full-scale external teacher training until genuine evidence is available. The archive SpikingConnectome and original master are untouched.

## Run an actual native comparison privately

Prepare an exact **disposable** receiver paused at its original source/coordinate identity using the repository's existing `save_trace_anchor` workflow on the **new** runtime source. `--factory` is a trusted locally authored Python factory returning that exact initialized instance, not a reconstruction from an arbitrary seed. The source change includes new Python files and must have its own G3 A–G preflight. Existing pinned pilots must continue using their original source.

Example manifest (illustrative, not a trained or validated corpus):

```json
{
  "capture": [
    {"case_id":"dev-a","family_id":"dev-family-a","prompt":"Identify this concept","response":"example","acceptable_responses":["example"]}
  ],
  "generation": [
    {"case_id":"reserve-b","family_id":"reserve-family-b","prompt":"Explain a second concept","accepted":["another example"]}
  ],
  "policies": {
    "read-window-2":{"ca3_read_iteration":2},
    "half-context":{"episodic_gain":0.5,"tdr_gain":0.5},
    "grouped-control":{"group_episodic_tdr":true},
    "observed-overlap":{"group_by_observed_overlap":true},
    "combined":{"ca3_read_iteration":2,"episodic_gain":0.5,"tdr_gain":0.5}
  }
}
```

```sh
python -m ziwago.research native --factory my_local_loader:paused_receiver \
  --anchor /private/cam-anchor.pt --anchor-receipt /private/cam-receipt.json \
  --cases /private/cam-cases.json --disposable --positions 128 --tokens 16 \
  --physical-ticks 8192 --seconds 180 --out /private/cam-comparison.json
```

On Windows use the repo's `tools/limited_run.py` limits and separate output path. Never overlap heavy tests with an existing GPU job. Real manifests must be independently sourced, semantic-family disjoint, and not leak reserve targets through prompts or retrieval. The CLI checks declared family, prompt, and token-level input separation but cannot prove semantic dedup by itself. Use the existing TRACE-FIRST manifest and reserve protocol. The output is private native observation and may contain raw free responses; do not commit it. The comparison records attempt/eventless counts, raw STOP/CONTINUE coverage, raw free generation, actual policy application counts, measured wall time/physical ticks and exact rollback. It returns `DIAGNOSTIC_NOT_ACCEPTED` / `release_permitted=False` even if an arm wins. No weight installs or adaptation release. Continued-learning retention remains a separate acceptance experiment.

## Sources and implementation motivation

- CA3 transients: https://journals.aps.org/pre/abstract/10.1103/42y2-bsh1 ; neuromodulation gating: https://arxiv.org/html/2512.13859v3 (hard/finite/static/cue-only controls). Symmetry/flow: https://doi.org/10.1098/rstb.2025.0260.
- STP extended e-prop: https://arxiv.org/html/2611.41080v1 ; BrainTrace: https://doi.org/10.1038/s41467-026-68453-w ; dendritic vector teaching: https://doi.org/10.1038/s41586-026-10190-7 ; two-factor consolidation: https://doi.org/10.1093/pnasnexus/pgag213.
- Context modular gating: https://doi.org/10.1103/PhysRevX.15.011057 ; Vector-HaSH: https://doi.org/10.1038/s41586-024-08392-y ; temporal superposition: https://proceedings.iclr.cc/paper_files/paper/2026/hash/bfcb583d225b1db8d3ca2331f6785774-Abstract-Conference.html ; bitemporal evidence motivation: https://arxiv.org/html/2609.05441v2.
- Predictive forgetting: https://arxiv.org/abs/2603.04688 ; SPARC: https://arxiv.org/abs/2611.38823 ; LadderEdit: https://aclanthology.org/2026.emnlp-main.1261.pdf ; KDA+: https://arxiv.org/html/2611.34051v3.
- Control targets: https://arxiv.org/abs/2612.06026 ; delay learning: https://doi.org/10.1038/s41467-025-65394-8 ; prioritized replay: https://doi.org/10.1038/s41593-018-0232-z ; inhibitory plasticity replay: https://doi.org/10.1038/s41593-024-01745-w.

These are not new published results on Lane1Beta. The reference experiments deliberately retain negative controls and no acceptance claims.

## Reference receipts and comparative controls

- [CPU reference portfolio](cam_reference_receipt_cpu.json): D1 on disjoint dev/test seeds had 81.25% cue bits, 93.28% fixed early read and 77.55% final; not complete native recall. In the single D2 synthetic seed, finite/hard/static gates all achieved 95.83% final bits; a simpler static control matched adaptive variants. No superiority established. D4 directional derivative residual 5.98e-12; rank-2 synthetic feedback RMSE 0.000132 vs 1.002 (rank 1). D9 predictive/PCA/random task accuracy 98.83/53.52/54.69% on a generated nuisance-shift split; no protected rows in this small demo. D11 peak transient operator gain 7.77 at rho=.9. These are isolated reference results.
- [Cross-checkout tiny native default-state comparison](cam_default_parity_cpu.json), `tools/probes/cam_default_parity.py`: 27/33 raw digests match. The six raw differences are per-process wall latency and the pre-existing apical cache's process-local pointer stamp during generation, explicitly reported. All 33 comparable digests match after a separate projection excluding only `latency_ms` and pointer/object IDs (not cache values/shape/version). All post-evaluation full native state digests, raw CA3, teacher and three physical wake ticks match. Projection is not acceptance, no G3 or GPU claim.
- External optimizer comparison is callable as `compare_sll_optimizers` on detached decoder input features, mapped vocabulary columns, explicit semantic-family IDs and protected native column mask. Muon is reported unavailable if absent in the installed Torch. All arms get the same steps/rows/initial factors, declared LRs and full-vocabulary CE, final unit-normalized mutable columns, raw zeros and immutable bytes protected. The report measures wall time and dev-quality target crossing; a tiny unit test is not a tuned optimizer ranking or measured end-to-end speedup.

## Final local validation

PyTorch 2.16.0+cpu, Python 3.12.16: selected existing CI contract plus nine CAM suites (229 selected entries) **2996 passed, 8 skipped, 15 subtests passed**, 124.04 s. All 6944 tests collected; not all executed. 109 new CAM tests including the actual native read-only comparison. Runtime-source SHA `417060adab7d06bf9782a6dc9a7a59dc01804792be66795b53f1cbec6ea3ddb5`. Source and tests compile; staged diff check clean. GitHub CI is independent of this local gate. Full G3 and GPU evidence absent.
