# SPEECH-009R — finish real SLL → Mesh (G3.2)

Architect decision: S009 A accepted for six tested fixtures; do not rerun A. S009 overall PARTIAL. B and controls missing. No production changes authorized. One new protected CPU tensor/Mesh job, no retry. C bounded credit and S010 are out of scope.

## Why a new narrow runner

- S009 `run_mesh_controls` referenced MeshSample without binding; in this package the actual MeshPlasticitySample is passed explicitly into `run_controls`.
- S009 B passed a 2D array to `integrate`, whose pinned implementation requires [zones,batch,population]. `spike_batch` validates binary 2D fixtures and adds the batch axis explicitly.
- B is now first; save B_input before learn, B_arm immediately after validation, B_pair and B_summary before direct Mesh controls. No arbitrary objects/callbacks in JSONL. One failed later control must not erase completed B evidence.
- Native production-hash SLL is intentionally used read-only (normalization VJP remains lab-only OFF). No organism construction. Fixed synthetic input spikes, real Mesh and real SLL, mock apical receivers only. Not a speech experiment.

## Preparation / launcher

Extract task into a fresh research directory, not over production. `--project-root` must point to the source root whose `ziwago/cortex/moe_cortex.py` and `spiking_language.py` exactly match the S009 pins in runner. This can be an unchanged isolated copy of the production sources. Do not copy the VJP patch into that source or edit either file to make a test pass. Use the same previously verified Windows limiter with SHA in MANIFEST. Check its Job Object kill-on-close and hard limits. No direct import of the model outside the limiter. Use the existing environment with Torch; no installation required. From task directory:

```powershell
python launch_speech009r.py --project-root <unchanged-source-root> --limiter <verified-limited_run.py> --preflight-only
```

Preflight verifies package SHA, source SHA, limiter SHA, pure tests, and current cap. Only if PASS, invoke exactly once without `--preflight-only`:

```powershell
python launch_speech009r.py --project-root <unchanged-source-root> --limiter <verified-limited_run.py>
```

Do not remove/reset ledger, rename failed output to obtain another slot, bypass launcher, change thresholds or run another protected model job. Resource policy: 55% total RAM / 40% available / 40% CPU; minimum cap 2,000,000,000 bytes; one Torch thread; CPU only with CUDA_VISIBLE_DEVICES=-1, device checks and cuda.is_initialized() false; parent timeout 120 s and internal budget 105 s. If preflight fails, BLOCKED without launch; if job fails, preserve earlier rows, report failure and stop. No full model or checkpoint.

## Required B (first)

Three cases from matched initialization: mixed, sparse eligibility indices [0,2] with full denominator 4, recurrent-only with nonzero retained activity. For each, compare learning_enabled OFF/ON using identical real SLL/Mesh forward; fixed vocabulary 0..16, target 16, no target stimulus. Compare scores/features, spikes, sources, chemistry, tick IDs and starting weight/topology hashes; report masks and updates. Only enabled eventful calls may update. Compare actual temporal credit against pinned legacy reference (max abs 2e-7 and relative L2 2e-4; also exact zero at masked ticks). Compare received trace snapshots and tick samples with originating frames, task modulation, and denominator; sparse credit selected from full-window reference by [0,2], not re-pooled. Compare actual Z/R changes against local-step oracle using actual captured credit and traces (max abs 2e-6); report actual norms and full deltas, recurrent norm >1e-7 as observed flag, not assumed. Verify apical injection and gate vectors against sparse transpose of clipped mean full credit and zone gates; mock receiver only. No claims of actual cortical synaptic update. OFF and recurrent-only ON must have zero E/T/W/Z/R changes and no receivers. Target-specific updates on eventful arms must be reported; if R is not measurable, explicitly mark recurrent update not demonstrated (do not promote entire G3.2 on route agreement alone).

The legacy SLL local credit reference is intentionally used: this is not a new VJP acceptance test. Do not activate or retune VJP. Any mismatch is a result, not a reason to adapt reference to pass. Retain all values and status. B_summary PASS refers only to the route/numerical contract, not trainability or useful speech.

## Secondary direct Mesh controls (after B)

Missing/duplicate/out-of-order samples reject before weights and update counter change; zero-credit and row prune rejection within float32 row-normalization tolerance (2e-7), zero slots remain zero, sparse forward transpose inner products match. If time is insufficient, NOT_RUN_BUDGET. No optional bounded credit study and no dense live sensitivity.

## Delivery

Return SPEECH-009R_evidence.zip containing REPORT.md, raw append-only output/cases.jsonl, preflight.json, pure tests log, launch ledger, child stdout and limiter log, exact executed scripts or hashes and source before/after hashes. State the actual code/return status, number of launches, B per-scenario verdict, receiver and actual recurrent delta evidence, direct-control verdict, unmeasured items. No checkpoints, source corpora or secrets. No S010 until explicit architect decision.

## Architect validation boundary

Package assembled from pinned S009 source/API and previously accepted reference. Twelve NumPy/pure tests and compilation passed locally. No live Torch/Mesh execution or Windows launcher test in architect environment: effective container limit 4 GiB, safe 40% cap below 2 GB. Source/shape checks do not prove live compatibility; report errors rather than hide them.
