# Issue #22 — CPU/CPU exact tape prerequisite (seed71)

03:10 UTC+02, first completed stage of autonomous 10-hour shift. After source inventory and [matched-draw prospective audit](../MATCHED-DRAWS-NEXT.md), run actual native Flat 4×256 complete 50,257 BPE, pinned a1666d0, runtime source `2277ab9a822342ce636b118daf9bfd311f48192889927aaf578c8db30a08d4dc` matches public Kaggle report. Stock default OU enabled (four columns true), stable PV sort identical in all three compared arms. The independently acquired A is source-sphere CE on real four A training cases (8 actual teacher events), unsupported competitors frozen. Initial W SHA `ca5a2460...` exactly matches reported Kaggle anchor; **fitted W SHA differs** (`1e0b6a0c...` vs `0180e798...`) and full state differs, local torch2.14.1 CPU vs reported torch2.11/cu130. Loss after 74.391054265 vs 74.391054337, same 28 accepted steps. Do not describe this as the original fitted byte-identical anchor. Tests below establish the harness on a separately reconstructed anchor only.

## Controlled execution

For each original requested prompt, strictly native stable-PV baseline, exact callsite record, then replay on the same restored owner. Basal `torch.bernoulli` and unscaled OU `randn_like` are intercepted at their source sites; native generators still consume their draws. Each record keyed by semantic cortical path, actual physical clock tick, site, per-site ordinal (no transient object identity in keys), shape/dtype; strict match, no missing/unused draws. On CPU recorded and actual replay draws equal. Native `free` verified actual output and complete vocab. Observe actual neuron g_AMPA/g_NMDA/g_GABA/other inputs and scalar gates, pre-reset soma voltage, basal/apical voltage, effective threshold and native spike count via hashes. No artificial spikes/token selection, no changed output mask, no production changes. Raw receipt includes draw/argument fingerprints and physical field hashes; exact arrays used in memory, not persisted in this initial hash-only gate. Exact numeric tape/physical value export and common-uniform arm are next engineering steps before cross-device divergence analysis.

| Requested prompt | Recorded + exactly replayed draws | Native physical steps | Free selected IDs | Actual first scored spike count | Closest relevant margin |
|---|---:|---:|---|---:|---:|
| Green ribbon | 16 (8 basal + 8 OU) | 8 | 4077,50256 | 349 (tick3) | .0726395845 (pos1) |
| Orange kite | 16 (8+8) | 8 | 7872,50256 | 346 (tick3) | .0147395134 (pos1) |
| Purple kite | 20 (10+10) | 10 | 7872,7872,7872 | 346 (tick3) | .0265703201 (pos1) |

**All 52 draw calls match native CPU exactly, all 26 neuron-step input/output and spike receipts exact, all seven native scored positions and responses equal to the uninstrumented stable-PV baseline and replay, full rollback exact 3/3.** All prefill physical ticks1–3 captured. First green ribbon count349 reproduces reported CPU outcome; orange and purple margins near the collaborator's reported .01473975 and .02657044 but not bit-identical. Purple's third token is actual native budget behavior on this separate anchor; do not infer generalization (B heldouts fail). Guard exit0 839.1MiB; first setup partial aborted due to indentation-sensitive callsite assertion after successful fit but before replay; preserved and corrected.

This is actual CPU/CPU instrumentation integrity, not the requested final CPU/T4 matched-draw result. GPU not allocated here. Next: same host CPU/T4 from one CPU anchor (first restore parity), save numeric tape arrays and conductance/threshold vectors, add separate lawful common-uniform arm, match exact prefixes and diagnose first physical divergence; seek actual original fitted anchor equality as separate requirement, retain failure if impossible.

Reproduce from pinned source with public assets:

```bash
export PYTHONPATH=/path/to/pinned/source
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ask-to-test/baseline/linux_guard.py python ask-to-test/hardware-selection/matched_draw_tape.py --assets /path/to/public/assets --seed 71
```

[Raw](cpu-seed71.jsonl.gz), [summary](cpu-seed71-summary.json), [initial partial](initial-instrumentation-partial.stderr). No external or master checkpoint.
