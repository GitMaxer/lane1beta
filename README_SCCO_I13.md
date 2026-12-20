# Ziwago SCCO I-13 — Calcium-Coupled Cognitive Economy

Opt-in extension of I-12. Existing default and modes unchanged. `core.scco_metabolic_mode = 'calcium'` or `'calcium_costly'` on a fresh isolated experimental organism. Both preserve phase-dependent conductances, rate targets, unchanged wake criteria and tagged-replay admission. No forced wake, ATP/ADO override, change to chemistry equations, or alternate decoder.

## Mechanism and accounting

The host's postsynaptic calcium trace has nominal tau=400 ms, one unit added per spike, and baseline Euler decay `residual = ca * (1-dt/tau)`. Its contribution to physiology uses a Hill-1 response `0.25*ca_mean/(ca_mean+0.5)`, so moderate reductions in calcium do not imply proportional savings. Calcium also controls AHP/BK and other chemical pathways. The opt-in extra removal is `removed = residual * (-expm1(-dt*(scale-1)/tau))`, then `ca = residual-removed+s`. Scale 8 in NREM, 4 in REM, 1 awake and admitted replay. The spike increment is untouched; the legacy branch remains exactly as before. Extra clearance is performed only on stepped active pyramidal pools, not inactive zones or astrocyte traces. The additional charge in `_observe_cortical_load` is `cost * mean(removed)` per active zone, applied to next physical tick through the existing measured-load path. Cost .25 or 4 dimensionless load units per removed trace unit, an engineering sensitivity range, not measured energetic efficiency or biological pump parameters. Thus the original calcium saturation is not disabled and load is not overwritten. The shared calcium trace is really changed: all its downstream uses see the new dynamics. A change to AHP or plasticity is possible; this is not a pure metabolic ablation. The only accounted extra cost is this assumed charge, not real CPU or biological power. No learning of calcium receptors. Additional clearance is disabled for admitted tagged replay but preceding calcium history remains different.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_calcium_13.py --assets /path/bpe --seeds 2017 2111 --rest-ticks 6000 --workers 4
python analyze_calcium_13.py
python run_tagged_13.py
```

Corpus BPE assets supplied separately, exact hashes checked. Main experiment uses I-10 text windows (48 fit, 24 held out; not new documents), new host seeds 2017 and 2111, CPU reduced host 3x64, fixed frozen SEM graph after prefix. No active host training or tagged replay in main runs; independent additional tagged workload uses synthetic sensory cues and measured apical+somatic error to fill existing host queue, no external rewards, no intentional synapse tagging. Record removal from queue is not proof of useful memory transfer. Offline SleepReview reuses historical evidence and admits on its existing mean-release gate, distinct from tagged replay's worst-zone release/load gate. Virtual review costs are not charged to live host in this release. 103 tests passed, including 5 new checks of policy, exact mass balance, pre-mutation validation, measured extra load/rollback, awake equivalence. PyArrow test-only import placeholder inherited, not for production.

## Results

Six paired host runs (33,552 ticks), all 6 wake at 3000 recovery ticks, all 144 post-wake windows completely awake. Exact paired prefixes and all 33,552 replay frames verified. Both extra-clearance variants improve modeled resources relative to phase on both seeds; no improvement in wake latency. The two cost coefficients differ by 16x and are not calibrated biological costs.

| Mode | Effective load | Mean Ca | Extra pump load (applied, one tick lag) | Recovery spikes | ATP at wake | ADO at wake | Mean release at wake |
|---|---:|---:|---:|---:|---:|---:|---:|
| phase | .389179 | 3.103748 | 0 | 7067 | .851318 | .261668 | .558722 |
| calcium | .266202 | .558924 | .001180 | 5077 | .886725 | .204791 | .660671 |
| calcium_costly | .282540 | .553868 | .018745 | 5047 | .882827 | .211283 | .647133 |

Load decomposition phase: spike .122674, Ca .205446, other .061059. Calcium: spike .088160, Ca .113150, other .063712, pump .001180. Costly: spike .087483, Ca .112683, other .063630, pump .018745. Not a pure Ca ablation, because changing actual Ca changes downstream dynamics. On seed 2017, spike count increases relative to phase despite lower load. No evidence of Python speedup.

Offline SleepReview now admits one review per seed in each calcium mode (4 x 1728 = 6912 virtual ticks); no selections and all 22 slots per mode remain deferred. Original gate unchanged. Replayed training history still has its original chemistry. Neither live consolidation nor memory benefit demonstrated. Six-class next-token accuracy (48 test predictions/mode): phase BSSC 9/48, SEM 8/48; calcium BSSC 15/48, SEM 14/48; costly BSSC 11/48, SEM 10/48. Small reused text corpus; improvement not a reliable generalization result and SEM has no incremental advantage.

Additional paired tagged-replay workload (seed 2017, 8400 host ticks total): 12 records per mode generated via record_credit on actual synthetic sensory input (reported apical+somatic loss zero for every record, training disabled). No manually changed chemistry. Each mode admits and consumes all 12 naturally, first/last replay after sleep request at 150/590 ticks (phase), 119/559 (calcium), both wake at 3000 ticks. Mean effective load .297182 vs .214494; min-zone release on wake .651755 vs .729882. Zero matching synapses in both; no demonstrated synaptic transfer. Actual replay cost not isolated from counterfactual no-replay workload. This is a queue scheduling and measured-load experiment only, not a demonstration of learning from replay. Next: test tagged learning with nonzero eligible weights, exact transfer accounting and retention; separate Ca effects on plasticity from metabolic savings; validate on independent documents, larger host and longer cycles. Keep SCCO shadow-only and avoid claiming language readiness.
