# V6 scope matrix — final evidence (2026-12-11 11:40 UTC)

| Area | Executed | Evidence | Conclusion / remaining limit |
|---|---|---|---|
| M: first-window event observer/comparator | A/A jobs 001–008; full 24-prompt passive captures 009–011 across 3 seeds | Raw JSONL, comparator sidecars, production/source SHA pins, postprocess results in each job | Measurement path is exercised; no checkpoint or plasticity. Job 004 failed and is retained. |
| H: family-paired SLL readout fit | Native/paired/ridge/sham on all three seeds; six leave-one-family-out folds per arm | `v6_train_cv_3dev_seeds_v2.json`, `v6_h_cv_support.json`; 18/18 supported fits | No candidate qualifies; paired loses verb hits; ridge/sham do not meet selection rule. |
| P: aligned threshold timing | Six active full TRAIN captures: aligned/rotated on 3 paired seeds | `v6_active_p_audit_v2.json`; 144/144 first-event identity matches | The intervention changes real output events, but no stable readout benefit; no production promotion. |
| Event/raster/hybrid readout alternatives | Helpers present, not enabled by registered runner | `run_v6.py` uses only `span` | Dormant; no claim about their utility. |
| Structured spike/proposal memory | Not executed | Runner defaults `memory_modes` empty | Not measured. |
| Adaptive evidence clock | Fixed `Clock(1,17,True,0)` only | Job specs and raw traces | No adaptive quota/diversity experiment. |
| Physiological state axis | Not executed | `state_ticks=0` throughout | State causality remains untested. |
| Free BPE generation | Not executed | No H/P head selected; no generation job specs | No generated V6 strings or quality decision. |

The registered source files are isolated under `v6_project_overlay`; the working production source hash remained the V6 pin. Checkpoint loading and learning calls were absent in all job specs/traces. Previous scope snapshot is preserved as `V6_SCOPE_MATRIX_PRE_LIVE.md`.
