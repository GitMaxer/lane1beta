# GOA-YELLOW – stock-only duration diagnostic: receiver recovery vs source

`test_stock_duration_optional.py` – controlled actual native receiver diagnostic, no GOA/HKB association, no physiology/weights/Blue/ASAP/global geometry changes; existing stock public `mesh_recovery_extra_windows` only. CPU torch2.14.1+cpu, deterministic tiny actual fixture seed20261206, stand-in input/vocabulary. 1/1 test passed, last run 17.245 s. Same 2 predeclared actual stock Page acquisitions as prior source test: 2/2 (no retries), 34+34 ticks, Event tick22 zone0 32 spikes/18 own Mesh tags and tick68 zone1 19 spikes/29 tags. 128 acquired-session Event rows, 27 eventful. No manually constructed events.

## Fixed plan and exact parent

Stock `language_full_window=False`, default `ticks_per_token=4`, max_tokens=3, existing actual acquired role lease, budget2, max_gain=.1. Two fixed literal fixture queries, three stock recovery caps **0 / 2 / 5 extra windows per silent token**, three arms per cap: matched CB, other CB and same-source zero-dose observe. Thus 18 predeclared arms; no selective retries or post-hoc window tuning. Public option allows actual early stopping on zonal event, more generated tokens can add subsequent windows; the 14/26-tick first-token ceiling idea is not a forced full-response duration. Actual full-response elapsed **6/26/38** in this fixture. Every arm began and ended (on restore) at exact full runtime/RNG common parent and unchanged stock bank/weight pins. Actual tick observer captures every physical frame including query prep and recovery, checks clock advance, local spikes/Mesh source tags, actual separate chemistry and exact role/geometry/dose. No GOA scheduler/session code, no HKB label mapping or source proof.

## All 18 arm results

Each row lists the three complete arms (M=source matched, O=other CB, Z=matched zero observe). Each arm's actual elapsed ticks / role ticks / stock Event+frame receipt rows / literal output token count are in the common columns. Delivered dose is sum of actual positive local afferent norms (not proof of dose matching); Z dose always zero. Eventful = actual source-zone raw frame counts at delivered slots, not visit/activity proxy. In this fixture all eventful source-zone raw slots also appear in the subset of captured stock Event values, but missing rows are still not authenticated Event receipts.

| Query | Extra cap | elapsed / role / Event receipt per arm | M/O/Z dose | M/O/Z source-local eventful | M/O/Z generated tokens | Finish all |
|---|---:|---|---|---|---|---|
| 0 | 0 | 6 / 4 / 4 | .029271/.029229/0 | 0/0/0 | 0/0/0 | no_mesh_event |
| 0 | 2 | 26 / 24 / 12 | .182259/.182194/0 | 0/3/0 | 2/2/2 | no_mesh_event |
| 0 | 5 | 38 / 36 / 12 | .271615/.271530/0 | 1/3/1 | 3/3/3 | token_budget |
| 1 | 0 | 6 / 4 / 4 | .029229/.029271/0 | 0/0/0 | 0/0/0 | no_mesh_event |
| 1 | 2 | 26 / 24 / 12 | .182194/.182259/0 | 3/0/3 | 2/2/2 | no_mesh_event |
| 1 | 5 | 38 / 36 / 12 | .271530/.271615/0 | 3/1/3 | 3/3/3 | token_budget |

**488 actual stock ticks** (68 acquisition +420 reads; 36+156+228). 18/18 exact restored parent; all 420 actual per-tick frames independently observed; 384 actual ordered role delivery rows (256 positive/128 zero). **21 source-local eventful delivered slots** in larger caps, 0/24 in short cap; 30 eventful score rows/42, 30 tiny synthetic output tokens, actual observed score width17. **0/18 natural EOS**: eventless generation labeled `no_mesh_event`, cap5 `token_budget`, not learned completion. No source effect claim from counts or tokens. Exact bank and exported native trainable weights unchanged by reads.

## Localization

- **18/18** duration prefix comparisons 0→2, 0→5 and 2→5 (every query and arm) have exact physical tick/frame/chemical state prefix and actual delivered role/base/dose prefix. Extra stock continuation reaches physical events *after* original short window: source zone1 3 eventful local rows by cap2, zone0 only 1 by cap5. Baseline global query-prep may contain zonal activity but source role slots silent; new decoder eventful rows occur later. At cap2 all arms, **including zero-dose observe**, generate 2 tokens and cap5 all generate 3; extending duration is a real effect of stock continuation on this fixture, not evidence that correct source geometry restores knowledge.
- Source local eventful counts are tied to which acquired page's physical zone receives the lane, not whether source is labeled matched to query. Source0 zone0 vs source1 zone1; same zone selected by same source in matched/other and zero controls. Cross-source positive dose remains physically non-comparable: exact same query prefix, tick/zone/role, base afferent and dose tolerance `1e-7` required at every slot. **0/6** wrong-source comparisons qualified, 0 equal-dose common slots; sums alone not sufficient. Scores descriptively identical matched/other and matched/zero at cap0 and cap2, cap5 matched vs other score pins differ for both queries (matched vs zero differs only query0), but all selected literal output/finish same across arms at every duration. No inference of causal source utility or null effect.
- **New stock receipt limitation:** stock `Flat._present_language_window` accumulates recovery results but for `language_full_window=False` returns only final recovery result's `zone_event_frames`. Stock `Window.finish` sees only those frames while delivered rows span all attempted recovery. At cap2 each arm had 24 actual role ticks/rows but only 12 stock receipt frames/Event values; cap5 36 actual role ticks/rows, again 12 receipt frames/Event values. Aggregate actual role rows384 vs **168 stock Event/receipt frame rows**, **216 missing (56.25%)**. Symmetric actual `life.tick` observer checks all 384 raw delivery rows and all local counts, never reconstructs missing Event objects or treats incomplete receipt as full chronological proof. This cannot be cured by widening a GOA budget; stock owner may separately qualify explicit full-window path or a trace coverage contract. No runtime edits performed.

## Reproduction

Same isolated CPU deps + actual existing stock test fixtures as prior runtime diagnostics. Default detached CI explicit skip; no HKB required, since experiment is purely stock. Raw tensor bytes/weights not written. After copying test into package:

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_STOCK_TEST_DIR=tests \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_duration_optional -v
```
