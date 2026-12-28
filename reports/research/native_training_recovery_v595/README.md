# V595 — matched stock teacher-time event recovery, content/EOS credit balance

Continuation of V593's physical event recovery and immediate EOS result. [Adapter](../../../tools/probes/deep_research/native_language_source_observation.py) now permits explicit bounded stock training recovery (0–2 extra windows), only on disposable owner, joint hippocampus/spiking scope, and stock full temporal window; default unchanged. [Teacher receipt audit](../../../tools/probes/deep_research/native_teacher_credit_balance.py) validates actual native target position, exact content/EOS identity and correct prefix, Mesh event availability, scored loss vs eventless/not-updated, total stock SLL updates/recovery counters. No new learning/weighting/EOS policy, no synthetic event or output routing.

Initial default-window pilot `5951/0`: 45 teacher physical ticks, 11 updates, all 24 free answers empty; recovery1 preflight correctly refused since default owner was not full temporal window. [Pilot](default_window_pilot.json) kept separately, not part of definitive matched comparison. Both definitive arms explicitly use same full temporal window and 3 configured ticks per token on fresh native owners, all 50,257 GPT-2 BPE vocabulary IDs, actual native source observations (IUPAC V591 inventory). Two fresh matched seeds 5951,5953 × training recovery cap 0/1. After each training stage (old and revision) exact independently restored evaluator, six held-out prompts, default and declared combined inference (release and one extra window) evaluated separately. No forced output, no per-query vocabulary mask, no external answer generation.

| Actual training evidence | Recovery 0 | Recovery 1 |
|---|---:|---:|
| Physical source stores | 20 | 20 |
| Physical native training ticks | 190 | 199 |
| Content scored / positions | 30/30 | 30/30 |
| EOS scored / positions | 18/20 | 20/20 |
| Actual stock spiking updates | 48 | 50 |
| Native extra windows / recovered tokens | 0/0 | 3/3 |

Training-time recovery added two terminal-EOS scored updates, not a content update gain, when full-window content already scored 30/30 in both arms. Observed counts do not prove EOS is caused by credit frequency. Distinguish scored teacher positions from native closed-loop correctness.

| Training recovery arm | Stage | Inference policy | Queries | Immediate EOS | No event | Complete correct (content + learned EOS) | Physical ticks |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | old | default | 12 | 12 | 0 | 0 | 60 |
| 0 | old | combined | 12 | 12 | 0 | 0 | 60 |
| 0 | revised | default | 12 | 6 | 6 | 0 | 60 |
| 0 | revised | combined | 12 | 12 | 0 | 0 | 78 |
| 1 | old | default | 12 | 12 | 0 | 0 | 60 |
| 1 | old | combined | 12 | 12 | 0 | 0 | 60 |
| 1 | revised | default | 12 | 6 | 6 | 0 | 60 |
| 1 | revised | combined | 12 | 12 | 0 | 0 | 60 |

96 actual held-out free generations/498 physical ticks; 84 immediate EOS, 12 no event, 0 content / completed correct, all empty. No old-answer retention rate where old baseline is zero. Full-window content event coverage is necessary but demonstrably insufficient on this source panel. Recovery1 is not recommended as answer-quality fix. A next bounded candidate is a supervised stop/continue raw-margin calibrated actual readout fit from observed eventful teacher features with exact non-W parity and full vocabulary competition, without overriding EOS or native decode. Separate from production learning; require held-out complete correct and stable unrelated controls.

[Raw output](summary.json), [current-main selected tests](current_main_pytest.txt): **221 passed** including prior native research sample and new receipt/mismatched-credit/recovery-scope cases. [STEPGUARD gate](source_gate.txt) unchanged on exact main 66bd740a94804974921c4d4e96e6f6cfeeb805ce overlay. Actual panel on pinned research receiver, current main targeted tests separately. No native source path changed. No G3 or energy/general factual accuracy claim.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_training_recovery_v595.py --assets /path/to/gpt2 --out /tmp/595.json
```
