# CAM XLVI — аттестованное восстановление исходного CA3 cue и abstention по actual outgoing evidence

**Статус:** explicit source-conditioned native sequence diagnostic. Default off. Не G3.

## Почему и механизм

XLV показал, что нативная sequence matrix действительно обучает переходы между observed writer codes через разрывы, но её обычный текущий noisy CA3 output не восстанавливает исходное состояние. Добавлен отдельный одноразовый `GapSourceCapture`, заполняемый **только** успешным actual native gap learning trial. Raw EC input vector и реальный CA3 writer code, физический tick, input/code digest, траектория/ordinal, exact trained auto/assoc/seq matrix SHA и actual source receipt. Outgoing flag отмечается лишь для source с фактически записанной **same-trajectory** directed sequence link; sham не создаёт такой аттестации. Конечный source manifest independently pinned. Не вводим целевой CA3 code в prediction, не выводим хронологию из текста и не изменяем нативный auto read.

В bounded read scope выполняется **один реальный native `owner.step(...learn=False)`**. На том же физическом тике сравниваем два вызова native `ca3_predict_next`: обычный по actual CA3 output и по восстановленному **source writer code** (certified Cauchy-Schwarz raw-input search с frozen threshold .75, margin .2, fraction .5). При отсутствии exact verified source либо outgoing evidence — explicit abstention, а не произвольный прогноз. Изменённый raw anchor, matrix, source или manifest отклоняются до тика. Scope временный, bounded64 source rows, не proof checkpoint persistence.

## Фактический matched experiment

Fresh seeds109/113/127, 8 trajectories ×4 writer events, с физическими gaps, включая длинные вне max32. Каждая рука fixed/decay/sham: 312 actual native learning-plan ticks +120 actual noisy/raw novel read ticks по 3 seed; суммарно 936 training-plan +360 read ticks, embedded hippocampus, не full Life. Actual auto/assoc writer identity exact across arms. Сравнение происходит на **одном и том же read tick**, без второго физического read. Верхние target rows используются исключительно для независимой офлайн оценки; predictor получает только source code.

| Arm | Actual ordinary noisy CA3 next top1 /48 eligible | Attested-source native prediction top1 /48 | Eligible admitted | Outside/terminal/novel admitted /72 | Correct actual source /96 |
|---|---:|---:|---:|---:|---:|
| fixed | 3 | **44** | 48 | **0** | 96 |
| decay | 3 | **44** | 48 | **0** | 96 |
| sham wrong trajectory | 3 | 0 | 0 | **0** | 96 |

**Положительный ограниченный результат**: 44/48 native next identities с восстановленным действительным исходным code, 0/72 unsupported prediction admissions, 0/24 random novel source matches per arm. Это улучшение диагностического explicit source-mediated path, а не исправление самого native auto-completion, не learned semantic generalization. 4 admitted eligible prediction ошибки остаются. Fixed/decay равны на этом плане; отдельного подтверждения преимущества decay нет. Sham correct raw source не может подменить actual witnessed outgoing link. Certificate search 97 exact cosine /3840 exhaustive candidate pairs +3840 bounds per arm. Cost: raw/source FP32 payload 73728 B +9216 B derived index per arm across 3 fixtures; not full accounted or latency. No new physical tick for second native prediction (algebraic readout).

Independent audit пересчитал каждую actual FP32 W update, manifest hash (raw source capture and current native matrix digest), actual deterministic raw input checks, full cosine ranking, native prediction bits for both actual source/current cue, expected gate decisions. Source SHA 88dd67d618dae649fdf0500edbc1b4d28f467fb45e17a4e19b2d7d9a78884031. Raw [gzip](cam_phase46_native_gap_source_cue_2026-12-28.json.gz) SHA 66b07efa3016f33b6ce1506a129d12f03d85cc27953702dc0ec3dd91adc26599; independent [audit](cam_phase46_native_gap_source_cue_audit_2026-12-28.json) SHA 49794f5131b8d5275c2958adcbfd7db1b5fccf071f5bc8da119efc8febac6551.

## Research

- [2026 adaptive hippocampal predictions and prediction errors](https://pubmed.ncbi.nlm.nih.gov/42421586/) — CA3 prediction and CA1 gatekeeper distinction.
- [2026 sequential retrieval in input-driven Hopfield networks](https://arxiv.org/abs/2611.09995) — distinct fast associative state and slow transition-graph control; inspiration, not same architecture.
- [2026 discontinuous episode sequence learning](https://www.nature.com/articles/s42003-026-10064-8).
- [CA3 degraded input and DG separation](https://pubmed.ncbi.nlm.nih.gov/24462102/); [human holistic CA3 pattern completion](https://pubmed.ncbi.nlm.nih.gov/31405925/).
- [Adaptive Hopfield, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bdd5522a32b3a959a6d81fb6ddc1cb38-Abstract-Conference.html): fixed similarity not sufficient generally. This experiment uses conservative source certificate + actual link, not an unrestricted cosine guarantee for semantics.
- [CoMMA, 2026](https://aclanthology.org/2026.aacl-long.88/) — explicit conflict/abstention, no external LLM.

G3_tested=false; release_permitted=false.

Regression: CPU contracts + CAM 3315 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
