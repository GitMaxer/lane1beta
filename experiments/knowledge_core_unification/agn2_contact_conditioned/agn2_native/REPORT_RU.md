# AGN-2 — физическое рабочее окно: .1 vs 1.0 model capacitance

## Scope and controls

Используется фактический текущий 260-file runtime `c2d738dc179d8250ae8279f18220e4b5937a0f83`, tree `429759d639e5603579de767423b84b013635c527` (прежняя проверка всех 260 Git blob, 0 mismatch), exact AGN-1 `8325e886c05e8b71e3806da6f34b66c3790f7a7e` (`native_adapter.py` blob 73d637a89141727eb870f274f71794e9810cc514, `native_audit.py` 7f643658faab51feb8297250f01ca27dc741b7d1). HMT14 `fixture.py` exact upstream blob 05d03b8dfe268cb4f29e0f6908a87f3755b60d87. **Фактический интегрированный Flat** 2×32, 7×64 logical lanes→64 physical contacts→7 raw projections. Не HKB, не SLL, не декодер. CPU torch 2.16; GPU/Colab не использованы. Основные файлы ядра и defaults не меняются.

Две новые seed 17903/17909, два operating points: HMT14 tiny research fixture с `c_m=.1` и тот же disposable owner со стандартным `USNeuronCfg.c_m=1.`. Остальные параметры, source chart и native W не меняются. Оба режима сохраняют исходную deterministic настройку fixture (`stochastic=False`). Вторая точка — controlled capacitance ablation в той же маленькой реальной системе, **не** полноразмерный production owner. В прежнем Blue 2d5a19d показана точная коллизия 64→7; здесь не повторяем detached toy. Использован точный штатный AGN1 `BranchAdapter` и штатный `_actual_tick`→`life.present_fast`, один физический тик без новых проходов. Полные 7 логических lanes, cap32 actual contacts и relative dose≤.25 как upstream. Native direct sensory HMT source; author-declared role addresses и одинаковый неупорядоченный cue у зеркальных пар, не автономный смысловой parser. Только cold-anchor окна из трёх обычных фиксированных физических тиков (upstream TEST_TICKS), восемь независимых HELD комбинаций на owner/point, rollback exact. Не увеличиваем окно, не подгоняем threshold/current, не обучаем receiver/overlay и не вызываем language loop.

Четыре arms: stock (без AGN hook), disabled (штатный AGN1 hook без добавления), flat (контактный pooled control), typed (branch-local geometry). Фиксация реальной raw `[B,7]` projection, g_tree, g_ampa после native gain/route, g_rec, g_nmda и итогового basal непосредственно в настоящих локальных переменных оригинального `DendriticTree.step` и `Column.step`. `phys_trace.py` через scoped Python trace, только exact owner/tree/pyr code, до hard comparator читаются фактические `v_s−theta_eff`, refr до декремента, ATP и реальные v_d/v_a; после опционального latch до reset читаются actual down mask и s. Проверено, что actual emitted mask соответствует comparator + refr + down и побитово совпадает с нативным zone-event `soma_spikes`, а branch state — с native adapter receipt. Никаких записей состояния, fail-closed при чужом trace/изменившихся маркерах. Raw тензоры после расчёта агрегатов не сохраняются.

## Results

384 фактических интегрированных тика в 4 панелях (96 каждого owner/point), 32 окна ×4 arms ×3 ticks. 32/32 stock/disabled exact по физиологии, source, route, ATP/ADO/load, emitted event и rollback; те же pinned веса. 192/192 typed-flat positive matched дозовых слотов, max abs L2 spread 1.026e-9, rel 5.448e-8 (strict declared tolerance abs2e-6 and rel1e-5, не claimed bitwise norm equality). Все routes и clocks совпали. В первых matched same-state call 64/64 positive slots. Диапазон фактической дозы typed .0069665–.0226417 (.1), .0069665–.0213469 (1.0), 32 actual contacts per active column/step. Stock/disabled 0 dose не считаем matched active comparator. Все 72/72 typed role-swap слота измеренно dose matched; аналогично flat 72/72. У всех 12 held role-swap пар одинаковый direct stock cue; **0/12** отличимых событийных пар во всех arms.

| Actual readout (stock, если не обозначено) | c_m=.1 | c_m=1.0 |
|---|---:|---:|
| Cell-slots |3072|3072|
| Refractory before comparator |2048|944|
| Raw supra |2336|1232|
| Supra but refractory |1312|288|
| Down blocked |0|0|
| Actual emitted spikes |1024|944|
| Open negative cell-slots |0|1184|
| Min positive open margin (mV) |32.7263|0.08484|
| Min negative open headroom (mV) |нет|0.07173|
| Mean negative open headroom (mV) |нет|9.02158|
| g_tree mean |7.12728|7.04245|
| g_ampa mean |7.19641|7.10707|
| v_d mean (mV) |−2.21643|−20.96595|
| Native ATP before comparator mean |.99711|.99833|
| Nonzero branch activity (D1–D7) |21504/21504|21504/21504|
| Native plateau positives |0|0|

Raw g_tree max 7.74309/7.74297, >7.5 456/3072 и 312/3072, ≥7.99 0 в обеих точках. Высокая нецентрированная проводимость, но не полный clip. Все arms сохраняют те же emitted counts и **индивидуальные** supra/refr/down/spike masks, не только общий счётчик. Физиологические пороги в правилах неизменны; небольшие реальные θ расхождения ниже обусловлены endogenous state trajectories.

| Direct typed vs flat, matched dose | c_m=.1 | c_m=1.0 |
|---|---:|---:|
| Raw7D, branch voltage, g_tree, g_ampa, basal, margin changed slots |96/96 each|96/96 each|
| Max raw branch Δ |.0116974|.0108364|
| Max branch voltage Δ (mV) |.128731|.119308|
| Max g_tree Δ |.0054321|.0058684|
| Max actual g_ampa/basal Δ |.0054283|.0058646|
| Max native v_d Δ (mV) |.0023038|.0119534|
| Max pre-latch comparator margin Δ (mV) |.0014343|.0041771|
| Max endogenous threshold Δ (mV) |.0000038|.0000076|
| Open negative moved toward threshold |0|427|
| Such movement insufficient |0|427|
| Actual changed supra/spike/plateau identity |0/0/0|0/0/0|

Recurrence/apical are not the cause on this point: actual g_nmda exactly unchanged (192/192), g_rec max difference 1.19e-7 only in 3 standard slots; v_a max difference 1.53e-5 mV. No claim FF/HKB/CA3 absent generally, only direct comparison. The standard c_m expands the physical dynamic range: open negative cells become available and actual margin perturbation grows ~2.91× vs tiny max, but min negative headroom in flat control .070919mV remains ~17× larger than maximal margin perturbation .004177mV; all 427 actually upward movements insufficient. Tiny point is mainly suprathreshold/refractory event saturation, not meaningful sensitivity benchmark. Both points have no down latch observed and ATP near1, so energy blocking not supported in these sessions. No plateaus despite all branch activity; no learning here, so not proof of NKB training cause.

Normalized ATP/ADO and time receipts: summed stock ATP drop .0732922/.0719092, ADO rise .1462486/.1434942 across 48 ticks per arm/point; typed .0732922/.0719091 and .1462486/.1434939. These are normalized physiology, not energy in joules. Traced actual physical wall times stock4.108s/4.152s; typed4.184s/4.196s across 48 ticks; concurrent CPU and Python tracing overhead included; **not** hardware speed benchmark. Complete per-arm totals and per-slot numeric deltas in aggregate JSONs.

## Decision and limits

NO-GO current AGN readout as native event-level role differentiation. Measured primary barriers: tiny .1 point leaves no accessible negative margins; restored native-c_m point reveals accessible headroom but actual AGN→AMPA→soma gain far below threshold-crossing distance. This is native causal localization under exact paired source/dose/clocks, not proof AGN fundamentally impossible. Prior 448→64→7 rank bottleneck still applies to fixed-W tree. It makes sense to examine phase-aware contact operator sensitivity across legitimate native states or endogenous branch dynamics with physiologically controlled operating points; do not artificially spike or adjust threshold. Neither large trained receiver, warm long-run physiology, Colab/GPU, SLL/free-generation/EOS, actual learning of semantic roles nor production default change qualified here. No new ticks inside each physical read window. No inference of semantic gain from analog deltas.

## Reproduction

Prerequisites: exact AGN source in `blue_contact_native/upstream/` (not publishing local copies), current 260 runtime and exact HMT14 fixture in the following paths. Source pins above. Commands from work root:

```bash
ROOT=$PWD
export PYTHONPATH=$ROOT:$ROOT/blue_wave_deps:$ROOT/blue_nkb3_test:$ROOT/blue_wave_checkout
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s agn2_native -p test_actual_agn2.py -v
for SEED in 17903 17909; do
  python agn2_native/actual_agn2.py --seed "$SEED" --cm .1 --output "agn2_native/${SEED}_tiny.json"
  python agn2_native/actual_agn2.py --seed "$SEED" --cm 1 --output "agn2_native/${SEED}_standard.json"
done
python agn2_native/verify_agn2.py agn2_native/17903_tiny.json agn2_native/17903_standard.json agn2_native/17909_tiny.json agn2_native/17909_standard.json --output agn2_native/METRICS.json
```

2/2 tests PASS (another 4 standalone native regression ticks not included in 384 experimental ticks). Four full panels exit0. Raw checkpoint, physical tensors and weights not published; aggregate receipts only. No `ziwago/` file modified, no Github writes from this experimental worker.
