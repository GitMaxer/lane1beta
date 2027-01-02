# NKB3 × BLUE — точный diagnostic boundary и независимый аудит plasticity

Source `3cc645e23753860629d31004186017ea1bd9859e` из multidimensional, Blue reference `4249c53230af3f932771e55227c2cc49b40412db` (последняя Blue исследовательская база `3ea5393`). Exact NKB3 module blob `08c9ce7d20f18f20272ee3eea2ef05066d00c931`, aggregate blob `7a593d4b92afe29be22111183618072aaa41d380`. Runtime source pins aa05ed1 unchanged; код NKB3 использует единственный authority-owned NKB2GeometryPort. Новая Blue обёртка `nkb3_blue_diagnostics.observe` поддерживает тот же собственный опубликованный physical bridge callback, не принимает произвольный callback, проверяет 5 exact source pins, всегда diagnostic only, never dispatch or learn. Если сменился source, прекращает работу до review. Это программная защита integrity, не sandbox из произвольного доверенного Python процесса.

7 новых contract tests + 6 уже существовавших Blue bridge tests успешно исполнены (13/13). Использованы точные six fixture blobs и actual NKB3 code, а не mock implementation; сопоставлен `NKB2GeometryPort.open` → actual RoleProtocol admission, no forged dormant role, original source, stale/mismatched weights refusal, missing frame explicit no action. Synthetic fixture events, ноль новых физических тиков. Не претендует на квалификацию нового native receiver. Никаких копий HKB или lexical chart.

## Independent public aggregate audit

Новый [NKB3 report](https://github.com/GitMaxer/lane1beta/blob/3cc645e23753860629d31004186017ea1bd9859e/experiments/knowledge_core_unification/nkb3_unified/REPORT_RU.md) подтверждает явное влияние geometry на native synaptic changes: fresh 496 ticks, 48/48 actual dose matches, zero correct free/old responses all arms. Cold pilot 348 ticks: pretraining chart-on 4/4 (известный ранее qualified chart), carrier-off 1/2; posttraining 0/2 typed, 0/2 chart-retention genuine/observe/sham, при правильном first token 2/2 и natural EOS на каждой руке. Это не готовый автономный receiver; private bundle не запрашиваем, upstream training не повторяем.

Аудит `aggregate_credit_audit.py` группирует фактически опубликованные per-tensor update counts и L2 по 2 fresh owners ×3 arms и отдельному cold owner ×3 arms. Во всех 9 arms: **6/19 представленных тензоров остаются без изменений**: fast recurrent, dendritic `w_apical_gate`, `w_branch_cascade` в обеих зонах. Dendritic `w_syn` меняется по 64 элемента в каждой зоне (128 суммарно). SLL projector меняет ≈25.91–25.92 млн элементов (≈99.837–99.839% всех changed elements среди представленных тензоров); доля squared L2 ≈87.41–87.46% fresh, 48.13–48.16% cold. Разные размеры тензоров: доли counts не говорят о степени изменения обучаемых параметров, доли squared L2 не означают causal blame. Тот факт, что apical gate/cascade не обновились, не означает отсутствия их физической активности. Сравнение не локализует единственную причину забывания. Однако это сильный повод **при следующем допущенном owner** разделить обучение onset/continuation, local D1–D7/apical credit и глобальные SLL обновления, защищая старый смысловой выбор/EOS при equal actual exposure; не просто усиливать geometry signal.

Все 9 arms, including negatives и отдельный cold owner сохранены в `aggregate_credit_audit.json`; ни одного приватного checkpoint, параметра или журнала. `main`, shared и HKB Ultimate не меняются.

## Воспроизведение
```
P=experiments/knowledge_core_unification
Q=$P/blue_conserved_synaptic_readout/contract
PREV=$P/blue_adaptive_synaptic_readout
export PYTHONPATH="$PWD:$PWD/$PREV/bridge:$PWD/$PREV/role_window:$PWD/$PREV/temporal_relational:$PWD/$Q"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
python "$Q/aggregate_credit_audit.py" "$P/nkb3_unified/aggregate.json" --output /tmp/aggregate_credit_audit.json
```
