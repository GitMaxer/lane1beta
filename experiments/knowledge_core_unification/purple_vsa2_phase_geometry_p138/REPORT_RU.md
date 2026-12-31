# P138 — где теряется содержание: до или после физического feature?

P132/P135 показали collapse к EOS, и простое уменьшение
EOS credit не вылечило acquisition. P138 повторил **4/4
native P135 arms полностью точно**, добавив только
read-only instrumentation actual SLL features (516D)
и полного native logits, ни одного нового score.
Повторные физические training/eval тики **1 323**,
две старые seed 10481/10487, stock/EOS25.
Train8 и held8 новых prompt families, onset/EOS
события отдельно. Диагностический ridge .1
обучен только на реальных eventful train features,
затем held. Никакого использования его для ответа.

| Stock held /16 content | Actual native top1 | Diagnostic full features | Afferent | History | Population |
|---|---:|---:|---:|---:|---:|
| 10481 +10487 | **0/16** | **15/16** | 16/16 | 16/16 | 6/16 |

В stock held phase (onset vs EOS) full diagnostic
26/27 eventful (5 eventless refused), history/transition
27/27. Actual stock native на onset выбирает не
содержание: median raw EOS-minus-content logits
4.94 и3.62 соответственно. Событие есть, физическое
представление **уже содержит различимую информацию**.
При этом median raw onset-between vs within
cosine не идеальна (межклассовое сходство даже выше
внутриклассового), грубая cosine сама не решает задачу.

EOS.25: seed10481 оставляет только 1/8 eventful held
onset, train не содержит всех классов, diagnostic
обоснованно отказывает. Seed10487 все 16 held phase
eventful, physical features позволяют диагностически
8/8 content и16/16 phase, но native onset2/8,
termination0/8. То есть уменьшение одного кредита
устраняет давление EOS, но не обеспечивает
условный content readout и stop.

**Граница:** маленькая авторская панель; ridge
является внешним диагностическим оценщиком, не
новым decoder и не доказательством самостоятельного
понимания. Отличительный сигнал на actual afferent/history
в этих конкретных выученных состояниях не потерян;
сильнейшая гипотеза теперь **локальный W projector,
конкуренция частых target rows и сопряжённая
representation drift**, а не мгновенная ширина D.
Следующий контроль — уже реализованный native
projector_optimizer=rmsprop (per-column squared-gradient
EMA) и существующие freeze flags, одинаковый native
trainer/physical events, не posthoc EOS mask.
Все feature/logit hashes и агрегаты, без сырых тензоров.
