# P390 — scoped raw page decode sharing: убрать повторную проверку и decode, не источник доказательства
Detached RawAddressSession выдаётся только из текущего exact Issued, полного owner/source guard и content validation. Захватывает immutable pages/slot addresses/key-mask-proof/signal references, одну эпоху, generation, owner, policy и source directory. Не меняет stock HybridMemory/BodyInterface и не monkeypatch runtime: отдельный read-only view с exact ReadFrame format. Каждый address по-прежнему проверяет актуальный factual source, Slot.from_facts и соответствие decoded geometry; source guard/policy/page snapshot до/после. Один unbind на посещённую страницу в пределах batch, final complete issued/content validation перед возвратом всех rows; corruption/epoch change → ноль частичных receipts, очистка cache. Single-writer frozen object contract, не доказательство защиты от произвольной конкурентной modify-and-restore атаки. Никакого persistent decoded M.
 
7/7 focused checks: stock exact ReadFrame, complete composition lifecycle exact, сильный same-session flat control, stale source update, corrupted page до и во время session, corrupted slot proof; full preflight/final source state refusal. Повторены те же три независимо сгенерированные alias graphs 24/48/96 roots ×2 widths ×2 phases, не новые источники для научного denominator. 744/744 exact full raw-hybrid route receipts vs uncached/stock batch HKB и 744/744 exact flat receipts в обоих измерениях, все 652 positive/92 refusal semantic parity. 0 физических ticks.
 
Actual acquire+update calls across six width/source combinations:
| Work | Stock composition batch hybrid | Raw page session |
|---|---:|---:|
|Page unbind calls|1558|68|
|Full memory content validation calls|5454|24 (2/session)|
|Addressed live source geometry/fact checks|1558|1558|
 
Таким образом ~95.6% decode и ~99.6% full-digest calls удалены без снятия per-address source equality check. Максимум ephemeral decoded fields170, facet rows390 на session; не полная RAM и не вторая постоянная память. 
   
Own-process CPU median acquisition, three rotated method-order repetitions (parallel independent native tasks):
|Roots|D|stock batch hybrid ms|raw page ms|speedup|
|---:|---:|---:|---:|---:|
|24|256|266.07|60.55|4.39×|
|24|512|369.66|68.34|5.41×|
|48|256|804.79|120.89|6.66×|
|48|512|1101.07|118.05|9.33×|
|96|256|1591.85|185.11|8.60×|
|96|512|3719.02|211.93|17.55×|
 
Первый raw hybrid быстрее прежнего flat reference на больших путях, но это **не fair claim**: прежний flat repeatedly paid full HKB content checks. Поэтому проведён отдельный более сильный контроль с тем же bounded issued validation budget для exact-flat same-index/eager graph, никакого page unbind. Снова 744/744 full exact receipts/semantic parity. CPU median:
|Roots|D|raw hybrid ms|raw exact-index flat ms|raw exact-eager flat ms|
|---:|---:|---:|---:|---:|
|24|256|52.09|24.03|25.47|
|24|512|52.48|23.36|25.27|
|48|256|141.87|52.74|70.90|
|48|512|98.79|43.36|43.95|
|96|256|198.71|85.90|97.32|
|96|512|211.53|84.43|92.28|
 
Strong same-session exact-index flat остаётся **2.17–2.69× быстрее** raw hybrid в этом sparse authored domain, вместо 4.97–9.42× gap предыдущего stock batch. Standalone flat source ledger вообще может избегать hybrid content validation, поэтому нет заявления HD превосходства. Raw page sharing — качественная оптимизация exact HKB candidate, уменьшающая redundant compute, сохранение proof/semantic behavior. Стоимость decode может зависеть от ширины, заполненности, структуры источников и adjacency. Evidence raw-page-session-scale.json + raw-strong-flat-scale.json. Не runtime admission, не GPU или native measured speedup.
