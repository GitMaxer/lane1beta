# Wave15 — packed exact conditional ownership, изолированные capability и независимый rule guard

**Статус:** detached CPU research на действительных HKB/Atlas/Tape цепочках в синтетических мирах. Ни runtime/defaults/main/multidimensional не изменены. Это не нативный Ziwago, не обучение Θ и не превращение гипотезы в наблюдаемый факт.

## Два механизма под одним жёстким бюджетом

**Packed global bank.** Один base TT, conditional records в одном immutable bytes payload: 6 байт mask уровней, axis/support header, optional support levels, длина core, FP64 значения, 32-байтный receipt proof. Transient decode; нет retained Edit tuple, второго base, скрытого кэша фактов или рекурсивных старых Spec. До 12 records, но фактический retained law cap остаётся 4096 B, одновременно old/new ≤8192 B; целостность source roots и полный exact exterior прежних 2048 categorical cells проверяются так же, как Wave13. Exact compaction только после exhaustive equality. Контрольные full cold/warm, periodic exact, rule, nearest и exact sparse memo используют тот же бюджет и independent fit/cal. Numeric fit memo не является observed HKB fact.

**Domain-local shared-core capability.** Восемь фиксированных disjoint phase-half×context domains. Одна текущая packed TT модель, без отдельных старых Spec на каждый домен. Source/operator proofs вынесены из numeric records в упакованную таблицу 8×89 B; serial, status, fit/cal coverage, MAE/max, 32-byte exact receipt hash и 32-byte exact operator-output digest. Handle содержит только ссылку на gate, domain id и serial; старые handle references не хранят старые модели. Метаданные/handles входят в тот же 4 KiB model cap. Источник/tape общие, отдельно метируются.

- Единственный wrapper фактического TapeGate source commit автоматически пересчитывает точные domain receipt subsets из source-complete tape, не доверяя caller-defined touched cells. Изменившиеся domain proof инвалидируют соответствующий Handle, serial растёт; остальные Handle objects остаются теми же, а их operator hashes проверены по всем категориальным cells в их domain. Обход wrapper/неизвестный source token закрывает **все** handles. Последовательное source ABA не создаёт auto-revival даже если точный subset hash вернулся.
- Domain admission требует собственные ≥24 fit, ≥12 independent cal, покрытие всех допустимых уровней осей fixed domain, MAE≤.008,max≤.035. Local core edit на affected block проверяется на полном affected domain, а не только на удачном subset. Непричастные активные домены сохраняются точно, не приблизительно. Изменившийся или underpowered domain — отказ, никаких старых ответов до нового допуска. 
- Scope refusal в domain gate не обязан тратить ещё один numeric edit: инвалидация уже заблокировала доступ. Неиспользуемые stale numeric records могут удаляться только если доказана точная неизменность всех ещё доступных categorical outputs. Зафиксирован новый candidate только при допустимых old/new heap; при отсутствии безопасного fit сохраняются другие текущие Handle. Фокусированная актуальная source проверка: deliberately bloated exact-output candidate превышает4KiB, корректно отвергается, другое live Handle сохраняется точно, новое compact confirmation возвращает исходный домен без stale fallback. Это именно capacity guard test, не выданный обученный sparse memo.
- Новый detached read adapter выполняет обычный HKB fact priority, tombstone/unknown exception, exact actual prefix coordinate, проверку текущего source group overlap, пригодности Handle и actual HKB recovered fields. Только затем α hypothesis без уровня факта и без разрешения действия.
- Потоковый tournament финальной версии держит текущую модель, текущий best и один рассматриваемый candidate (в отличие от списка временных admitted candidates evaluator), не скрытые старые модели. Модельный temporary peak измеряется отдельно от source authority и transient numerical fitting. Оба механизма сохраняют hard retained cap, query/source authority отдельно описаны.

## Две независимые development траектории cumulative incompatibility

Fresh seeds 278201/278203, 9 stages каждый: шесть последовательно несовместимых phase-half×context условных закоренённых изменений (без удобного восстановления предыдущего патча), новый arbitrary role/context drift, global multi-core drift, global original-value ABA. 7028 actual source operations, independent full tape rebuild parity. Held truth обновлена только после всех policy selections. Object global и scheduled-exact действуют по предыдущей Wave13; packed и domain из одной актуальной source authority. 192 independent held-prefix/truth в каждом мире.

| Policy | max retained / edits | Actual near-exact emitted | Отказы |
|---|---:|---:|---:|
| Object global | 4008 B /3 | 1920/1920 | 1536 |
| Scheduled exact global | 4008 B /3 | 1920/1920 | 1536 |
| Packed global | 3779 B /7 | 3406/3406 | 50 |
| Domain-local shared-core | 3446 B /6 | 3359/3359 | 97 |

- При четвёртом несовместимом patch прежний object-bank не может вместить даже scope без нарушения cap, теряет всю capability до global restart; никакого stale output. Scheduled full exact не спасает локальное изменение. Packed сохраняет все шесть structured stages (6 edits3737 B), седьмой random scope помещается в3779 B. Domain gate аналогично шесть structured stages с 8/8 active (6 edits3446 B), семь независимых неизменённых Handle объектов на каждую локальную стадию.
- Random role/context: packed сохраняет166/168 известных exterior held; domain gate безопасно инвалидирует два затронутых **фиксированных** phase-half buckets, пруняет 2 недоступных stale numeric edits (4 edits3266 B), сохраняет 6 domains и146/141 held. Дополнительные20/27 отказов относительно packed — цена фиксированной гранулярности isolation, не преимущество по coverage. Удержаны 6 точных непричастных Handle objects на каждую random стадию.
- Global multi-core смена и восстановление: full TT снова выигрывает, 192/192 actual held в каждой глобальной стадии, old law/handles не оживают через ABA. Все источники продолжают хранить факты, даже когда law отсутствует.
- Development: старый evaluator мог временно держать несколько candidates, хотя operative cap проверялся per published State. Финальный streaming variant отдельно метирует temporary live model heap; результаты источников/fit не менялись ради held. Упаковка/изоляция не универсальная компрессия HKB source authority.

## Support challenge: 278207

Источник выбран до fit по известному support: fixed domain0 имеет cal11. Seven unaffected domains остаются активны, в domain0 отказ. Актуальный независимый author план из Wave14 добавил16 fit+16 cal, 192 actual receipt writes, exact ticket проверил все608/608 прежних Chain identities unchanged. После source admission/recalibration 8/8 domains активны, те же семь старых Handle objects остаются точными. 23/23 ранее отказанных held inside сейчас near-exact,169/169 exterior сохранены. Object global3779 B, packed3608 B, domain-local3534 B. Не понижали пороги, не видели held ответы при выборе. 

## Независимый guard для унаследованного rule17 (без refit)

Wave14 обнаружил, что seed277203 выбрал более компактный CP4 для rule17 и дал 174 приблизительных held предсказания (max field error .01810), хотя исходная cal gate пропускала. Сохранение его identity не должно означать безусловную новую авторизацию.

- Не изменяя исходный Spec, сформировать отдельный source owner, предварительно 16 dev+16 independent cal адресов **на каждый фиксированный domain** (256 новых chains, 1536 actual source receipts), distinct entities, author groups и disjoint train/cal/held coordinates. Выбор покрытия только на metadata до source авторства; правило oracle используется только fixture source authority. Source-derived α new dev/guard cal считываются из фактической HKB qualification, не fitted или held values.
- Заранее установлен ε=1e-6 для α (следовательно field max error ≤1e-6 при нормированном p), δ=.10, per-domain independent support min12/full axis support. Dev max≤ε и cal order statistic rank=ceil((n+1)*(1-δ)); при n16 это 16-я порядковая статистика (консервативный max). Это conditional guard с marginal exchangeability assumption per domain, **не** универсальная или одновременная гарантия. Ни одного held error для выбора порога, ни одного refit. Exact observed facts не зависят от guard.
- Seed277203 inherited CP4: 8/8 domains не прошли, все174/174 приблизительных provider hypotheses отказаны. Fresh seed278213 exact rule: все184/184 near-exact retained. Fresh seed278211: inherited rule был180/180 near-exact на held, но новая disjoint dev/cal нашла реальную α ошибку .02534 в одном domain; 14 иначе верных held консервативно отказаны, 166/166 retained exact. Это полезный отрицательный результат, не отладка на held.
- Совместный retained inherited+guard model heap3777–3846 B. Независимая guard source authority/tape **дополнительно** измерена в двух worlds: ~16.7 MB, raw source ~855.5 KB, materialized tape246 KB; source build1.63–1.77 s, guard eval3–9 ms. Не скрывать source corpus в 4 KiB model cap и не считать проверку бесплатной.
- Revoke guard source cal receipt → старый Guard stale, исходный inherited Law ещё current; reacquire exact same values at revision1 → semantic restored и новая provenance/token, старый Guard не оживает; явное повторное издание Guard совпадает с прежними dev/cal admission в 3/3 мирах. Spec тот же.

## Locked streaming финал 278205 и совокупный результат

Fresh seed278205, 9 stages, 3460 source operations. У fixed domain5 независимых cal всего 7/fit73; стартует с 7/8 usable capabilities. При третьем изменении этот домен остаётся недопущенным: packed global сохраняет scope-only; domain gate держит 7 других slots, без численного патча в неподтверждённой области. Random role/context инвалидирует ещё 2 domains, пять остаются current; global full fit возвращает семь, а восьмой по-прежнему underpowered. Это более консервативный domain gate, чем глобальный law, без снижения порога ради красивой цифры.

| Совокупно 3 мира, 27 stages, 5184 held requests per policy | Near-exact / emitted | Отказы | Max retained / records |
|---|---:|---:|---:|
| Object global | 2880/2880 | 2304 | 4008 B /3 |
| Scheduled exact | 2880/2880 | 2304 | 4008 B /3 |
| Packed global | 5012/5012 | 172 | 3779 B /7 |
| Domain-local | 4818/4818 | 366 | 3446 B /6 |

10,488 действительных source operations через общую authority (не умножать на policies). Packed и domain выбрали всего13,689,144 LS-equivalent work vs object13,932,144: object меньше локальных шагов, но дороже global cold restart. Это выбранные fit procedures; полный tournament перебирает несколько кандидатов. В locked evaluator live model heap old/best/current candidate max7714 B (shared objects counted once), ни одного неограниченного списка retained old Specs; global evaluator transient candidate law heap до5176 B object/4760 B packed. Actual held read (192×несколько признаков через HKB) median10.3/10.7/10.2 s object/packed/domain при смешанной CPU нагрузке; packing не приписывается end-to-end speedup. Полный domain-local source step включает recomputation source subset proofs; глобальные steps ~3.9 s locked. Exact source authority не уменьшена.

138 неизменённых действительных Handle objects с точным output digest на всех внешних categorical cells подтверждены в 27 stages, плюс 7 независимых handles в support challenge. На arbitrary drift inner ни одной перенесённой гипотезы; packed 479 известных exterior held сохранил, domain-local 410 (coarser isolation + underpowered initial domain). Object и scheduled-exact отсутствовали на этой стадии в трёх мирах. Ни одной неверной выданной feature8 гипотезы во всех cohorts.

## Воспроизводимость

Из корня репозитория (PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1):
- python -m unittest experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.test_domains
- python -m experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.bench 278205
- python -m experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.support
- python -m experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.rule_guard
- python -m experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.verify_results

4/4 focused packed/authority/cap regressions, включая exact ABA/bypass/oversize; integrated dependency suite 166/166. Source group overlap read использует непосредственно актуальный полный Tape group index, даже если локальная metadata cap вынудит отбросить дубликат group tuple (усиление после старта locked; на recorded trajectory cap group growth не сработал, group memberships те же). Верификатор raw результатов зелёный. Первые два мира до streaming improvement содержат те же retained-model gates, final fresh third дополнительно измеряет bounded tournament.

**Рекомендация:** packed global bank — эффективное exact ownership при 4 KiB, domain-local handles — сильный путь к локальной независимой жизнеспособности при исчерпании бюджета и источниковом конфликте. Не выбирать между ними только по среднему accuracy: coarse domain isolation теряет часть валидных ответов ради доказуемой независимости. Следующее: transferable structured representation law compression с независимо действительными target proofs (не импортировать чужие факты), передачей только core/operator prior, exact source pin/revoke, отдельным target cal/uncertainty и mismatched-source контроль. Не включать в default; нет реального Ziwago checkpoint/native EOS/GPU или универсального compression gain.
