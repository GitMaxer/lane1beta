# Wave21 — причинный перенос ревизии M через исторически освоенную физическую строку

**Кандидат прошёл первый same-owner causal gate**, seed11303, полный reference carrier, исходный runtime закреплён в Wave18/19 (HMT opt-in позже). Повтор нативного M0/M1/M2 воспроизвёл прежние 40→27→40 content+EOS; frozen owner digest фиксирован после 1620 teaching ticks. M1 source posterior фактически изменён через канонические HKB revisions (не целевой токен). Из 27 distinct M0 TRAIN source cues получены повторные actual selected CA3 row witnesses; 27/27 текущих физических копий банка совпали с их историческими SHA. Старые source pins остаются историческим доказательством **приобретённого чтения**, а не перезаписываются актуальным фактом M1.

`revision_retrieval.py`: в том же frozen W и физическом банке M1 query independently qualified. Если текущая source relation не изменилась — вмешательства нет. Если native selected historical row конфликтует (TV ≥0.5), разрешена ближайшая actual physical row среди исторически совместимых (TV ≤0.05); foreign, missing, ambiguous or stale rows refuse. Не подаётся токен, целевой индекс словаря, правильный ответ, EOS или учительский шаблон. Сравнение nearest выбирает по тому же физическому q и банку без source compatibility, derange1 имеет ту же процедуру/порог, но неверную source relation; все ветви frozen, free full-vocabulary.

| M1 intervention, affected 9 tuples ×2 forms | Content+EOS /18 | Обе формы /9 | Correct on M0-correct subgroup /14 | Protected physical receipt exact /36 | Actual routing changes /18 |
|---|---:|---:|---:|---:|---:|
| Baseline full |1|0|1|36|0|
| Qualified current M / historical bank |**11**|**3**|**10**|**36**|15|
| Nearest physical row |2|0|2|36|1|
| Deranged source |1|0|1|36|15|

Qualified изменил 15/18 rows при 15 actual conflicts, исправил 10 ответов, потерял 0 ранее правильных, оставил 26/36 ранее правильных непричастных неизменными. Source-independent raw query, W and full owner pin equal по всему read-only эксперименту. Фактических 4860 native CPU ticks, включая воспроизведение M0/M1/M2 и три control arms; exact entire state hash подтверждает отсутствие W записи, не отсутствие временных event ticks. В контроль deranged пришло больше EOS (16/18) при лишь 1 правильном содержании: доступность не равна знанию. Для affected qualified EOS13/18, content+EOS11, 3/9 обе формы; перенос ограничен, не полноценное решение.

Это причинно подтверждает, что исправленный факт M может перенаправить **уже освоенную физическую способность** к верному свободному ответу в том же замороженном организме. Не новая физическая строка обучения, не независимое смысловое открытие, не доказательство превосходства над оптимальным типизированным поиском (сам selector — source-qualified typed search over real CA3). Independent owner seed11317 (lens trained) с тем же порогом и matched controls запущен. При успехе пригоден как opt-in механизм согласования актуального M с историческим физическим чтением, не автоматическая активация в main.

Полный синтетический actual native rollout `wave21_revision_repair11303.json.xz`, SHA manifest, causal counts `wave21_revision_repair11303_summary.json`. Reproduce `python -m experiments.knowledge_core_unification.blue_wave19_context_source.wave21_native_revision --assets /path/to/assets --seed 11303 --mode full --repair --out run.json`, затем `analyze_revision_retrieval.py run.json --out summary.json`.
