# Purple HKB: контракт будущей интеграции с Yellow и Blue
**Экспериментальный договор обмена, не включение в native runtime.** Ветка multidimensional-purple. Основной код: [FeatureContextCoordinator](../purple_hkb_multiview_contract_jan01/feature_context_coordinator.py), [source gate](../purple_hkb_persistent_sole_jan01/gate.py), [typed source interface](../purple_hkb_public_interface_jan01/interface.py). Все предложения требуют review общим ядром отдельно.

## 1. Владение пространством знания
- **M** — единственная числовая память источника на текущем cut и один authoritative source journal / Atlas. Не допускается скрытая вторая M в роутере, law, factor, consumer cache или guard. Независимый guard — внешнее владение своими фактическими доказательствами, weak lease фиксирует идентичность/версию, но не присоединяет другую M.
- **Θ** — оператор доступа (регистрация точного множества ячеек, локальные законы, роль/контекст, рекурсивные кандидаты). Модель может быть переобучена/снята без изменения фактического источника. Прогноз ≠ факт. Идеально попавший прогноз не записывается как observation.
- Идентичность знания составная: actual source event ID + роль + scope + контекст + feature + provenance. Совпадающая categorical cell сама по себе не доказывает тождество. Не допускается общий конфликт всех признаков из-за раздельно наблюдавшихся f8/f17.

## 2. Запись опыта
Coordinator.write(ops) принимает ограниченный tuple (1..64) только typed Write/ Revoke из source interface. Вызывающая сторона обязана независимо иметь подлинную source observation / revocation authority; численное совпадение, Yellow answer, Blue sensory suggestion, результат модели не создают новую authority.
- Проверяется фактическая версия receipt/source, journal CAS и текущий cut; retried write нельзя превращать в новый факт.
- Результат отражает source status, количество реально совершённых receipt mutations, отдельные статусы geometry/feature/scope/role. source_replayed=False — обязательный invariant. Бюджет geometry недостаточен ⇒ source может быть committed, geometry pending; это не неудавшаяся запись источника.
- Восстановление geometry — явный resume(budget=...), без повторного source mutation, сохраняет source epoch/directory. Не увеличивать лимит незаметно. 
- Selected membership revoke / transient ABA, guard source revision ⇒ закон sticky-retired. Возврат источника сам по себе не возвращает допуск. confirm_scope(i,guard) / confirm_local(guard) требуют актуальную независимую проверку и совпадение исходной semantic membership; иначе явный refit.
- Сбой optional derived view после commit ⇒ отделить совершённую запись от отказавшего доступа. Cold rebuild допустим, сохраняет фактический источник, но missed transition не сохраняет model authority; все затронутые optional capability требуют explicit requalification. Если view не восстанавливается, derived_unavailable и source/factor/role lanes продолжают показывать только актуально проверяемые доказательства.

## 3. Чтение и интерфейс потребителей
Python experiment adapter:
- issue(coordinator, reads, factors, local, paths, inputs) → canonical bytes целостного cross-colour envelope, не команда исполнения.
- receive(raw, coordinator, reads, factors, local, paths, inputs) → верификация exact recomputation (verified_separate_evidence_only / stale_or_wrong_cut / foreign_owner / invalid_or_unavailable).
- reads — source-addressed probe bytes; factors — typed FactorCue; local — (Request,8) tuples; paths — PathCue; inputs — bounded tuples (first actual event IDs, second actual event IDs, typed target predicate, optional asserted scope). Scope должен следовать из фактически квалифицированных receipt chains. Одна утверждённая подсказка scope не разрешает конкурирующие цепочки. Для акт. input search upstream отвечает за полноту предложенного набора event IDs, это не parser.
- Поля envelope: version, binding_owner, binding_source_cut=(epoch,generation,directory), evidence_sha256, body и lanes. SHA проверяет сериализацию, не истинность сам по себе. Receiver пересчитывает proof на текущем source/guard cut.
- Source/guard revalidation после подготовки и сериализации; это fail-closed current verification, не обещание глобальной потокобезопасности всех native producers.

| Потребитель | Выход | Запрещённое превращение |
|---|---|---|
| Blue | observed_geometry при реальной актуальной source measurement; hypothetical_geometry, competing_hypothetical_geometry или unavailable_geometry для prediction/refusal; отдельный ordinal только для actual observation | Нельзя записать гипотезу как сенсорный факт, подменить реальное физическое событие или интерпретировать confidence как калиброванную вероятность |
| Yellow | addressed_source_reference, factor_resonance, role_pair_path_resonance, feature_local_reference, actual_receipt_scope_reference; явные competing candidate paths | Нельзя автоматически выбирать токен, logits, EOS, действие или усреднять несовместимые пути |
| Controller / caller | uncertainty, source/geometry status, exact alternative count, feature masks, empirical calibration residual, score/margin отдельными полями | Нельзя читать empirical score как вероятность истины, доступ как право записи, source qualification как доказательство native speech |

Поля answer/token_id/logit/physical_state остаются None, source_authority=False и execution_permitted=False в frame; эти границы сознательно разделяют source fact, адрес, модель, физический ответ и действие. При неоднозначности все разные обоснованные кандидаты сохраняются отдельно, выбранного нет. При недостаточном бюджете/guard/fit, pending/unknown/conflict/retired — честный отказ.

## 4. Порядок будущего внедрения
1. Сначала review на текущем common: exact source-cut и scoped per-feature collision identity, source-only write/restore, source epoch ABA и independent guard lifecycle. Сравнить обычный Tape и detached source view на одних receipts. Результат — не менять native defaults.
2. Добавить opt-in read adapter к Yellow/Blue; проверять отдельно реальные source observations, hypotheses, scope alternatives и physical events, не одно среднее значение. Сохранить flat baseline, old knowledge, negative control, natural EOS.
3. Подключать опциональные codecs/kernel только под измеренную ёмкость/compute. W44 exact bitplanes/W48 adic8/W51 C99 — conditional same-geometry capacity/acceleration; W52 automatic hot/cold recoding NO-GO по total wall. TT/MPS и W36/W38 write/guard optimization отдельные модели, общий ≤4KiB cap ещё не доказан.
4. Нативное включение только после независимого допуска ≥3 класса с корректным природным onset/continuation/EOS и проверкой старых/новых отрицательных запросов. Реальный binary local HKB positive, но strict triadic source 0/32: сейчас это приоритет, не масштабировать GPU на непроверенный механизм.

## Проверка
См. FEATURE_CONTEXT_RU.md (real authored HKB worlds; не native), cross_review/ (7 real source-bound bugs reproduced & repaired), 3 exposed source-CAS failure cases; NATIVE_CYCLE_FINAL_RU.md отдельно. Запуск воспроизведения через purple_hkb_repro_jan01.repro feature-context test / feature-context bench --output NEW_DIR / feature-context-crash bench --output NEW_DIR. 
