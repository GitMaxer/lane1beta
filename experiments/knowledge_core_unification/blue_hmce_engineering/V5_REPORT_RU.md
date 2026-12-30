# V5 — опциональный составной кандидат HMCE × UKC

## Что объединено
`candidate_v5.py` — интерфейс предложения геометрии, а не патч живого Flat. По умолчанию выключен. `CandidateConfig(enabled=True, allow_shared_fallback=False)` строгий; shared fallback включается отдельно. `observe_window(rows, window, revoke=...)` транзакционно принимает только точные V4 FIT/CAL source bytes, revision, split и остальное извлекает parser. Для каждого затронутого контекста в каждом окне ≥2 независимых ref-pair families FIT и CAL; любой ref закреплён за одним split пожизненно, повтор raw даже под другим ID не даёт нового голоса, ревизия заменяет живой источник, revocation обновляет support. В случае ошибки кандидат не меняется. V2 route теперь зависит только от буквального situation, не вопроса. V2 отдельно требует два независимых source windows для допуска/смены локальной карты.

`transport(raw, base_query:float32[64], mode="candidate"|"norm_angle_sham"|"route_sham"|"stock")` возвращает immutable 64D receipt. Оба участника грамматики поступают в V1 через наблюдаемые ref-anchors, A/B и роль/контекст/траекторию. Индивидуальные anchors не переписываются. Две fixed signed-permutation binding в пределах блоков связывают их с грамматической ролью; средний вектор создаёт tangent к исходному native query. Роль **не выбирается по вопросу / teacher**. Равный угол .25 rad и норма у candidate и независимой signed permutation sham (sham — контроль геометрии, не доказательство семантики). При вырожденном candidate tangent обе arms проходят stock; rare sham tangent degeneration имеет явный fallback. Wrong-route sham доступен только при квалифицированной другой chart, где известны те же ref; отдельно считать availability, не смешивать с matched norm-angle control. Unknown grammar, неоднозначный ref, неизвестный literal situation, ref без live support, отозванный/superseded raw, quarantined chart, недостаточная независимая поддержка, строгий режим без qualified local chart → точные stock bytes. Known route с shared fallback разрешён **только** при явном opt-in и live FIT/CAL source families; это V1 geometry arms, не квалификация локальной V2 карты.

V3 write direction отдельна от query transport. `attach_credit(basis)` требует archived-native evidence label и точное совпадение bytes/revision/split/факторов с текущей V5 FIT/CAL ledger, лишь onset position0, пороги не слабее V3 prereg defaults, ограниченный rank/budget, и повторно строит весь базис из исходных witness bytes, сверяя матрицы/qualification. Не принимает synthetic, не импортирует произвольные snapshot coefficients. Важно: native runner должен независимо подтвердить physical read bytes+owner, label archived_native сам по себе не аттестация физического происхождения. Вариант `propose_credit(w,factor,mode,guard=...)` допускает только квалифицированный CAL factor, enrolled FIT source exact revision, known factor value; CAL/held не дают write authority. Unqualified/read unknown/stale → неизменный read. Margin guard только отдельная V3 абляция. При любой новой geometry window старый V3 fit аннулируется. Никакого native W write данный модуль не выполняет.

`snapshot()/verify_snapshot()` — точные coefficient bytes+SHA V1/V2/global controls, V3 если attached, configuration/ledger/revision digest, bindings, support, and candidate receipt digest. Detached only, execution_permitted=false; reject изменённую матрицу даже с пересчитанным внешним SHA. Actual allocated FP64 map bytes, current contextual selected map bytes, actually applied map union bytes (per receipt), separate V3 qualified active/all allocated, and binding/sham arrays separate; это не RAM процесса/Python overhead.

## Измеренные значения
11/11 CPU unit tests 4.254s, включая strict/default stock, unknown valid context, ref/alias/role anchor invariance, exact norm-angle matched sham, transactional group leak and duplicated raw, two-window renewal/revoke, snapshot tamper and byte accounting, V3 synthetic rejection/unqualified abstention/qualified **mock payload** path. Mock physical-labelled fixtures исключительно unit tests, не native receipts.

Fresh detached `audit_v5.py` 3 seeds 3643/3659/3671 × A/B =6 worlds, каждый 96 FIT/CAL source rows order split на 2 независимых окна, плюс 64 unknown held и 32 composition eval-only, всего 1152 source cases ×3 arms =3456 64D proposal receipts. **Base query synthetic random, фиксирован по world; нет физических Flat read/тренировки.** 0/6 worlds admit local chart, 0/12 literal routes active after two windows. Это отрицательный результат для contextual benefit на данной crossed-panel geometry. Явно разрешённый shared fallback применился 768/768 known refs, 384/384 unseen ref questions exact stock в candidate and sham; никаких write и V3 basis attached. У matched 768 candidate/sham пары расхождения нормы ≤1.373e-7, отклонение от .25 rad ≤1.306e-8, все anchor receipts совпадают между matched arms. Не доказательство эффективности ни V1, ни V2.

| world | реально использованные shared FP64 bytes | все allocated experimental map bytes |
|---|---:|---:|
|3643 A|6208|50176|
|3643 B|6336|48384|
|3659 A|5280|30464|
|3659 B|5280|30464|
|3671 A|6336|46912|
|3671 B|6336|48960|

Дополнительно 3072 bytes fixed bindings and sham; credit 0 bytes. Общий ceiling selected adaptive 2048 coefficients (16384 bytes), фактическая shared reservation 1024 coefficients (8192 bytes), не смешивать с all control matrices. Explicit shared fallback получает меньший actual map budget, sham использует те же map allocations/active bytes. Snapshot 3643 A ~194 KiB JSON (не runtime storage), все 6 verification pass. 

## Как применить к native конкуренту
```python
m = CrossedCandidateV5(CandidateConfig(enabled=True, allow_shared_fallback=True, seed=3643))
m.observe_window([s for s in inventory('A') if s.split in ('fit','cal') and s.bits[0]==0], 0)
m.observe_window([s for s in inventory('A') if s.split in ('fit','cal') and s.bits[0]==1], 1)
receipt = m.transport(actual_source_bytes, actual_native_q_float32_64, 'candidate')
# caller independently verifies receipt in native owner scope; no implicit hook here
```
Для реального следующего этапа использовать фактический owner-bound source query, stock / exact matched sham, known-ref new compositions and known-relation paraphrases отдельно, unknown-ref source geometry/refusal only. B native training must qualify learned badge before testing retention and EOS. V3 не включать без фактических CAL independent read qualification. Кандидат пока исследовательский, не merge-ready core.

## Воспроизводимость 
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_candidate_v5.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_v5.py --out v5_integration_result.json --snapshot v5_snapshot_example.json
sha256sum -c V5_SHA256SUMS
```
