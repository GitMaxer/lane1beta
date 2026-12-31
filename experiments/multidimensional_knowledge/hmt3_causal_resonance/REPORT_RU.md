# HMT-3 — Native Causal Resonance & Harmonic Credit Routing

**Статус:** реализован изолированный опциональный исследовательский контур.
Математический и синтетический аудит PASS; запуск нативного адаптера на Flat
и G3 ещё не подтверждён. Не активирует новые правила в production, не меняет
runtime/checkpoint, веса Cortex/Mesh, декодер, SDR-кодирование или HMT-2 по
умолчанию. Основание: HMT-2, commit
`0f57302a9748a0b22c1fe43751835779d49b0dc5`.

## Механизм

1. **Native receiver restriction.** Для каждого модуля имеется нативная
   матрица W_m размером 64×256 и ортонормированный базис B_m размером
   256×8 (четыре пары Fourier). Приёмник R_m = W_m B_m. Его 32 плоскости
   имеют размер 64×2; занимают 32 KiB в FP64. Не заменяем текущий 64D
   вектор гармоническими координатами; изменяем только дифференциал
   существующего языкового input seam. Остаток исходной проекции сохраняется
   в исходном cue. После изменения частот, проекции или адреса владельца
   необходимо построить новый приёмник и заново квалифицировать кредит.

2. **Executed transport decomposition.** Из соседних HMT-2 состояний и
   фактически исполненного step receipt выделяем для каждой плоскости
   d_h = (1-injection)*decay*(Rotate_s(h_prev)-h_prev).
   Новый HMT-2 state должен воспроизводиться из старого, исполненных
   scalar gains и ledger последнего source event. Только активная,
   реально применённая ротация даёт кандидата; gates closed / shift=0 /
   нулевой receiver не дают действий. d_x=R_(m,p)d_h, с явным cap.
   Это **условный прямой вклад при зафиксированных gain**, не полный
   HMT-2 контрфактуал (при иной ротации injection мог измениться).
   Изолированная плоскость не является самостоятельным точным SDR shift.

3. **Native paired response.** `organism/harmonic_native_probe.py` принимает
   actual Flat, текущий 64D cue после temporal codec, текущий physical tick,
   построенный из W текущего получателя приёмник и отдельный candidate.
   Гарантирует фиксированный бюджет полного dwell, одинаковый vocabulary,
   запрещает внешние callbacks; +/−δ ограничены относительной нормой
   и должны реально представляться float32. Выполняет четыре настоящих
   `SpikingLanguageLoop.step → IntegratedOrganism.present → Cortex/Mesh`
   с отключёнными обновлениями пластичности/Hippocampus и read-only
   prediction scope. Каждая ветвь из отдельного
   `evaluation_context(strict_content=True)`. Canonical native SHA включая
   runtime/RNG проверяется после каждого отката; внутри контекста
   хешируются начальный и итоговый состояния. Baseline и sham должны
   совпасть по каноническому состоянию, score, cue и event receipts.
   Target поступает только в отдельную функцию оценки, после четырёх
   наблюдений. Native capture требует эксклюзивный disposable core.
   Это исследование на pre-physiology input seam, а не прогон text-to-text.

4. **Event-gated credit.** Native frame: physical tick, active zones,
   raw source spike counts, final source per Mesh cell, activity,
   chemistry/routing snapshot digests. Учитывается именно
   `mesh_final_source`, не предварительный победитель. Раздельные исходы:
   unexposed, observed_silence, recurrence_only, no_local_delivery;
   route/phase/source switch — event_boundary. При отсутствии общей
   доставки от явно mapped zone на одном и том же tick нет локального
   кредита. Для консервативной квалификации весь режим финальных источников
   и экспозиции должен совпасть по четырём arms. Смена/связка ближайшего
   конкурента также блокирует directional credit.

   M(x)=score[target]-max(score[other registered token]).
   Odd=(M(+)-M(-))/2; curvature=(M(+)+M(-))/2-M(base).
   Требуем положительный выигрыш +δ, ухудшение −δ, odd >= min_gain
   и |curvature| <= curvature_ratio*|odd|. Конечная разность лишь
   эмпирический направленный response, не autograd и не доказательство
   медиаторной доли зоны. Переход через спайковый порог может быть полезен,
   но классифицируется отдельно, а не как локальный линейный кредит.

5. **Harmonic credit router.** Отдельные fit/held/protected panels
   (по умолчанию >=2 каждого, уникальные anchor SHA и source ID,
   прошлые source ticks). Raw trials переоцениваются по текущей политике.
   Кандидат принадлежит одной той же геометрии, владельцу, receiver,
   vocabulary и plane, с directional cosine >=.95 и norm ratio <=1.10
   одновременно в harmonic pair и native differential. Fit и held
   должны независимо квалифицировать выбранный target, защищённые примеры
   могут защищать и другие targets, проверяется +δ margin retention.
   Synthetic нельзя использовать для native admission.
   Выход: sparse mask [8,4], не более одного ненулевого элемента;
   минимальный положительный наблюдённый gain, а НЕ нижняя вероятностная
   граница переноса. При отказе точный ноль, при допуске
   `candidate_for_reprobe` (повторная проверка, не deploy).
   Нет суммирования независимо измеренных actions, нет прямых writes
   в synaptic weights. Identity receipts обеспечивают проверяемость
   согласованности, а не криптографическое удостоверение происхождения
   произвольных объектов Python. Истинное происхождение входных HMT-2
   событий остаётся контрактом вызывающего нативного сборщика.

## Воспроизводимые результаты

Команды из корня репозитория:

```bash
PYTHONPATH=.:tests python -m unittest discover -s tests -p test_native_causal_resonance.py -v
OPENBLAS_NUM_THREADS=1 python experiments/multidimensional_knowledge/hmt3_causal_resonance/audit.py
PYTHONPATH=.:tests python -m unittest discover -s tests -p test_harmonic_microzones.py -v
PYTHONPATH=.:tests python -m unittest discover -s tests -p test_adaptive_harmonic_morphogenesis.py -v
```

Контрактный аудит NumPy, 8 seeds, 256 isolated planes:
- max |Rδ − W(Bδ)| = 1.3322676295501878e−15;
- max остаток за пределами выбранной гармонической плоскости (L2) =
  2.318589867630015e−15;
- ошибка восстановления прямого HMT-2 транспорта = 0;
- 8/8 намеренно положительных синтетических response приняты;
  120/120 отрицательных/неопределённых response не получили positive credit;
- 8/8 синтетических admission → candidate_for_reprobe;
  32/32 adverse routing trials (held reversal, protected harm, reuse,
  mixing synthetic/native) отказаны.
- В линейной конструкции +0.05/−0.05 — заданный экспериментальный эффект,
  **не** измеренный gain языковой генерации.

Точный receipt: `receipt.json`. Юнит-тесты HMT-3: 10 PASS / 1 SKIP
(нативный PyTorch). HMT-1: 14 PASS / 1 SKIP. HMT-2: 11 PASS / 1 SKIP.
Среда NumPy 2.3.5, Python 3.12. PyTorch недоступен. Добавлен отдельный
small Flat integration test: реальный native driver, Cortex, Mesh, SLL,
CompositionalVSABPEEncoder, четыре rollback arms; в данной среде **не
запускался**. Fixture использует контролируемый plane candidate, не
утверждает нативное обучение HMT-2.

## Ограничения / следующий gate

- Нет новых нативных метрик, end-to-end language quality, CPU/GPU parity
  или подтверждённого G3 speedup. Хеширование runtime и строгий rollback
  дороги; четырёхрукавный контур предназначен для редких microprobes,
  не для выполнения на каждом токене.
- Экспозиция mapped zone не доказывает, что только она опосредовала эффект:
  R является плотной нативной проекцией, и chemistry/other zones могут
  участвовать в ответе. Need event-matched native cohorts and ablations.
- Фиксированный режим source tags консервативен и может отказать даже
  полезному изменению spike pattern. Это явная граница между local
  response и threshold transition.
- Перед включением любого действия: настоящий G3 16×1024, независимые
  controlled fit/held/protected cohorts из native token history, учёт
  eventless windows и recovery boundaries, проверка SHA/rollback и
  CPU/T4. Не менять текущую генерацию до этих результатов.
