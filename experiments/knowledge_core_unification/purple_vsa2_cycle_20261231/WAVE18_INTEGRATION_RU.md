# Wave18 · Purple: независимая интеграционная проверка ночного цикла

Донор `80a16c25d24a5901621531d70a8978aaf9b47413`, предыдущий Purple
`aa8fcd3c0f9d4bd4d15d0f889ae72a41576a95a6`, цель Wave17
`71b25377522fa0ae8b27dd7034582876d52f50f7` (общий предок Wave16
`635879821aae99caf09a74582ff2cbde66fcccaf`).
2024 новых пути именно этого цикла; 297 совпадающих общих файлов не
переносятся, шесть расхождений общего кода оставлены с Wave17 защитами.
477 исторически не принятых путей (52 каталога) до ночного цикла не
возвращаются: проверка импортов и ссылок в Python/shell/patch новых
каталогов не выявила зависимости от них. Нативный runtime/.github/default
не изменяются Purple-изменениями.

Все 2024 пути сохраняются как связный detached experiment/evidence
корпус, включая отрицательные контроли. Это не активация каждого
экспериментального метода. Разбор 617 Python, 895 JSON и 6 JSONL нового
диапазона прошёл, без NaN в JSON. Unit tests 84 passed, 2 optional skip
(P293 native patch-only), дополнительные четыре архивных проверки — 4/4.
Сохраняются точные исходные данные; при исправлении исходника оригинальные
raw результаты не объявляются повторно полученными.

## Наиболее важное из ночных результатов

- P332: по исходным final evaluation rows пересчитано old6/6, new8/8,
  held8/8, negative2/2 пусты с естественным EOS. 689 физических тиков.
  P335 независимый заранее квалифицированный owner: 775 тиков, итог
  old6/6, new8/8, held6/8, fresh12/12, oldfresh6/6, negative4/4.
  Два владельца — важный научный результат, не универсальная стабильность.
  P336, одинаковый конечный state, held8/8 против A=0 0/8,
  role-swap4/8, phase-swap0/8, все old6/6. P338 отчёт о полном повторе
  на том же owner подтверждает соответствующие отпечатки (не новый owner).
- P346: из исходных 44 evaluation rows пересчитаны 32/32 физических
  четырёхбитных кортежей + presence, 32/32 fresh correct learned EOS,
  old6/6, адаптер неактивен на old и unqualified, одна неподдержанная
  базовая реплика сохранена. Это external typed source / replay-trained
  readout, не новый самостоятельный parser и не online16 acqusition.
- P343: 19 активных колонок, 2,584 vs 6,432,896 bytes, 64/64 replay
  score rows exact и 115/115 rival update parity. P345 активный clipping
  у обычного FP32 нарушает побитовую parity; sorted canonical FP64 её
  восстанавливает в построенном тесте. Высокая occupancy снижает выигрыш.
- P328: M-only reversible response с frozen A/W/Theta; отдельные
  свидетельства и устойчивая старая группа нужны на иных владельцах.
- P161/P163, P229, P322: улучшения detached storage/search, не скорость
  организма. P322 hardened повтор: 60 003 точных запросов на каждой
  сравнимой реализации; 4k dict быстрее treap, 65k 11.736 s dict,
  4.393 s sharded, 2.024 s treap. Полный component lifecycle, не RSS/GPU.

## Усилены реальные проверяемые контуры

1. P344 source/alias projection: строгий диапазон GPT-2 BPE 0…50256 при
   наблюдении и при каноническом alias; finite score проверяется **до**
   clipping. До исправления конечные большие operands давали overflow,
   clip мог превратить его в уверенный ответ. Номинальный сценарий и
   изолированный конфликт role A / role B, OOV, bool, NaN, overflow
   проверены 3/3 в новом тесте. Отдельная наблюдательная власть и trusted
   pins остаются; P304 simple alias table не новый автономный M owner.
2. P318/P322: immutable COW и Merkle lifetime могли принимать вручную
   заменённый публичный dataclass с сохранённым generation digest и
   новым canonical bucket. Выпуск состояния теперь привязан к private
   construction, generation, точному объекту root/shards и digest;
   dataclasses.replace не является acquisition и отказывает. Проверки
   защищают обычную публичную реконструкцию доверенного Python процесса,
   не злоумышленника с доступом к приватной памяти. 5/5 focused contracts,
   hardened component lifecycle parity подтверждена заново.

## Что пока остаётся только исследовательским

- P194 действительно выявляет несовпадение актуальной scalable forward
  и local adjoint с нативной final population normalization. Точный
  patch-base Wave17 совпадает. Отдельный аудит: 13/28 текущих тестов
  против 26/28 patch, 2 FP32 finite-difference failure остаются; 36 FP64
  autograd comparisons max relative 3.69e-7. См.
  [отдельный отчёт](../purple_vsa2_population_patch_p194/WAVE18_REVIEW.md).
  Коррекция предложена и проверена, но не применена в нативной ветке:
  фиксированный runtime SHA всего ночного исследования и нерешённые
  тесты нельзя подменять.
- P337/338 owner-scoped experimental callbacks: transient WeakKeyDictionary,
  exact state/credit receipts на изученных случаях, но arbitrary callback
  exception может менять features/physical state до отказа, нет полной
  atomic rollback, durable checkpoint lifecycle или same-owner concurrency;
  не применяем эти .patch к общему runtime. P293 prerequisite likewise.
- P334 строгий independent old gate false, P341 tiny onset margin flips
  несмотря на сильный физический сигнал, P342 naive physiology rehearsal
  fail. P305 глобальный W no-go, P327 CE16 хуже structured PA, P340
  nuisance projection ломает полезную структуру. Не повышаем gains,
  не перекрываем EOS, не объявляем speech восстановленной.
- Все исторические отрицательные/контрольные архивы сохранены в новых
  пакетах только для воспроизводимости. Без исходного checkpoint не
  выдаём archival native data за собственный rerun. Нужны новые seed,
  корпуса, protected old margin, source authority, actual CUDA parity.
