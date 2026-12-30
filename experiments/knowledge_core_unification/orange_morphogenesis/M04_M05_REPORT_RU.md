# M04–M05: единая регистрация опыта и generation-pinned читатель

**База** Orange M01–M03 `e1588e0f3dc9fc888856a79cac6a762e03733f1f`,
общая Wave14 `a56e3ca0a1846c2df9abd8711d2f4f2b23ca5679`.

## M04 — одна полномочная фактическая память, два вычислительных канала

`experience_owner.Owner`: detached reference для #113/#114. Одна
внешняя запись HKB и одно объявленное измерение сенсора 64D входят в
`Experience`. Реальная каноническая запись регистрируется в KnowledgeBody /
Typed Atlas. VASA Witness получает **тот же raw SHA существующего B pin**,
тот же group и наблюдаемый sensor view. Не используется predicted type,
answer ID или выход inference как источник факта. Каждый A source pin
должен существовать в историческом Atlas B, registry сравнивается полностью.
При актуальном A основанном на этих свидетельствах read вызывает реальные
компоненты VASA→HKB/Memory→frozen Program, включая M03 correlated branches.

Новая геометрия и журнал B сначала собраны в отдельных draft объектах;
весь joint owner публикуется одной заменой immutable архива после проверки
CAS и манифеста. Ошибка входа, группы, partitions или stale CAS не изменяет
ни один канал. Валидный B-only факт не блокируется тем, что геометрический
кандидат не прошёл калибровку (A no-op). Свежие приобретения ограничены
фиксированными scope/context/time/sensor anchor; одна и та же группа,
source, event/subject не может превратиться в независимый новый геометрический
пример через переименование или переход между fit/cal/contrast/protect.
Это консервативный admission; последующая requalification повторных
наблюдений того же субъекта требует отдельного механизма.

**Честная граница:** point64 и пакет поступают как объявленный внешним
источником envelope. Сочетание SHA и group не удостоверяет подлинность
сенсора и не доказывает независимость источников в реальном мире. Это
source-qualified synthetic reference, а не реализация реального ввода речи.
Geometry-only calibration source не становится подтверждённым фактом
без обычного Atlas quorum.

### Проверка

Два seed 2046/2048, независимые 64D geometry fit=72, cal=32, contrast=48.
На каждом 152 source receipts действительно зарегистрированы B и ровно
152 пина A совпали с B (304/304 в сумме). Дополнительные две свидетельские
записи held факта не входят в обучение A. Реальный frozen HKB law восстанавливает
правильный held ordered composition, затем при двух B-only исправлениях даёт
сначала contested, затем изменившийся вывод при неизменных Θ и A digest.
Старая receipt отклонена; два correlated branches также проходят через
общего владельца. Отзыв A training source отключает геометрический прогноз
(`stale_geometry`), но факт другого субъекта остаётся доступен из B.
После restore совпадает весь read frame. Подстроенный внешний SHA с
удалённым A/B pin манифестом отклоняется. Inferred write input, stale CAS,
перенос source/subject в calibration и переименование старого события
не публикуют staged B. При отсутствие contrast: 104 валидных B источника
сохранены, A не изменён.

Важное ограничение: отзыв одного из применённых A источников пока
консервативно делает *всю* геометрию данного owner stale. Нельзя автоматически
обновить chart при отсутствии исходных raw sensor views. Следующая большая
работа — выборочная requalification по lineage после correction/revoke,
с retention других областей и без повторной покупки независимости.

## M05 — компактный joint snapshot и строгий prepared reader

Первый холодный JSON+hex прототип занимал 339053/339019 B. AB02 использует
канонический JSON и ограниченный lossless DEFLaTE+SHA256; итог 92038/92008 B
(3.68x меньше, -72.85%). Не считать это уменьшением native RAM/энергии.
Архив включает источник B, A, манифест; при restore восстанавливается
история B, проверяются A registry, каждый исторический pin и canonical payload.
Проверка integrity не является внешней подписью.

`Owner.prepare` восстанавливает отдельный generation-pinned reader один
раз. Каждый последующий read до и после вычисления проверяет фактическую
версию owner, epoch/journal digest B, M generation bytes, catalog digest A
и текущие frozen laws (существующий HKB). Не хранит плоских ответов.
Не перечитывает заново полный joint-read только для serializing: использует
тот самый read frame из навигации. После любой новой source записи старый
Prepared отвергается, а не возвращает устаревшие ответы. Изменение его
собственного B также отвергается. Фактический B-only режим без A по-прежнему
возможен при stale_geometry.

| Seed | Cold read median | Prepared read median | Speedup | One-time prepare |
|---|---:|---:|---:|---:|
| 2046 | 130.27 ms | 27.50 ms | 4.74x | 95.06 ms |
| 2048 | 154.90 ms | 29.91 ms | 5.18x | 119.42 ms |

5 repeated matched reads each on same 154-source owner, entire read frame
equality, exact restore parity. Timing excludes physical spiking; archive
replay still cold and expensive. Raw/packed cold development baselines
are saved as experimental history, final code benchmark is
`EXPERIENCE_OWNER_RESULTS.json`. This does not claim general superiority
to flat memory or native performance. Generation-bound reuse of B/A and
HKB M is the tested improvement.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest experiments.knowledge_core_unification.orange_morphogenesis.test_experience_owner -v
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_experience_owner
```

All prior M01–M03 tests unchanged. M04/M05 test methods 2 with 2 independent
acquisition/correction/restore worlds and a separate atomic refusal panel.
No main modifications, no native activation.
