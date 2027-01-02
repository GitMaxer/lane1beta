# N6 — барьер различительного stock-обучения локализован в CA3, G16 не был активирован

**No-go** для нативного семантического GOA на данном протоколе. На шести новых владельцах не найдено ни одного естественно завершённого правильного непустого ответа после обучения, а не только пары различных правильных ответов. Результат локализует отдельный фундаментальный барьер, не устраняется изменением геометрического поиска GOA или оптимизацией физической дозы в пост-CA3 порте.

## Аудит ранее известных протоколов

Проверено 9 открытых файлов прежнего исследования (`PRIOR_AUDIT.json`, привязка git blob). HMCE wave3 true stock GPT-2 на двух seed даёт 0/24 полных A/B ответов. P390 Default30 даёт 62/81 complete, но обучение использовало detached HMT12 fallback и ни один из 3 seed не прошёл строгий old9+A9 admission. Blue V17 A192 24/24 в экспериментально активном source scope, протокол V17f не является завершённой stock-only B ретенцией; прежняя private donor qualification недоступна. Ordered recall использует focused documentary source scope; `native_full_vocab_retention.py` — внешняя подгонка W при нативном свободном чтении; HDC223 — активная HDC геометрия; Orange context различает cold failure и controlled source fixture. Ни один результат нельзя перенести в независимый чистый stock-базис. Выбран фиксированный доступный A→B протокол, без новых обучающих трюков.

## Независимый эксперимент

Точный актуальный исходный pin `427fae95b32b3f873c426a2949126a7c988714be`; 22 SHA-проверенных файлов (1 неизменённый N4 протокол, отдельно обозначены 3 import-only). Seed 13211/13213/13217, 6 owner instances, 3 независимые начальные W; 3/3 равные W в паре одного seed. VSA/классная схема общая (три случайных codebook по совпадению все [6,7], не доказательство переноса label mapping). Tiny fixture 2×32, 9 полностью зарегистрированных токенов; это не весь GPT-2 и не полномасштабный Lane 1. `adaptive4` штатный adaptive flag, `full4` исходная фиксированная конфигурация; оба max4, одинаковая экспозиция, **не** равное физическое время. 60 штатных уроков A/B, 120 действительных teacher-позиций, 54/120 событий и 54 stock updates. 18/18 независимых stock observer parity; точный rollback state/W/RNG всех считываний.

| Native arm (3 owners) | Cold positive / queries | A positive / queries | A eventful empty EOS | B positive / queries | B no_mesh_event | Teacher eventful / positions | Реальные тики incl. parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| adaptive4 | 0/12 | 0/12 | 12 | 0/24 | 24 | 27/60 | 594 |
| full4 | 0/12 | 0/12 | 12 | 0/24 | 24 | 27/60 | 722 |

У full4 cold 8/12 непустых нецелевых ответов с `token_budget`, 4/12 empty EOS; ни одного правильного. Все 24 после A имеют реальное начало mesh/spikes и сразу EOS без целевого содержания. Все 48 после B физически eventless в первой позиции. Предопределённый допуск 0/6: ни двух различных правильных меток, ни положительной ретенции; **0 GOA/HKB вмешательств**. Всего 96 первичных свободных ответов и 18 отдельных контрольных observer запусков, 1,316 физических тиков.

## Первое место потери различимости — actual CA3 cleanup

- Cold 24/24 пар разных target внутри owner имеют различные raw input, CA3 cleanup и presented input. В full4 cold 12/12 пар eventful с различными decoder features и полными score rows (даже при некоторых одинаковых физических кадрах). Значит, источник и начальная сеть не обязаны быть константой.
- Уже на **втором уроке 6/6** владельцев: новый raw input и другая целевая метка, actual cleanup выбирает pole0 с reported resonance .4304 и тем же cleaned SHA, что у первого урока. Первый урок pole=-1, no-match; уроки 2..10 продолжают один и тот же cleaned SHA. Никакого вмешательства в выбор/порог не было.
- После A **24/24 противоположных target пар** в фактически eventful ответах имеют отличный raw input, но совершенно одинаковые actual CA3 cleanup, post-decoder query, предъявленный вход, наблюдаемые кадры, raw и decoder features, полные native score rows. Ожидаемые target margin отрицательны −.087…−.415; EOS побеждает. Это первая наблюдаемая коллизия ещё до пост-CA3 port; невозможно отнести её к G16, которое не вызывалось.
- После B 96/96 противоположных target пар имеют одинаковые cleaned query, presented input, кадры, features и score SHA, но все 48 запросов физически eventless. Не смешивать с предыдущими eventful коллизиями: потеря доступности событий образует дополнительный барьер.

Проверки SHA фиксируют наблюдаемую цепочку и место потери различимости, но не доказывают уникальную причину раннего EOS или позднего отсутствия событий. Не изменять CA3 пороги, не форсировать spike или readout, не лечить отсутствие нативного различительного навыка повышением дозы GOA. Не повторять маленький stock-A/B лишь на большем числе произвольных seed: общий второй-урочный механизм уже воспроизводится в 6/6. Следующее отдельное исследование должно получить заранее независимую positive discriminative stock основу с квалифицированным различением CA3 на допустимой нативной задаче, иначе оставаться на компонентной геометрии и физическом интерфейсе. В этой ветке никакого вмешательства в нативную физиологию или HKB.

## Воспроизведение

```
for seed in 13211 13213 13217; do
  for arm in adaptive4 full4; do
    python -m experiments.knowledge_core_unification.goa_orange_native_discriminative.study --seed "$seed" --arm "$arm" > "$seed-$arm.json"
  done
done
python -m experiments.knowledge_core_unification.goa_orange_native_discriminative.aggregate 132*-*.json
python -m pytest -q experiments/knowledge_core_unification/goa_orange_native_discriminative/test_study.py
```

CPU Torch 2.8.0, single thread per owner. `RESULTS.json.gz` хранит полные исходные наблюдения, `SUMMARY.json` содержит по-owner и общие подсчёты и фактические CA3 training rows, `SOURCE_PINS.json` и `PRIOR_AUDIT.json` удостоверяют данные. Нативный runtime/HKB не изменены.
Контрактные регрессии N1/N2/N4/N5/N6: 32/32 pytest.
