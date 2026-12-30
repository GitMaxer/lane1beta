# P6 — независимая проверка G5b V7 на живом организме

**Финал:** seed3479, шесть полных native CPU arms, exact same pristine owner restore, 432 free panels, 576 уроков, 5760 физических train ticks, 1152 actual content/EOS writer receipts. Файл 345,925,748 байт, 7484 полных записей, SHA256 `5d65f9588c8eae8e0b9cfbdb2b6781a2330d6b398dcd852a22d89d07443f7550`. Terminal COMPLETE, elapsed 2959.706 s. Только один seed и малый CPU, не full-scale/GPU, не релиз.

## Источник, контроли, причинная граница

Воспроизведены точные source-only грамматика и BPE, 48 уникальных train route keys (FIT/CAL refs без пересечения), 32 независимые held формы. Учитель V7 — видимое свойство kind в исходном тексте (metal/wood, новые stone); это проверка переносимого правила запроса, **не приобретение скрытых компонентов**. 4 unknown refs без метки, исключены из accuracy. 48 actual source eligibility keyed/sham совпадают; 8/8 знакомых paraphrases eligible в обеих, остальные held вне карты. Дерранжировка48 ключей без совпадений; sham контролирует coverage, не является случайным отказом памяти. Одинаковая teacher schedule, 960 физических train ticks на arm. Actual CA3 write q/row, native trace и gated eligible index проверены отдельно от конечного ответа. Все 288 post cleanup positive poles имеют точное совпадение с возвращённым индексом (0 G2-type mismatch, не переносить G2 46/56 на эту реализацию).

| Arm | Exact /44 (post) | Native EOS /48 | Actual post ticks | CA3 rows / crossed route / crossed teacher | Scored writer /192 |
|---|---:|---:|---:|---:|---:|
| Stock | 20 | 48 | 406 | 24/24/8 | 179 |
| Keyed | 19 | 39 | 638 | 48/0/0 | 182 |
| Global adaptive | 20 | 48 | 478 | 96/0/0 | 177 |
| Combined | 20 | 48 | 478 | 96/0/0 | 177 |
| Combined angular sham | 20 | 48 | 475 | 96/0/0 | 176 |
| Route derangement sham | 20 | 40 | 618 | 48/0/0 | 182 |

Все 48 first-eventful на каждый arm. Keyed, route sham теряют часть continuation/EOS; ни одна реализация не превосходит stock + оба соответствующих контроля по native результату. Source address separation убирает row conflicts, но не обеспечивает приобретение правильного правила выбора ответа. Global/combined меняют все48 native read+score bytes относительно stock, при совпадении active route на всех96 aligned prep и162 aligned first ticks (+28 first ticks); angular sham меняет также route. Это физические корреляции, не доказательство причин readout.

## Actual SLL score collapse и физический read

Проверены raw bytes полного score (50,257 FP32) и actual 516D first read, source query/first physical input; реальные native teacher writer norm receipts по каждому wave, позиции, целевой категории. 24 metal/24 wood на wave, оба активно обучались (content scored по 22–24/24 на каждый target). Дополнительно из 1152 actual native_pair_credit position receipts для каждой teacher position проверен предсказанный токен до update (не detached). Во второй wave wood был правильно предсказан до update: stock19/23 scored, keyed20/24, global15/22, combined17/22, combined_sham17/22, route_sham20/24. Для metal: 16/23, 15/23, 16/24, 16/24, 16/24, 15/23 соответственно. Это особенно важно: wood действительно доступен учительскому контуру, однако свободное held/representative выражение после wave почти исчезает. Не интерпретировать training first-token как free recall. EOS отдельная позиция; нормы W/encoder/temporal/mesh — только скалярные applied doses. В raw нет полных training read/gradient vectors для причинного вывода о направлениях credit. Результат free: у stock/keyed/global/combined/combined_sham для всех42 binary post requests (20 metal +22 wood) score(metal)−score(wood)>0. Это не отсутствие обучения wood, а отсутствие надёжного двустороннего выбора внутри нативной свободной генерации. Stone и unknown не записываются как бинарная accuracy.

Actual противоположные роль-пары, только metal/wood, 20 пар в каждом arm:

| Arm | Median q cosine | Median 516D read cosine | Exact read+score pair bytes | Median Δmargin (metal-request − wood-request) | Both full exact |
|---|---:|---:|---:|---:|---:|
| Stock |1.00000|1.00000|20/20|0|0/20|
| Keyed |.99906|.99944|8/20|0|0/20|
| Global |.93599|.98233|0/20|+.237|0/20|
| Combined |.77832|.93928|0/20|+.361|0/20|
| Combined sham |.77597|.95462|0/20|+.521|0/20|
| Route sham |.99903|.99916|8/20|0|1/20|

При route sham 19/20 metal requests предпочитают metal, 20/22 wood предпочитают metal. Только 1/20 actual opposite-role и 2/20 query contrasts дают оба правильных full answers+EOS; в остальных arms 0/20. Это отрицательная проверка специфичности semantic route key. Route sham и keyed имеют точно совпадающие агрегированные actual training doses по каждому wave/target/position, но разные eval outcomes; не означает равенство всех внутренний состояний. Geometry сохраняет выраженную разницу cue, которая частично отражается в actual 516D read и марже, но не пересекает границу нужного класса; sham не хуже. Направление следующего нативного теста — явное изучение фазного credit и readout margin на фактически предъявляемом read, не увеличение геометрического угла и не внешняя подстановка target.

## Воспроизводимость

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 audit_v7.py RAW.jsonl --out result.json.gz
python3 audit_address.py RAW.jsonl --out address.json
python3 prepared_q_drift.py RAW.jsonl --out prepared_q_drift.json
python3 sll_collapse_audit.py RAW.jsonl --out sll_result.json
python3 -m unittest -v test_audit_v7.py test_audit_address.py test_sll_collapse.py
sha256sum -c SHA256SUMS_FINAL
```

Скрипты не создают owner, не меняют данные. Полный raw хранится отдельно в native receipt archive, не дублируется. Детальные промежуточные отрицательные результаты и exact prefix SHA сохранены.
