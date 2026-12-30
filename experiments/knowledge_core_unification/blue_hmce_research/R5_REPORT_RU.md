# R5 — перенос локальных карт в общую координатную систему

**Отделённый CPU, 9/9 независимых seed×законов** (5573/5581/5591); 42 108 источников, 378 972 квитанции вариантов с двумя 64D выходами; 183.78 с, peak RSS119188 KiB. Архив R4 неизменен. Не нативное обучение, не свободная генерация, не автоматический вывод ролей. В основе R4 вновь независимо FIT/CAL-квалифицированные измеренные карты. Общая canonical frame: антисимметричная разность literal identity и signed-VSA позиции событий. Source-only Procrustes (ортогональное выравнивание) и ridge с ограничением operator norm 1.5, отдельно по контексту/каналу. FIT/CAL не видят ответы или held. Основной readout одинаков LP capacity; extra coefficient budgets неодинаковы, шам равен по углу/норме, не равен информационно.

## Основной вывод

На новом независимом законе context_local локальные карты действительно калибруются к измерениям, но их координаты несовместимы в общем считывателе. Выравнивание спасает эту несовместимость **в отделённом chart64**, однако не решает ограниченность физического смешивания при .35 рад. В held joint (новые dyad + path pair; 604 противоположных пары каждого контекстного закона):

| Вариант | Typed path | Physical path | Typed paraphrase joint | Physical paraphrase joint |
|---|---:|---:|---:|---:|
| Stock | 72 | 72 | 130 | 130 |
| Learned local | 76 | 71 | 204 | 171 |
| Learned global | **604** | **314** | **604** | **375** |
| Aligned orth | 544 | 117 | 574 | 188 |
| Aligned ridge | 560 | 121 | 582 | 184 |
| Canonical direct | **604** | 116 | **604** | 181 |
| Signed VSA | **604** | 124 | **604** | 184 |
| Aligned matched sham | 0 | 31 | 2 | 73 |

На стабильном сенсоре выравнивание даже снижает физические path pairs: global/local595/604 → orth503, ridge498, direct515, sham287; pure typed orth588, ridge604. На random_view все измеренные карты и выравнивания отвергаются, fallback = fixed; физическая траектория почти никогда не декодируется. Pure direct canonical/signed VSA всё равно 604/604 — это декодирование поданных source semantics, не приобретённое знание.

По всем 1 812 held joint противоположным парам physical role/path/paraphrase joint: stock1155/594/660; shared1518/909/972; local1480/666/768; orth1482/620/712; ridge1482/619/701; direct1489/632/718; signed VSA1322/648/727; sham1423/318/446. Скрытая additive relation 3624 строк: physical stock2255, shared2399, local2331, orth2295, ridge2288, direct2294, sham2250; modular relation все около 25%, нет системного изучения нелинейных связей. Random label около25%. Ожидаемое следствие: локальное измерительное пространство и межконтекстная семантическая координата требуют различных механизмов, а физическое ограничение не сводится к ортогональному повороту.

### Инженерная интерпретация

- Native-facing geometry не стоит оснащать сложным дополнительным выравниванием, пока не показан причинный physical gain. Общий измеренный оператор остаётся лучшим из данных транспортов в 6 структурированных мирах, прямой canonical лучше выражает чистую supplied semantics. Не считать pure typed победой организма.
- Для типизированного ядра нужна общая семантическая frame, отдельно от локальной физической реализационной карты; локальные карты не должны произвольно вращать общий план декодирования. Сохранить stable identity anchor.
- Следующая R6 — точный общий угол и отдельные дозы role/path tangent. Это проверяет, не уходит ли полезная часть энергии коррекции в неверные оси до readout; не проверяет биологическую энергию.

## Контроли

9/9 frozen source group split. 6 структурированных мира квалифицировали local alignment; random_view3/3 без обученных измеренных/align карт. 3936 alignment coefficients на 12 orth/ridge maps в каждом структурированном мире (одновременно в snapshot; выбранный вариант использует только6). Orth and ridge contrasted, actual coefficient count and CAL receipts saved. 42108/42108 exact stable anchor для ridge-vs-sham; max norm gap2.30e-8, max raw-local dot gap1.83e-8, actual physical angle error1.69e-8 рад. Это matched magnitude, не equal-information sham. Все archive rows and W can replay independently. Не переносить результаты на нативное CA3/Cortex/Mesh/SLL без отдельного теста. 

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest -v test_common_frame
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 common_frame_benchmark.py --out r5_reproduction
python3 summarize_r5.py $(find r5_reproduction -name report.json | sort) --out r5_reproduction_aggregate.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 verify_r5.py $(find r5_reproduction -name report.json | sort | xargs -n1 dirname)
sha256sum -c R5_RAW_MANIFEST.sha256
```
R5_AGGREGATE.json содержит всю panel-wise информацию, prereg R5_PREREGISTRATION.md. Raw archives r5_primary_part1/2/3.
