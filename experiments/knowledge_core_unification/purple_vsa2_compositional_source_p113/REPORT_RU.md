# P113 — факторизация ролей, предиката и scope из actual source geometry

Wave16: source-qualified RoleFrameChart полезен на известных
полных предикатных рамках, но P102/P108 и Wave15C не доказали
перенос на новые смысловые сочетания. Эта проверка не претендует
на незнакомое слово без опыта. Она задаёт более проверяемую цель:
**новый предикат после отдельных внешних свидетельств должен
компоноваться с прежним оператором грамматики и отдельно
приобретённым контекстом, без переобучения Θ или полного заучивания
каждой рамки**.

## Реальный вход и механизм

Actual Flat 2×128 CPU, Torch2.9.1+cpu, exact runtime SHA
87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71
(233 файла), original GPT2 BPE assets verified. Seeds 10231/10243/10247,
zero physical ticks; реальные 64D token views, не случайные BPE коды.
Границы наблюдаемых mention spans задаёт независимый fixture
(включая длинные/многотокенные имена), а не открытый parser.
Тестовый read не принимает token IDs, правильную роль или target ID.

- Θ обучает ordered numeric wrappers: уникальный общий predicate
  span на парах active/passive с внешне наблюдаемой ориентацией.
  Минимум две независимые группы. Compile-only issuance seal
  исключает public replace+rehash. Значения ролей не хранятся в
  едином полнофреймовом lookup.
- M независимо получает точные predicate geometry anchors из
  active-only наблюдений и отдельные scope suffix views. Каждая
  запись имеет источник, группу, revision, CAS; два согласных
  источника, конфликт или отзыв блокирует точный read. Новые
  предикаты не переписывают grammar Θ.
- На запросе внешний ContextReceipt должен иметь observed origin,
  source SHA и **точный собственный view pin** (не похожий по
  формату role-block digest). Выход canonical 4×64 role block
  из фактической входной геометрии, actor/patient ориентируются
  по обученной структуре, но candidate-only и no fact authority.

## На трёх новых native seed, disjoint held names

3 known predicate, 4 new learned predicate (две active-only
source observations на pred), три scopes, две voices, шесть held
name pairs. Обучение и тест не используют один полный
predicate×scope×voice frame.

| Проверка | До | После |
|---|---:|---:|
| held новые predicate×scope×voice | 0/432 (432 отказа) | **432/432** |
| защищённые известные | 324/324 | **324/324**, exact role blocks |
| отдельное добавление scope (с прежними predicate/Θ) | 108/324,216 отказов | **324/324** |
| exact полный frame lookup, равные observed facts | 180/756 | 252/756 |
| факторизованная комбинация | — | **756/756** |

Все 756 role blocks сверены с independently authored role slot,
0 ошибочных. Сильный flat factor comparator с той же информацией
совпадает 756/756; не заявляем вычислительного преимущества VSA
над ним. Safe negatives: 756/756 forced wrong scope, 756/756
inferred receipts, 756/756 foreign source receipts и 90/90
hard unknown (неизвестный предикат, отрицание, malformed
wrapper, неизвестный scope) отказаны. Отдельно проверены
изменённый view/source, неверный CAS, rehashed grammar, conflict
и revoke. Два unit tests пройдены. Старый снимок M не меняется.

Это **реально измеренный native input-only composition**, но
не понимание произвольного предложения: значения предикатов
и scope получены из внешнего typed source, точные numeric
anchors, заранее наблюдаемые mention boundaries, известные
voice wrappers и suffix layouts. Не квалифицировано изменение
самой семантики незнакомого слова, source parser или физический
выход. Следующая проверка — compositional transfer новых
wrapper/scope frames и source-bound temporal trajectories
с независимым natural corpus; не включать runtime.

Воспроизведение:
```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_compositional_source_p113.test_composition
python -m experiments.knowledge_core_unification.purple_vsa2_compositional_source_p113.native --assets /path/to/asset_root --out /tmp/p113.json
```
Результаты до дополнительного scope/CAS guard и финальные
агрегаты сохранены. No private tensors or source archives in git.
