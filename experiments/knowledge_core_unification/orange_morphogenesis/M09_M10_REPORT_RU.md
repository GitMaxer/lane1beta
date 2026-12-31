# M09–M10: наблюдаемое значение предиката в M, не в грамматическом Θ

База Orange M07–M08 `45d0bd19cc24048f9dbc5e41f1ad11c4eddc6c00`,
общая Wave15A. Scope-грамматика переносит роли и знак, но на
семантически похожих OOD шаблонах проваливается. При строгой semantic
calibration M08 вся coverage исчезает. Увеличение width не исправляет
отсутствие знания об affordance предиката.

## M09: независимая заземлённость predicate affordance

`predicate_grounding.Owner` получает наблюдаемые external event packets и
соответствующие объявленные numeric predicate views из отдельного
источника, не из вывода грамматики. Неизвестный контентный слот grammar
Θ выделяется из actual BPE sequence; его 64D views преобразуются
фиксированным signed-permutation MAP binder (256/512D) в candidate
lexical code. Hamming ranking выбирает лучших кандидатов; только exact
lexical receipt match подтверждает *наблюдавшуюся форму*, а независимые
две current Atlas группы разрешают прочитать поле пригодности из
реального distributed HKB M. Не сохраняется второй плоский банк
семантических значений. Source binding, scope, revision и content
сверяются; unknown, stale, ambiguity, conflict, revoke дают отказ.
Flat exact fingerprint + typed factual control получает ту же информацию
для сравнения.

Грамматический оператор остаётся неизменным. Горячий M обновляется
через общий Wave15 `RevisionMemory`. Это отдельный bounded
affordance fixture: заранее объявленные identity anchors и наблюдаемые
лексические формы, не открытое приобретение идентичности. В 15
внешних lexical surface forms (12 domain-qualified и 3 unsupported) по
2 независимых групповых свидетельства. **Авторы synthetic environment**
дают label наблюдения; это не обученная из интернета семантика и не
доказательство реальной agency, не transfer на ни разу не увиденный
предикат. BPE source forms поставлены отдельно от held sentences; в
held text имена и predicate families disjoint от grammar fit. Варианты
слов, отсутствующие в наблюдениях, не реконструируются.

### Matched native-input tests

3 seed × 256/512 = 6 независимых панелей, actual GPT2 tokenizer and native
CompositionalVSABPEEncoder, pinned assets и untouched encoder pins
(learn_updates=0; нет Flat/физических тиков). 384 known и 168 OOD
на панель (72 scope + 96 semantic hard). Все выводы candidate-only.

| Режим | Known exact / 2304 | Unsupported false / 1008 |
|---|---:|---:|
| До наблюдений, frozen lexical M | 0 | 0 |
| После зарегистрированных внешних affordance наблюдений | **2304** | **0** |
| После коррекции одного ранее разрешённого предиката | 2112 | 0 |

192 правильных прежних lexical cases теперь **намеренно отказаны**,
все остальные 2112 удержаны. Один и тот же cue и те же грамматические Θ
и lexical code: qualified → disputed (первый исправленный источник) →
unsupported (второй) → insufficient_evidence (отзыв). Все шесть панелей.
9936/9936 сопоставлений результата и current witness pins с сильным flat
control совпали. В qualified панели 5760 actual distributed M
локальных восстановлений. Не заявляется превосходство HDC над точным
словарём: сильный равной информации flat control также проходит.
128/256/512 runtime/energy не исследованы; directory/packed code
footprints в JSON, Python RSS не измерен.

## M10: общий upstream ExperienceCore, фактическое направление из witness

`CoreGrounding` использует **тот же общий ExperienceCore** Wave15A,
который уже владеет joint A/B journal, а lexical source pins и HDC code
являются derived candidate index. Никакого отдельного factual owner;
`core.revise` единственная операция регистрации observational facts
и корректировок. На изменившейся owner generation read-only копия
HKB M восстанавливается от актуального core; это холодная reference
реализация (не оптимизированная native execution).
Indexed grammar candidate не является world identity. Для фактического
query требуется **дополнительно предоставленный current HKB source
receipt** с независимо наблюдённой ролью/идентичностью, совпадением
позиции mention, scope/context/time/predicate и полярности. Явно
отвергаются swapped mention, fabricated pin, polarity mismatch.
Полярность grammar сама по себе не создаёт assertion/absence.

Две независимые панели actual native input seed17759/256 и seed17761/512,
оказавшиеся source-qualified VASA chart geometry seeds2046/2048,
178 действующих источников в одном owner. Один fixed typed query и
одна observed grammar sequence:
- До внешнего predicate наблюдения: predicate_unqualified.
- После: **2/2 inferred** через реальный VASA→HKB→distributed M→frozen law;
  independent numerical oracle совпадает ≤1e-10.
- После каждого из двух исправлений данного predicate: predicate_unqualified.
- Сам независимый source-grounded факт по-прежнему даёт точный direct
  unified read; ущерб памяти не нанесён (finite precision ≤1e-10).
- 6/6 намеренно неправильных role/source/polarity witnesses отклонены.

Это candidate-to-grounded-read boundary, не свободная семантическая
генерация. Не додумываем referent, predicate или role identity по
грамматике. Cues и source correspondence объявлены поставщиком.
Source qualified lexical manifest пока отдельный derived in-memory
index и требует explicit restore/requalification, не второй Atlas.
Следующая задача: реальный acquisition predicate observation из
изменяемого физического/сенсорного контекста и сохранение identity
bindings без ручного списка; compact proof transport; затем eventful
neural read only после строгой qualification.

Reproduce from repository root:
```bash
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.orange_morphogenesis.test_predicate_grounding -v
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_predicate_grounding --assets <GPT2-root> --out m09.json
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_core_role_gate --assets <GPT2-root> --out m10.json
```
No native runtime activation, no main modifications.
