# HMT-9 — Native Counterfactual Skill Binding & Evidence-Driven Sequence Acquisition

## Основание

HMT8: CI на реальном CPU Flat 81 тест + 78 подтестов PASS
(run 53029051486). HMT8 исследовал заранее заданное продолжение;
HMT9 не получает continuation и не знает правильную длину ответа.
Положительная нативная квалификация HMT8 не была установлена.

HMT9 — отдельный opt-in слой. Штатная физиология, веса, декодер,
мастер-чекпоинт и геометрия HMT 8 × 4 × 2 не изменены. В отличие от
HMT6/7/8, для выбора неизвестной пары не нужен заранее обученный
граф этой пары.

## Независимое приобретение навыка

1. Реальный VSA sparse token source + наблюдаемый Mesh frame + pre/post
   chemistry эволюционируют HMT2; только фактический локальный transport
   даёт кандидата.
2. HMT4 собирает полную конечную шкалу химически допустимых амплитуд,
   base/sham/plus/minus, без target в физическом сборе. В отсутствие
   транспорта возвращается явный отказ. Нативные веса не записываются.
3. После сбора labels допускаются лишь в проверке HMT4/HMT5. Минимум
   2 fit + 2 held + 2 protected + 1 later fresh на каждый атом.
   HMT5 требует действительный bracketed threshold, common sampled gain,
   локальное событие, retention, геометрическое покрытие и позднюю химию.
4. HMT9 принимает только новое HMT5 entry с отдельным физическим plane.
   Нельзя повторно использовать source ID, anchor, физический интервал
   или bound two-token sensory form. Весь упорядоченный словарь фиксирован
   для банка. Phase 0/1 и factor ID — метаданные опыта; factor/target не
   используются при ответе. Банк сохраняется JSON с checksum и точным
   HMT5 snapshot; происхождение synthetic/native не смешивается.

## Причинное связывание и sequence protocol

Восемь arms, неизменный полный словарь, одна конфигурация
max_steps=6, до 48 решений на весь набор (worst-case preflight):
base, sham, nearest (одна qualified геометрически ближайшая доза),
first_only, frozen (вторая доза из исходного контекста),
stale (тот же селектор на старом HMT2 chart с фактически сгенерированным
следующим cue, recheck текущей chemistry/norm),
adaptive (свежий HMT2 transport по наблюдаемому first Mesh/chemistry),
feedback_only (fresh без первого импульса). Первое и второе действия
выбираются по HMT5 coverage и минимальному измеренному HMT4 gain,
без пары или слова ответа во входе. Это не готовый языковой план.
Frozen/stale сохраняют старый source clock; запрещено выдавать их за
fresh transport. Общий relative cue norm ограничен HMT7 policy.
Максимум два импульса, остальные решения без коррекции.

На каждом шаге SpikingLanguageLoop.step возвращает полный зарегистрированный
вектор scores. Argmax в исходном порядке словаря становится следующим
каноническим VSA input. EOS прекращает ветвь; cap не засчитывается
как EOS. Никакого teacher token/teacher stop, ожидаемой длины или
target на forward. Это свободный autoregressive **микроконтур на
pre-physiology seam**, не весь stock Flat text query/temporal codec.

Нативные ветви идут в strict_content evaluation context, без reset
внутри последовательности; после каждой проверен полный rollback.
Проверяются exact sham, общий physical prefix, chain, full vocab,
actual argmax → next cue, соответствие дозы и выбора, локальный delivery.
Нелокальные изменения в сравнении согласованных first/second frames
отклоняются; после расходящихся реальных входов не навязывается
искусственное совпадение всех будущих событий.

## Новая комбинация и критерий успеха

Панели whole held-out joint class и distinct fresh joint class, атомы
приобретены отдельно, новая sensory form не встречалась в atomic panels.
Семантическая разметка факторов принадлежит исследовательскому dataset,
а не утверждается автоматически из токенов. Проверяем реально выбранные
два entry ID и полное совпадение последовательности + естественный EOS.
Adaptive должен выиграть у каждого из семи остальных arms по правильным
позициям, не только у слабого baseline. Protected baseline обязательно
должен быть изначально правильным, adaptive должен сохранить exact.
Никакой подгонки на held/fresh, никакого обучения на новых joint classes.
Успех панели — квалификация переноса атомов, не установка пары в production.

## Запуск

```bash
python -m pytest -q -rs tests/test_native_harmonic_skill_binding.py
python experiments/multidimensional_knowledge/hmt9_skill_binding/audit.py
python experiments/multidimensional_knowledge/hmt9_skill_binding/audit.py --native
```

HMT Native Contracts включает HMT1–9, controlled synthetic audit и
отдельную нативную кампанию 2 × 7 raw atomic attempts, два разных адреса,
поздние реальные consolidation gates и свободные восемь branches.
Все raw sweeps, frames, logits, tokens, chemistry, anchors, statuses и
дословные микроответы сохраняются в `hmt9-native-receipt.json` CI artifact.
Кампания работает даже без положительно приобретённых атомов: явный
отказ и пустая память — допустимый измеренный отрицательный результат.
Нативный fixture — CPU small Flat с 9 зарегистрированными BPE ID,
контролируемый cyclic role prior построен из настоящих SDR rows.
Это не обучение семантической роли и не полный GPT2 BPE/G3.

**Граница доказательства:** synthetic fixture содержит явный controlled
response law; положительные синтетические сертификаты не являются
результатом обучения реального SNN. Нативной композиции ранее
не встречавшихся смысловых пар, свободной речи и полного BPE на G3
пока не установлено. Native CI должен измерять и отрицания, а не
изменять пороги лишь ради положительного исхода.

## Локальный synthetic receipt

`synthetic_receipt.json`: 8 seed, 32/32 отдельных атомов,
32/32 exact held/fresh последовательностей при 0/32 для каждого из
семи comparator arms, 16/16 изначально правильных защищённых
последовательностей сохранены, 8/8 совместных панелей квалифицированы,
8/8 восстановлений банка, 64/64 отрицательных контролей.
Например, held последовательность [10,11,EOS] против [10,EOS]
у nearest/first_only/frozen/stale и [EOS] у base/sham/feedback_only.
Fresh другой класс [11,10,EOS]. Это **заданный synthetic law** на
90 зарегистрированных ID, не свободная речь или нативная семантика.
Локальный executor без PyTorch; actual native campaign проверяется CI.

### Первый реальный CI: обнаружена граница представимости

Run 53033078615: 86 PASS + 84 subtests, 1 FAIL. На actual Flat
наименьший предписанный HMT4 sampled fraction 1/32 дал компоненты
порядка 1e-6, точность FP32 cue не удовлетворила исходному строгому
HMT3 tolerance. Никаких физических ветвей этой шкалы запущено не было.
HMT9 теперь заранее проверяет **всю** шкалу реальным FP32 realization,
фиксирует `fp32_atomic_ladder_unrepresentable` и возвращает точный
прежний runtime; никакой пропуск уровня, увеличение дозы или ослабление
порога не разрешены. При текущей реактивации непредставимый оператор
явно abstain. Исходная ошибка остаётся доступной в логах.
