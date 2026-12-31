# P104 — целостность обслуживающего Θ и кэша обратного связывания

После P101 (M refresh) исследованы оставшиеся замороженные элементы
объединённого Wave14 HKB. Это реальные исполняемые исходники, искусственный
проверочный мир, никакой нативной физиологии или внешнего воздействия.

## Два дефекта

1. `ReadPlan` проверял digest M и layout, но **не собственную dual
   матрицу**. Локальная coherent corruption: циклически переставить три
   строки одной триады. Получаются правдоподобные значения simplex,
   валидный ordinal; быстрый read принимал неверное состояние.
2. `Program.current()` проверял эпоху calibration, но не содержание
   `laws` относительно записанного digest Θ. Перестановка внутри
   целых триад destination не ломает ортогональность или bijection,
   но меняет закон. Старый digest продолжал объявляться результатом.

Seeds 9767/9773/9781, обе ширины (256 / 512). 12/12 контрфактуалов
до исправления: M content_current=true, факт observed, trajectory
inferred, max abs ошибка 1.0, отображался исходный theta digest.
Шесть случаев каждого типа. Это особенно важно для проверки
«изменение M при замороженных Θ»: номинальный pin не гарантировал,
что вычисление действительно выполняет тот же оператор.

## Исправление

- хешированная v2 квитанция `ReadPlan`: address + layout + actual dual
  bytes; при чтении проверяются digest, точная длина, конечность.
  Старый неподписанный/без digest план отказывается; compile
  не создаёт план из повреждённой M. Один и тот же исправный plan
  по-прежнему переиспользуется после изменения M без изменения layout.
- `Program.content_current` сравнивает фактический packed law с
  исходным digest. Epoch guard отдельно от content guard. Прямой
  travel, общий Wave14 read и опциональный Purple P101 joint trajectory
  отказывают до вычисления при invalid_theta. Не объявляем событие
  физической активации. Pin защищает целостность от неявной локальной
  порчи, НЕ аутентифицирует недоверенного владельца, который заново
  вычисляет собственные digest.
- 12/12 после: invalid_plan (6) или invalid_theta (6), без
  ошибочной траектории; фактическая линия не меняется. Нормальные
  M-only correction и same-layout plan replay сохраняют Θ digest
  и совпадают с full read до 1e-10. Совместные A/B интерфейсы
  тоже отказывают. 3 новых теста + 6 P101 = 9/9, Wave14 239/239.

## Стоимость

CPU, one BLAS thread, 300 повторов одного запроса. Digest план
+64 байта, размеры 32 953 / 65 721. Отдельная проверка plan
~20.95/38.83 мкс, Theta ~19.16/19.39 мкс.
Компилированный read с проверками ~117/121 мкс против полного
unbind ~1272/1548 мкс (10.8x/12.8x при данном layout).
Это не измерение общей производительности ядра или физиологии,
и план занимает дополнительную память; сохранён смысл кеша.

```bash
export OPENBLAS_NUM_THREADS=1
python -m experiments.knowledge_core_unification.purple_vsa2_operator_integrity_p104.repro
python -m experiments.knowledge_core_unification.purple_vsa2_operator_integrity_p104.cost
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_operator_integrity_p104.test_integrity experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_refresh_integrity
python experiments/knowledge_core_unification/global_merge/wave14_smoke.py
```

before.json obtained before changing files, after.json after fix.
No main writes, no native activation; recommend integrating detached
integrity correction after independent review.
