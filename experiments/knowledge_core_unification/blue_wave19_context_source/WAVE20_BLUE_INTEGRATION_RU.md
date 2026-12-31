# Wave20 · SYNARCH-аудит Blue Wave21–22

Донор `8192ddaf64ee11dede89e840611f32ac8f9c0299`, предыдущий
`11b2be42087f14431ef7bf510ca625f9bf36ef74`, общая основа HMT-7
`d07964765cabd72ce23a1c83b70010fa97568e06`. Из четырёх sync-коммитов
не переносится ничего: у Blue более ранний HMT runtime. Из 16 собственных
коммитов учтены все 244 distinct paths (243 новых и одна версия прежнего
`analyze_signed_native.py`, объединена поверх hardened target). Никакие
файлы `ziwago/`, совместные HMT, main, нативные/default маршруты не изменены.

## Наиболее полезное

1. **Canonical M update / fixed Θ.** Reference/reserve geometry хранит
   прежнюю калибровку при реальной ревизии знания. Добавление и отзыв
   независимых FIT observations не меняет старые факты; новая запись
   отдельно co-witnessed. Donor 72 new entities, 144 packets, 156/156
   protected posterior exact, 162/162 restored, 30/30 отказов. Условное
   локальное чтение factor при заданном separator устраняет лишнюю
   глобальную нормализацию: 180/180 против 151/180 битовой сохранности,
   математическое различие порядка 1e−16. **Не выдаём округление за
   доказанную семантику.** Verified ledger/cache 9/9 полного model parity,
   донорская медиана 4.28× на данном источнике, не общий organism speed.
   Cache читает приватный `_active()` только после сверки raw packets and
   source pins, поэтому сохраняется opt-in research, не общий owner path.
2. **Frozen source→historical skill.** Независимо рассчитанные row
   receipts: на трёх baseline-qualified owners Wave22 qualified 37/42
   изменённых ответов против обычного M1 10/42 и frozen M0 0/42;
   nearest также 37/42. Protected 120/120 exact, M2 162/162 восстановлены.
   Четвёртый seed отсеян baseline gate (не скрыт). Это уже причинное
   связывание изменённого source с исторически изученной физической
   строкой CA3 при замороженных весах, не превосходство HDC над typed
   class search и не автономное приобретение нового downstream skill.
3. **Неопределённость.** Архив 11503: native M0 unknown ранее освоен,
   обычный M1 не выражает ни один новый unknown (0/18). Historical skill
   с актуальным source: 16/18 против nearest1/18 и wrong-state1/18,
   protected36/36. Повтор 11561 не завершён: свежий M0 сохранён,
   новая repair efficacy неизвестна. Probabilistic locality не дала
   улучшения против fresh lease; не наследовать неподдержанный guard.
4. **Динамический многомерный read budget (математический).** На четырёх
   source panels новая adaptive 512→1024D policy: 697/768 vs674/768,
   расчётная стоимость scalar products −40.5%; в C32 фиксирован full.
   Severe hard cap 0.9994× вместо 1.1895× ценой 146 явных отказов.
   Это счётчик алгоритмической работы по выбранным ветвям, а donor
   benchmark заранее вычисляет full oracle для всех запросов; фактического
   wall-time ускорения процесса из этого расчёта не следует.

## Независимая сверка физики и отрицательных результатов

Все 93 `.xz` распакованы без ошибок (**49 048 414 сырых байт**). 29
manifest entries сверены SHA/размер; приватные raw teacher archives A/B/C
не открывались, опубликованы compact and raw manifests. Из самих
архивных rollout объектов заново подсчитано:

- Wave21: 24 completed прогона, **61 932** физических тика.
- Wave22: 27 raw inputs совпали по SHA256 с ledgers (25 compressed +
  2 initial failure JSON), **77 551** тиков = 74 111 в 23 completed +
  3 440 в 4 partial/refused. Ни одна partial не засчитана как успех.
- Во всех 140 вложенных rollout reports/5 426 row receipts сверены
  physical tick sums, committed argmax, естественный EOS и aggregate
  correctness, 0 нарушений. Это архивный аудит, ни одного нового native
  тика здесь не запускали.
- Native composition: четыре complete runs (2 geometry,2 typed),
  новый joint 1/36 против 0/36, всего 38/148 vs18/148, EOS131 vs102;
  baseline/pretrained joint qualification не пройдена. Нельзя считать
  выученной композицию новых двухтокенных ответов; зависимость от
  физической CA3-строки и свободного continuation остаётся bottleneck.
- Native W residual .75 или class-aware на шести owners не проходит
  CAL/old retention/EOS guard. Held-only улучшения при потере старых
  ответов сохранены как negative, никакой активной learning policy.
- HMT-1/2/3 донорские fixture результаты не подменяют текущий HMT-7;
  старый runtime не перенесён, архивы сохранены с исходным source pin.

## Hardened integration

- `wave22_ledger` и `wave22_experience_growth`: CAS на исходном и новом
  generation проверяется после чтения и непосредственно до issue. Ранее
  между source capture и seal можно было получить новый digest при
  прежних доказательствах; теперь ledger не благословляет этот mismatch.
- `wave22_guard.evaluate_gate`: закрыты duplicate case IDs, неверный
  календарь CAL families и нестрогие truth flags.
- `analyze_signed_native.py`: сохранены строгие Wave19 raw checks,
  добавленная Wave21 CAL gate проходит те же независимые проверки
  event/argmax/surface, EOS, tick/aggregate and unique case/transport.
  CAL-only refusal отдельно `gate_only_complete`, без held promotion;
  дополнительно учитываются held presented/selected CA3 changes, exact
  всегда остаётся reference arm. Проверены старый raw и новые balanced
  full/gate-only archives.

**Не включено:** нативное автообучение/авторизация factual write,
W residual, auto-activation historical retrieval, two-factor native
composition, HMT runtime replacement, гарантии probabilistic under shift,
требования нового GPU или повтор 11561 без полного checkpoint. Все
отрицательные результаты в архиве не перехешированы и не удалены.
[Машинная сверка](wave20_blue_reaudit.json).
