# Wave22B — условная пластичность, канонические ревизии и источник неопределённости

Blue-only. Исходная реализация организма для нативных тестов та же, что в Wave21 (runtime pin `ce85da1d6e40ccfb031fd356759c4c2862b54cc0`, CPU Torch 2.9.1); актуальные opt-in HMT additions в shared не меняют этот путь.

## 1. Проспективный guard свободного чтения

Новые seed 11337 и 11341, одинаковый initial owner hash для stock и residual. Три волны по 50 lessons, 10 каждого класса, 1 500 тактов на arm; residual .75 меняет только ONSET rank-one W credit, STOP untouched. Ни один held_context surface не использован при выборе. CAL = 4 ранее не показанные формы калибровочных tuples, OLD = 15 ранее не показанные формы старых tuples (разделение по формулировке, не независимый физический носитель). Фиксированный критерий: CAL >=3/4 и строгий прирост, ни один старый правильный/CAL либо learned EOS не утрачен. После решения оба владельца восстановлены из собственных disposable snapshot, полный hash совпал; held_context — 16 поверхностей; полный словарь 50 257 токенов, естественный EOS.

| seed | arm | CAL/4 | OLD/15 | EOS/19 | HELD/16 | HELD EOS/16 | сумма W dose |
|---|---|---:|---:|---:|---:|---:|---:|
|11337|stock|4|7|19|11|16|52.926184|
|11337|residual|4|11|19|11|16|51.742946|
|11341|stock|4|10|19|9|16|52.726111|
|11341|residual|3|14|18|5|15|52.569942|

Оба решения **stock** зафиксированы до HELD; во втором случае guard предотвращает падение 9→5, в первом упускает +4 OLD, но HELD одинаков. Совокупно 7 400 actual CPU ticks, включая обе кандидатные траектории, CAL и HELD. W-dose не абсолютно одинаков (уровень ~2.24% и 0.30% разницы); одинаковое число уроков и тактов. Это не универсальный оптимизатор: следующий свежий эксперимент допускает неухудшившийся CAL + прирост минимум 2 OLD при нулевых потерях и 5% W-dose cap, без ретроспективного выбора по HELD.

## 2. Фиксированная Θ и транзакционные счётчики M

`wave22_fixed_theta.py`: не переизбирает topology после новых наблюдений. Прочитаны старые и новые фактические FIT/TUNE/GUARD, проверены точные source pins и независимые группы. Обновляются только изменённые координаты local counts; pool воспроизводится суммой. GUARD отдельно проверяет прирост proper score против независимой модели и отсутствие существенной регрессии против frozen prior. Никогда не записывает предсказание как факт. На четырёх seed × полная/частичная реальная ревизия: **8/8** совпал topology полного refit и fixed, **216/216** posterior побитово, **144/144** непричастных сохранены, все chart counts и source pins точны. Некэшированное двойное чтение медленнее полного fit — не выдаём за оптимизацию.

`wave22_ledger.py`: выданный иммутабельный ledger старого поколения сохраняет проверенные source records и query-wire hash, исключая старое повторное чтение. Первоначальный тест обнаружил сериализацию bytes в query roster, сохранён отрицательный receipt; исправлено явное хеширование канонических query bytes. Три seed, три фактические ревизии на каждом: 9/9 полный model digest идентичен некэшированному refit; 162/162 непричастных и 81/81 первоначальных posterior восстановлены после M2; 18/18 stale/forged отказов. Медиана uncached/cached времени 1.88× на этом стенде (первичная компиляция ledger не включена, никакого заявления об ускорении всего организма или относительно полного fit).

`wave22_verified_transport.py`: экспериментальный canonical-only bank собирается из действительного lease и current source с точным BPE compiler; не принимает внешнюю таблицу/sham как фактическое представление. Два seeds × M0/M1/M2 × 54 prompts: **324/324** точных существующих carriers; **12/12** отказов на stale/foreign/forged и mutation-after-initialization. Никаких нативных writes. Shams остаются отдельным исследовательским путём.

## 3. Неопределённость: честный контроль

12 частичных ревизий (4 seed × 20/45/70%); по 144 независимых held-группы в изменённом контексте. В 6/12 topology переизбран — не засчитываем причинность при фиксированной Θ. В остальных 6/6 точная factual lease отказывает mixed guards, probabilistic M1 улучшает NLL относительно frozen M0 и **совпадает с простым typed-flat**. Превосходство общей геометрии не подтверждено; против hard_typed выигрыш 5/6 (один отрицательный). Conformal set 90% калибруется на CAL, HELD включает реальные пропорции наблюдений, не заданную извне правильную роль. Вариант отдельной probabilistic authority сохраняет неопределённость, не подаёт целевой токен; пока отдельный эксперимент, не native efficacy. Отрицательные случаи и исходные counts сохранены.

## 4. Независимая сверка HMT-3

Точное shared `04f1bbfe817f6565f7489a4067db6ccef1d57b44`, native_causal_resonance.py blob `a7d2635e6a39cbddf1450d1751913a324a6f6561`. 256/256 receiver planes, max projection error 1.33e-15, decomposition exact. Исходный 11-й тест требовал отсутствующий в локальном slim checkout legacy training package; десять математических тестов прошли. Точные тела small_moe/tiny_core из `tests/test_v19_spiking_language.py` (blob `2d732b3f2552e56cdbeb0c83c52409c5d2b305ef`) использованы с прямыми каноническими imports вместо compatibility wrapper, остальные assertions HMT3 не изменены. 11/11 PASS, в том числе actual small Flat four-arm rollback с реальным SDR encoder и физическими Mesh receipts. Это независимый adapter test, не квалификация causal semantic credit и не полноценный G3 text-to-text.

Команды:
- `python -m experiments.knowledge_core_unification.blue_wave19_context_source.wave22_guard --seed 11337 --assets ASSETS --out guard11337.json` (аналогично 11341).
- `python -m experiments.knowledge_core_unification.blue_wave19_context_source.audit_wave22_fixed_theta --out fixed_theta.json`.
- `python -m experiments.knowledge_core_unification.blue_wave19_context_source.audit_wave22_ledger --out ledger.json`.
- `python -m experiments.knowledge_core_unification.blue_wave19_context_source.audit_wave22_verified_transport --assets ASSETS --out verified_transport.json`.
- `python -m experiments.knowledge_core_unification.blue_wave19_context_source.wave22_uncertainty --out uncertainty.json`.
- HMT3: exact source tests with fixture module substitution only (direct fixture preserved); `unittest.defaultTestLoader.loadTestsFromModule(test_native_causal_resonance)`; original synthetic audit exact.

Сырые teacher snapshots не публикуются. Compact native receipts compressed XZ, source counts (XZ) и negative reports сохранены рядом. Production не изменён.
