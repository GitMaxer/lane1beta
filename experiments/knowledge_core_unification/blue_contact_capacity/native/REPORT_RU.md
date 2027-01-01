# BLUE — AGN-1: local conductance learning after physical contact projection

## Scope and reproducibility

Проверяем, восстанавливает ли фактическая AGD-local plasticity различимость held ролей и новых комбинаций после AGN-контактов, а не только уменьшает аналоговый residual. Это **физический компонент**, не Flat, не CA3/HKB/GOA, не нативный языковой receiver. Реальные текущие `DendriticTree`, `USNeuronPool`, `CorticalSynapticMesh`. Все 260 runtime Python blob проверены по `blue_workpoint_release/RUNTIME_PINS.json`, ref `c2d738dc179d8250ae8279f18220e4b5937a0f83`, tree `429759d639e5603579de767423b84b013635c527`, 0 mismatch. AGN source exact `8325e886c05e8b71e3806da6f34b66c3790f7a7e`: `agn.py` 44d5bb57d24549d0249b97b8fd3088dff4e63133, `conductance.py` 0c51c82fed691d044bae66013664407d89757c5c, `contact_transport.py` ee3e4e5fc26867eafb681158ae33e5f5622e2745, `native_adapter.py` 73d637a89141727eb870f274f71794e9810cc514. Upstream не менялся.

Два новых независимых seed 16601/16603; 8 синтетических прямых 64D кодов на владельца. Три независимых входных поля формируют 7 lanes через настоящий `AGNEncoder`, проецируются настоящим `ContactProjector` по реальному физическому `DendriticTree.mask`. Без учителя, целевого токена, скрытой роли, trained readout, нового тока/порога. 96 train combinations, 96 disjoint FIT combinations, 48 held combinations (24 зеркальные пары object/relation при том же context) на seed. Stock base — намеренно одинаковая нормализованная сумма неупорядоченного множества прямых кодов, так что stock-коллизия конструктивна и **не** утверждение, что нативная языковая VSA order-blind. Состояние дерева, сомы и MESH сбрасывается между окнами; только AGD параметры сохраняются между обучающими окнами. Внутри окна строго 8 последовательных физических шагов. 128 нейронов, нативный 1.5 tonic, обычная нецентрированная проводимость дерева, без дополнительного FF/CA3 канала. Stochastic background и OU noise отключены как детерминированная контрольная настройка компонента (не production defaults). Реальный ATP компонента до exposure; остальные химические разрешения фиксированы как условия эксперимента, не измеренная химия организма.

Локальное AGD-обучение использует **реальные**, уже доставленные delta contacts, exposure-time native W, `_last_branch_act`, `_last_on`, фактические соматические спайки и `_last_somatic_pred` через неизменённые `AGDConductance.observe`/`settle`. Никакой supervised target. Контроль frozen с теми же источниками, reset, clocks и дозой, но explicit `learning=False`, AGD settlement отклонён. Held arms stock (0 correction), flat pooled correction, typed frozen, typed trained, typed trained multiplier shuffled внутри native branch mask. Последний сохраняет локальный мультимножитель тех же выученных коэффициентов; не выдаётся за независимо обученный feedback-shuffle. Общий matched L2 target на trial заранее ограничен `.25*||base||`, `.49*||typed||`, `.49*||flat||`, а все допустимые обученные множители ≥.5. Не усиливаем near-cancelled source. FP32 реально представленные `delta=(presented−base)` измерены после добавления. Для 288/288 FIT+HELD trial совпали measured correction doses всех четырёх ненулевых arms в abs1e-6 и rel1e-5; фактический max spread 1.9163e-8, max rel1.212e-7. Это строгий объявленный допуск, **не побитовое равенство норм**. Stock намеренно 0 и не считается равнодозовым. Actual target 0.13244–0.25000. Обучение и frozen проходят тот же детерминированный target; максимальные ошибки от target 1.23e-8 /1.13e-8; их сумма ограничивает реальный возможный между-run spread, но отдельные парные значения в train не сохранялись.

## Физические результаты

14 624 component sample-ticks: 1536 adaptive и 1536 frozen одиночных обучающих шагов, 11 520 batched evaluation sample-ticks, 32 collision sample-ticks. 3168 реальных вызовов каждого native tree/pool/MESH (batch counts отдельно). **Не** 14 624 такта Flat. 1536/1536 обучающих AGD credit приняты, max 4 изменённых контакта на event, 28 и 27 distinct learned parameters; нормы изменений 0.11412/0.10485. Frozen 1536/1536 chemistry_closed, 0 изменений. Mean abs physiological residual adaptive/frozen: 0.74194958/0.74195069, 0.74173497/0.74173564; эффект ничтожен. Веса нативного дерева совпадают у всех экземпляров по seed; ни один held credit не выполняется.

`trace_tree` считывает **фактический** `raw_branch_in` непосредственно после вычисления в оригинальной `DendriticTree.step` через временный owner-local Python trace с уникальным исходным маркером, без переписывания rule и без формирования реконструированных branch projections. В данном конкретном пути: `x_in [B,64] @ (w_syn*mask).T → [B,7]`, далее native tanh/cascade, broadcast по клеткам. Итого 448→64→7 линейных coordinates до branch physiology. При фиксированном W и одинаковой истории разные контакты с одинаковым значением этой проекции не могут различаться в downstream deterministic tissue. Это не ранг всей коры и не утверждение о FF/CA3 путях.

| Stage | Stock | Flat matched | Typed frozen | AGD learned | Learned within-branch shuffle |
|---|---:|---:|---:|---:|---:|
| Различимые held role-swap в контактах (из 48) |0|48|48|48|48|
| Различимые в фактическом raw 7D projection |0|48|48|48|48|
| В branch activity / margin |0|48|48|48|48|
| В физиологических spikes |0|0|0|0|0|
| В реальном MESH |0|0|0|0|0|
| Role-content FIT-only probe по контактам (из 288) |73|82|84|84|85|
| По raw 7D projection (из 288) |85|82|80|80|80|
| По margin (из 288) |82|81|81|81|82|
| По spikes и MESH (из 288) |24|24|24|24|24|
| Полные held комбинации правильно по spikes/MESH (из 96) |0|0|0|0|0|

Probe — внешние FIT-only центроиды для измерения структурной сохранности, не встроенный языковой выход. FIT и HELD disjoint от local learning, labels никогда не поступают в tissue/AGD. Повторы с зеркальной ролью измерены парными расстояниями без classifiers. Все 96 held samples на arm eventful; у каждого seed **один** уникальный 8-tick спайковый и MESH trajectory на все held inputs во всех arms. На seed 12 288 held spike entries за 48 windows (256/окно), содержательная дифференциация отсутствует не из-за тишины. Аналоговая различимость проходит 7D projection, но не приводит к различиям событий. Learned не улучшает удержанную структурную идентификацию по сравнению с frozen/shuffled/flat; никакого semantic gain.

### Exact projection collision negative control

На каждом seed отдельно найдена **физически разная** пара представимых 64D входов (contact L2 0.00064813 и 0.00790280) с точно равными фиксированными 7D projections. Подбор производится только по upstream W и projection equality, не по выходам. Затем actual trace подтвердил 8/8 побитово одинаковых raw projections, 8/8 branch activations, g_tree, margins, residual, spikes, MESH у каждой пары. Оба окна одинаково инициализированы. Данный контроль не равнодозовое сравнение разных обученных arms; отдельная демонстрация необратимой потери различий при точной коллизии. Запись всех downstream tensors не сохраняется.

## Decision

NO-GO для текущей локальной AGD как способа повысить нативную выразительность. Реальное обучение произошло, но равнодозовые held analog и event-level различия не превосходят frozen/shuffled. 7D projection — структурно узкое место именно данного dendritic path, и последующее локальное чтение не восстановит точную потерю. Отдельно проверять temporal/multiple chart diversity либо иной законный нативный путь после квалификации действующего receiver; не пытаться исправить данный результат подгонкой тока или порога. Flat integration, context/HKB authority, native chemistry trajectory, natural generation/EOS, GPU и Colab не проверены в этом компонентном опыте.

## Commands

Требуются точные AGN файлы по upstream pinned ref в `blue_contact_native/upstream/` (не публикуем копии), а также `blue_nkb3_test/ziwago` по 260 Runtime pins и CPU dependencies:

```bash
ROOT=$PWD
export PYTHONPATH=$ROOT:$ROOT/blue_wave_deps:$ROOT/blue_nkb3_test
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s blue_contact_native -p test_native_contact.py -v
python blue_contact_native/native_contact.py --seed 16601 --output blue_contact_native/16601.json
python blue_contact_native/native_contact.py --seed 16603 --output blue_contact_native/16603.json
python blue_contact_native/verify_contact.py blue_contact_native/16601.json blue_contact_native/16603.json --output blue_contact_native/METRICS.json
```

4/4 regression PASS, два процесса exit 0. Только агрегаты и source/weight hashes, сырые веса/трассы/контакты не сохранены. Общие ветки и HKB Ultimate не менялись.
