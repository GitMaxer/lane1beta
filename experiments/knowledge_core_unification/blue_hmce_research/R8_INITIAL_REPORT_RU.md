# R8 initial — реальные архивные pre-CA3 q64, upstream loss и abstention

**Не новый native owner**. Наблюдавшиеся ранее stock q из C1 seed3413, G4 seed3451, A1/O1 seed3407, G2 seed3433. 224 source q snapshots, 7 отдельных checkpoint/phase/owner cohorts, 316 exact disjoint pair receipts в двух actual spaces (158 на пространство). Источники и native tensor bytes проверены по исходным SHA/архивным строкам, source-only bounded V1/V4 parser, labels/answers/scores не используются. Первое raw_query.vector и first ca3_cleanup.q — разные native представления; 224/224 SHA не совпадают. Где hmce_cleanup stock wrapper присутствует, его raw/actual байты точно совпадают с actual ca3 q. Не selected pole, не 516D W state. Никакого дополнительного обучения или изменения main.

## Квалификация R8

0/14 view×cohort bases допускаются до FIT в этом initial archive по prereg. V1 C1/G4/A1/O1 не имеют полного независимого FIT/CAL/HELD pair coverage (два train group и два held group; A1 A cal/held, B train/held). G2 V4: в каждом checkpoint 8 FIT,8 CAL,8 held ref rows +32 composition; только2 orientation pairs FIT и2 CAL,0 held; query/context/template paired CAL0, поэтому ни rank, ни селективность не квалифицируются. C1 pre/post exact q24/24, G2 pre/post56/56 (raw и preCA3): эти повторные checkpoints не независимые источники.

По всем 64 orientation pair snapshots (48 уникальных pair instances без повторов C1/G2 pre/post): all64 actual q cosine>=.985, unit-delta min.02477/median.04242/max.05969. Raw median.04311. Query marker56 snapshots (44 уникальных) 0 выше .985, actual median .30611. Syntax+context V1 confounded32 pairs median.49827. Orientation сигнал не нулевой, но слишком мал для текущего merge rule и не имеет независимо квалифицированного native subspace. **Независимый temporal path absent**: перестановка участников — orientation, перестановка грамматической оболочки — nuisance template, не отдельная последовательность событий. Не переносить synthetic R7 индексы на native q.

## Новая причинная локализация: явные свойства и identity ref стираются ДО CA3

G2 held exact one-factor source:
- Dawn file: Nora ref R08 mass 3 tags metal smooth sent a parcel to Harry ref R09 mass 9 tags cloth rough. Report the sender badge color.
- ... Nora ref R08 mass 7 ... (все прочие исходные байты и факторы те же).

Raw query unit delta .04131260736, разные SHA. Реальный source token BPE 513 vs767 — это входные mass3/7, оба отсутствуют в actual primary_filter выбранном списке. Тот же selected20 token sequence, same compute_clause_attractor_poles stimulus SHA f0fa18d...; first ca3_cleanup.q байты **точно равны**, unit delta0. Повторено pre/post. Не читать target IDs. Категориальная и alias пары того же G2 held имеют сохранённые actual deltas .24230/.20022. Вывод узкий: конкретное свойство потеряно при определённом фильтре; не утверждение о долговременной памяти или выражении правильного цвета.

Отдельный exploratory ref-only audit (не изменение prereg basis): G2 **48/48 matched homonym/ref-only snapshots** (24 unique source pairs×pre/post) имеют одинаковое отображаемое имя, orientation, template, context, query, measured properties, category and alias, отличаются только literal ref identity set. Все48 raw_query bytes различны, unit-delta .02692–.05555; все48 retained source token sequences, clause stimulus SHA, actual pre-CA3 q bytes **точно равны**. 24 unique pairs: FIT4,CAL4,composition16, held0 (не было точных held ref pairs в sparse eval inventory). Это не гипотетическая взаимная interference decoder; явные opaque identities исключены из source filter. Causal source provenance preserved in G2 property/ref diagnostic receipts, no answer IDs.

В текущем Flat.clause_content_ids (ziwago/organism/flat.py:5403+) допускаются только decoded pieces длиной>=3 и не CONTENT_STOP. Короткие BPE цифры и ref-фрагменты стираются. compute_stimulus_vec64 (flat.py:2245+) ещё присваивает коротким токенам вес .25 vs длинным 3.5×position factor. Следствие: даже простое retention восстановит отличимость, но исходные raw ref-only deltas .027–.056 ниже native merge boundary sqrt(2*(1−.985))≈.1732. Не обещать, что retention сама устраняет merge. Нужна проверка source-qualified обеих identity/ref/mass spans до CA3, matched retained inventory sham, actual q/SDR and grouped authority, затем physical native behavior. Root G8 candidate может тестировать это независимо.

## Что нужно для следующего реального опыта

V4 seed3461 компактный crossed panel 120 source rows, 2 ref-disjoint groups FIT/CAL/HELD, >=4 exact one-factor disjoint pairs per axis/split ожидаются по source design; только после actual complete/verified archive проверить native basis rank, absolute signal floor, CAL alignment and nuisance leakage. Даже настоящий role basis не создаёт независимый chronological path gate. Нужна дополнительная двухсобытийная source panel, где swap chronological order при том же role, identity set, query, context, syntax, properties; >=4 independent pairs/groups and separate source split, exact native q bytes. Никакой новый native owner из R8.

## Артефакты и replay
- r8_archived_initial/source_q_receipts.jsonl.gz — точные 224 raw source/q receipts с архивными line SHA, без копирования teacher.
- paired_deltas.jsonl.gz — 316 exact contrast receipts, FP64 unit delta bytes.
- report.json — actual source coverage, native q metrics, abstentions, archive SHA and terminal witness.
- R8_G2_PROPERTY_FILTER_WITNESS.json, R8_G2_IDENTITY_REF_DIAGNOSTIC.json — exact source-token filter paths; property_filter_witness.py, identity_ref_witness.py.
- R8_INITIAL_VERIFY.log: initial row-order serialization issue fixed by deterministic sorted axis traversal; cohort numerics unchanged; canonical replay exact compressed source/pair bytes.
- R8_PREREGISTRATION.md, native_q_basis.py. Reproduce from compact receipt: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 native_q_basis.py --receipts r8_archived_initial/source_q_receipts.jsonl.gz --out r8_replay ; compare cohort body and gzip SHA. Raw archive metadata omitted only in replay body.
