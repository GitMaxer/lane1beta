# M23–M24 — близкие оси и 64D cue → 256/512D learned M
Base Wave16 6358798, Orange M22 f3ce3a0.

## M23 — низкоранговый спектр вместо слияния близких направлений
Для каждого BPE intervention phrase независимые до/после наблюдения. Средние из FIT образуют матрицу; спектр внутригрупповых невязок служит признаком смешанного действия (неизвестную семантику не навязываем). Rank выбирается по шумовому edge sqrt(width)+sqrt(phrases), множитель1.15; ratio top/lower residual eigenvalues ≤2.2, CAL bias ≤.12. Все параметры заданы до нового run; это эвристическая квалификация, не формальная confidence guarantee. CAL не редактирует коэффициенты. Источник направления — наблюдения, не BPE-сходство.

36 fresh panels (23111/23119/23131×256/512×noise .12/.30×cos 0/.88/.97), 168 held и31 OOD на panel. Сравнение на одинаковых наблюдениях:

| noise / cosine | M20 correct/wrong/refusal | M23 correct/wrong/refusal | M23 OOD accept |
|---|---:|---:|---:|
| .12 / 0 |1008/0/0|1008/0/0|0/186|
| .12 / .88 |1008/0/0|1008/0/0|0/186|
| .12 / .97 |920/88/0|1008/0/0|0/186|
| .30 / 0 |7/44/957|827/164/17|0/186|
| .30 / .88 |9/48/951|826/165/17|0/186|
| .30 / .97 |9/48/951|841/150/17|6/186|

Rank6 во всех36 панелях, no known rank given. At .12/.97 устранил 88 errors и 6 ambiguous OOD относительно M20, flat matched same gate также 1008/1008. При шуме .30 существенное улучшение относительно dense same gate (79/1008 correct в каждом режиме), но сохраняются ошибки и 6 false OOD. **Не default**. M23 остаётся detached numeric geometry; M22 claims exact local retention separately and refuses correlated extensions. Need unify robust low-rank with source-local updates.

## M24 — реальный cue без target ID в read
Сенсорный GPT2 tokenizer + stock native CompositionalVSABPEEncoder, 64D position-bound MAP action-span view; соседние реальные name views как controlled nuisance. FIT/CAL независимы от raw sensor/alias geometry groups, held names disjoint. Грамматический action span внешне определён: это не самостоятельная языковая разметка. Anchor dictionary learned from grounded bindings, numeric-only read accepts bounded matrix of 64D points (no token ID or answer). Same M22 owner predicts higher-dimensional measured effects. Numeric route is candidate, not factual source. Calibration nearest+margin blocks known ambiguous winners. Generation refresh explicitly rebinds trusted M receipt while preserving numeric cue Theta digest; old generation refuses.

18 panels (24101/24109/24113 × 256/512D × context 0/.25/.70):
|context|known correct/wrong/refusal|3-cue composition correct/wrong/refusal|OOD accept|
|---|---:|---:|---:|
|0|576/0/0|288/0/0|16/216|
|.25|576/0/0|288/0/0|17/216|
|.70|476/0/100|146/0/142|0/216|
1628/1728 known, 722/864 exact composition against same source-qualified owner; **33/648 false unseen lexical OOD**, no open-semantic proof. Nearest control correctly routes all known, selective admission costs coverage; cannot resolve a true input collision from same coordinates. Same cue on M-only sign correction: 17/18 verified reversal, 1 refused, 1562 other admitted read vectors and proof pins exact; Theta digest and stale generation refusal18/18. No native physical ticks or output-logit modification in M24.

## Integrity / regression
Validated-derived seals added to M20–M24 detached owners following Wave16 hardening: public replace + rehash cannot create a valid model; old trusted generation cannot be used with new owner. This is a process-level contract, not cryptographic source authentication. 13/13 focused tests including 4 adversarial tests pass; deterministic M22 seed22111 256D .12 and M24 seed24101 256D .25 exact JSON result replay after seal. Full native/CPU CI not implied. Results M23_LOWRANK_RESULTS.json and M24_CUE_RESULTS.json. Next M25: actual native local dendritic learning against independent physical sensory receiver, exact whole-Gram sham and flat control; no direct Mesh read.
