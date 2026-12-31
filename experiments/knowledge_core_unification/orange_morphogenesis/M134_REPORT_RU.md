# M134 — активное уточнение по реальному физическому измерению
Из M130 token-cooccurrence prior по нескольким current physical
domains. По FIT empirical conditional histograms выбираем один
из 88 предзаданных scalar physical descriptors по expected
information gain; только после выбора наблюдаем его значение
из actual window0. Истина — независимо измеренный window1
physical domain (stable-pair subset отдельно). До трёх queries,
random и fixed FIT-global schedule равного бюджета.
Никакой подстановки hidden target или ответов из Mesh.

3 WISDM panels: seen 864 accepted (690 stable), anchor624
accepted (503 stable); synonym refused all. Top1 correct:
| condition | passive | active1 | active2 | active3 | fixed3 | random3 |
|---|---:|---:|---:|---:|---:|---:|
|seen|499|571|569|565|571|502|
|anchor|346|402|412|405|404|349|

Entropy reduction active3 .437/.542 vs random3 .211/.289.
Однако больше queries не обязательно лучше (correlated features
and naive independent likelihood); strict CAL confidence
active2 gives119/15/54/9 good/wrong for seen/anchor, not zero
held error. OOD 0/36 accepted due existing token support gate,
synonym remains refused (0/864). Physical clarification
improves uncertainty, not unseen lexical semantics.
M137 tests history-conditioned likelihood to reduce repeated
correlated observations.
`M134_ACTIVE_QUERY_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
