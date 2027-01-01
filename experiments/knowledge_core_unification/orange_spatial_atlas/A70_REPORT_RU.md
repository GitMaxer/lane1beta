# A70 — независимая иерархическая геометрия C64 в OEWN2025

Новый официальный источник [Open English WordNet 2025](https://en-word.net/downloads) archive XML gz SHA 9ca6d1dcb75f822fdd66617f7d9da48142ace38dd544d6ad5e2feca1674ad3fe (WordNet License + CC BY4). Мотивация: [Poincaré Embeddings, Nickel & Kiela](https://arxiv.org/abs/1705.08039), однако здесь **не** воспроизводится trained Riemannian embedding. 71 864 noun synsets, 74 224 direct hypernym edges; по одному действительно существовавшему edge удалено у 2312 multi-parent children (известный другой parent сохраняется). Три seed12501–3, source FIT graph строится без всех удалённых edges; 64 случайных landmarks и FIT depth из корней, CAL128/HELD256 disjoint children per seed. Все 71 864 noun candidates, исключается только self (irreflexive relationship), FIT alternate parent не маскируется. Сравнение raw landmark signature, flat radial, harmonic64 и Poincare radial (same 64 coordinates with radius from FIT depth). Metric-only и CAL direction penalty; alpha/radial scale CAL selected. Расстояния получены из FIT source topology; это предсказание удалённого graph link, не автономное извлечение semantics из речи.

|geometry|strict top1 /768|top10 rank (ties may share) | mean MRR midrank|median rank mean|metric-only MRR|
|---|---:|---:|---:|---:|---:|
|flat landmark|0|71|.00210|8734|.00090|
|flat radial|0|54|.00372|8717|.00115|
|harmonic64|0|59|.00189|9097|.00108|
|Poincare radial|0|67|.00397|17321|.00094|

Radial/hyperbolic coordinates with direction penalty have some rank gains but **0/768 strict correct top1** in this test, substantial tied landmark-distance collisions, median rank very poor. Hyperbolic metric alone is not equivalent to topology/meaning; an arbitrary radial mapping with fixed angular sketch does not replace learned hierarchical geometry or source evidence. Need stronger graph-derived local neighborhoods/typed relation operators or genuinely trained hyperbolic/Euclidean matched objective; do not promote this heuristic. No native. 
