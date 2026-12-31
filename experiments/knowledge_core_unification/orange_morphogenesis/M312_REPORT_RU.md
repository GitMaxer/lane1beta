# M312 — независимые nested atlas seed для иерархической семантики

Пять независимых случайных 1024D atlas, 256/512 — их вложенные prefix, одна и та же наблюдаемая OEWN геометрия, 801 human SimLex pairs (749 other, без общего observed synset). Никакого подбора seed или обучения на human scores. Средняя Spearman rho по 5 seed (other):

| D | One-hop | Multi-hop | Specific | Specific no antonym |
|---|---:|---:|---:|---:|
|256|.21363|.29362|.26818|.24116|
|512|.22926|.31760|.30310|.27465|
|1024|.27192|.35174|.35714|.32352|

**Multi-hop лучше one-hop 5/5 на каждом D**, 256 multi .29362 даже выше среднего 1024 one .27192. Specific 1024 +31.3% relative one-hop (5/5), 1024 mean all .42136 vs one .35085; exact sparse counterpart .4857 all/.4288 other. На 256/512 multi лучше specificity, поэтому не применять один weight schedule без учёта dimension. Последовательные D в одной проекции устраняют confound M310. Это реальные source-only semantic similarity, не contextual WSD и не native speech. Следующий шаг M313 source-current поля из декодированных typed paths с точной selective retraction. [OEWN](https://en-word.net/downloads), [SimLex](https://fh295.github.io/simlex).
