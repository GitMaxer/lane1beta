# M310 — иерархическая многопереходная семантическая геометрия

OEWN observed 80% synset roots, никаких withheld source edges/definitions в модели. Graph-derived HDC self + typed signed neighbors, двух-/трёхшаговая hypernym geometry с ослаблением broad ancestors по observed in-degree (структурная специфичность, не corpus IC). Независимые человеческие SimLex оценки только audit, без label fitting, 801/856 покрытых пар, 749 без общего наблюдённого synset. Exact sparse cosine контроль.

| Композиция | HDC1024 rho all / other | Exact sparse rho all / other |
|---|---|---|
| One-hop signed | .3659/.2939 | .4434/.3646 |
| Multi-hop | .3964/.3444 | .4366/.3837 |
| Specific multi-hop | .4190/.3598 | .4857/.4288 |
| Specific without antonym | .3784/.3128 | .4411/.3769 |

На данном seed deeper graph specificity лучше одношагового и на independent-other, но 256/512D результаты существенно зависят от seed. Для 1024D RMSE vs exact sparse cosine ~.0117. Дополнительная nested-seed повторяемость M312 проверяет устойчивость по размерам, без выбора удачной проекции. Сходство не утверждает источник фактом и не решает word sense disambiguation. [GraphHD](https://arxiv.org/abs/2205.07826), [ConfiGR](https://doi.org/10.1016/j.artint.2025.104384), [OEWN](https://en-word.net/downloads), [SimLex](https://fh295.github.io/simlex).
