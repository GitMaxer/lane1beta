# M70 — typed 32D relatedness и 32D congruence из человеческих наблюдений
[Marelli et al. SICK](https://aclanthology.org/L14-1314/), mirror/pin/license M67. Separate 32D relatedness and 32D symmetric pair-category contrast channels; same actual BPE feature vocabulary, independent official TRIAL selection, TEST. Content similarity and contradiction-prone congruence are distinct; symmetric category objective is **not** directional entailment/equivalence or logical truth. For diagnostic AUROC and trial-calibrated cutoff compare entailment-category vs contradiction-category, neutral omitted; full relatedness continuous scoring unchanged. Two seeds; private weights not published.

|channel|official relatedness Pearson 1/2|official pair congruence AUC 1/2|both unseen AUC 1/2|
|---|---:|---:|---:|
|congruence|0.4604/0.4452|0.9259/0.9368|0.9321/0.9232|
|prior|0.7482/0.7491|0.8298/0.8392|0.7625/0.8321|
|relatedness|0.7458/0.7385|0.8367/0.8258|0.8107/0.7750|

Separates high relatedness from opposition in corpus-specific research geometry. Need fully source-family disjoint test and physical transfer of typed channels, not a proof of understanding action inverses. JSON M70_TYPED_SEMANTIC_PRIOR.json.
