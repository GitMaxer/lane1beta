# M66 — learned compositional token geometry vs random features (negative on held paraphrases)
HAPT [source](https://doi.org/10.24432/C54G7M) CC BY4.0, same participants/formulation splits M64, but identical full sentence BPE tokens with surrounding name nuisance for all arms (not M64 separate additive nuisance). No class labels in FIT. Sparse token identity, relative position, ordered bigrams and observable token character trigrams; ridge maps to 64D learned physical coordinate system from SVD on actual FIT effect pairs. Controls random projection same lexical features, shuffled physical training source pairs, native position map.
|arm|unseen root correct/360|action audit/360|physical MSE|qualified good/wrong/refuse|unsupported accepted/72|
|---|---:|---:|---:|---:|---:|
|native|204|79|3.45032|11/3/346|1|
|unigram learned|219|102|4.84287|0/0/360|0|
|composed learned|224|97|5.52648|8/0/352|1|
|composed random|186|130|3.74293|0/0/360|1|
|composed shuffled|191|79|2.83654|3/5/352|3|
Composed physically learned improves coarse root count but worsens reconstruction, random lexical features stronger semantic audit, restrictive gate. Small real paired corpus alone insufficient for held paraphrase abstraction. Need separate source-qualified semantic observations (human paired formulations), not claims of native spontaneous language comprehension. JSON M66_GROUNDED_TOKEN_GEOMETRY.json.
