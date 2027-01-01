# A42 · Multilingual topology FPE on aligned actual PUD

Official UD r2.18 parallel PUD English/German/French/Japanese test
treebanks (source-declared same sent_id), 1000 aligned sentence pairs
per target language. Additional official source data downloaded to
local assets, SHA pins in script, no raw text committed.
[UD parallel corpora](https://universaldependencies.org/contributing/parallel.html).
Use only graph head indices and relative positions, no word/POS/deprel
features. Continuous FPE 24 local topology +24 edge +16 global,
raw same-width histogram and length controls. FIT600 aligned pairs,
CAL200 chooses CCA ridge, HELD200 full candidate retrieval. 3 different
splits of same population, not independent corpora. Mean HELD top1:
| target | length | raw FPE | local CCA FPE | dense CCA FPE | local CCA histogram |
|---|---:|---:|---:|---:|---:|
|DE|.0267|.1300|.2067|.2167|.1783|
|FR|.0167|.1650|.2583|.2617|.1900|
|JA|.0183|.0200|.0533|.0550|.0683|
Chance .005. Actual parallel alignment partly recovered from source
structure, not multilingual understanding/translation; Japanese
transfer remains poor and raw histogram stronger there.
