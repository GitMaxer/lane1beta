# M67 — внешняя обучаемая семантическая геометрия из человеческих оценок
[Marelli et al., SICK, LREC 2014](https://aclanthology.org/L14-1314/), официальный SemEval splits4439/495/4906, [institutional mirror](https://gitlab.liris.cnrs.fr/sduffner/sentencesim/-/tree/main/datasets/sick), SHA256 336a65a94eb678515b61c402fce99f6babe9980b36a9d846c8edc871f330e002; CC BY-NC-SA 3.0 **некоммерческая исследовательская проверка**, исходные тексты и обученные веса не публикуются.
Native GPT2 BPE observable token/position/bigram/subtoken features (12650 FIT vocab), learned64D sparse table with cosine relatedness objective on human ratings (not pretrained model or causal sensory truth). Two independent seeds, epoch selected official TRIAL only. Native position map, matched lexical random and shuffled rating controls. Official TEST contains repeated source sentences: only119 pairs both generated texts unseen in FIT.
|arm|official Pearson seed1/2|unseen-both Pearson seed1/2|
|---|---:|---:|
|native|.3841/.3788|.4308/.4027|
|lexical random|.5344/.5559|.4764/.5706|
|shuffled ratings|.4257/.4344|.5027/.4688|
|learned|.7482/.7491|.6927/.7188|
Official calibrated MSE .44976/.44828 vs native .87627/.87933. Learned retains23/26 contradictory text pairs with cosine>.8, relatedness is not entailment. External human semantic prior independent of HAPT, not proof autonomous concept learning; private learned artifacts not deployed, licensing restriction. More stringent disjoint original-sentence groups M69. JSON M67_SICK_SEMANTIC_PRIOR.json.
