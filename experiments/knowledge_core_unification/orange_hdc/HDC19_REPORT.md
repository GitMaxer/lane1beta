# HDC19 — proof priority based on current fresh score margin

Motivation [sparse/interference cancellation decoding](https://arxiv.org/abs/2305.16873) and [HDC signal-detection capacity](https://pmc.ncbi.nlm.nih.gov/articles/PMC10588678/). Source commitments still exclusively verify proposals. Compare all-active fresh1 with quarter-first margin scheduling, both cap8 proofs per key, 32 score rounds, full snapshot and residual checks. 48 panels fresh seeds, 96 decodes, zero wrong verified. Unit test all-active exact parity with HDC18 fresh1.

At M1024 (4096 associations each):

| encoding | signal | verified all→priority | proof checks all→priority | score rows all→priority |
|---|---|---:|---:|---:|
|MAP1024|clean|1445→1334|26993→24142|26993→96380|
|MAP1024|perturbed|1451→1317|26967→24131|26967→96337|
|SBC16×64|clean|1430→1316|27088→24447|27088→97616|
|SBC16×64|perturbed|1307→1208|27623→24970|27623→99688|
|SBC32×64|clean|2770→2827|22064→19064|22064→76074|
|SBC32×64|perturbed|2261→2205|23502→20853|23502→83243|

At M512 clean SBC32×64 both full 2048/2048, priority reduced proof checks 5696→3661 but increased score rows 5696→14514 and wall 1.11→1.77s. At M1024 priority usually loses recall and increases CPU 1.5–2.5×; small SBC32 clean recovery gain does not justify general deployment. Rank-gap scheduling is **negative** as a general capacity/efficiency improvement. Retain all-active fresh1 as default research candidate; HDC20 exact sparse score maintenance tests whether reducing repeated arithmetic provides benefit independent of priority. No authority from confidence.
