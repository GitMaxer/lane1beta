# Public native CPU vs Tesla T4, post-lexical-fit hardware test

Kaggle private research notebook [version1](https://www.kaggle.com/code/sasna1/lane1beta-wave6-native-cpu-t4-parity-20261228):
public `a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`, exact runtime source
`2277ab9a822342ce636b118daf9bfd311f48192889927aaf578c8db30a08d4dc`,
torch2.11/cu130, Tesla T4. 1276.15s, no failures. No private G3 assets.
Actual fitted public lexical A, B disjoint negative. Independent raw NPZ
score recomputation matched every reported winner/margin/difference,
and reported exact per-arm owner restore. Full raw NPZ artifacts available
from the named run (sha in original JSONL). Largest raw output 11.2MB is
not copied into source.
- 36 untrained +37 fitted paired positions, 0 token or event flips (73).
- After fit score max abs differences: 5 .0024240,17 .0014777,50257 .0012501.
- 18/18 fitted committed sequences matched, each A train2/2 + heldout2/2
  exact+EOS; B heldout0/2. Full min winner margin .01473975/.01521707.
- Physical ledger differences 10/10/11 positions in three fitted vocabularies;
  same CPU-choice PV and stable PV control did not remove them here.
This is selection robustness in a controlled public lexical fixture,
not cross-device byte identity, universal language or trained G3.
Raw JSONL SHA 439dec64c97cd5be55c560e2ac4f7dd98d5fa846ca108c4a2e9ca3b0ce860d68.

## Second independent T4 run: transport-only primitive
[Notebook](https://www.kaggle.com/code/sasna1/lane1beta-wave6-t4-readback-primitives-20261228)
on exact now-published 1a315fd, runtime84dff5fb..., not unpublished Phase7.
36 supported dtype/AMP combinations. Existing public helper threw
two real mixed FP16/BF16 ambient CPU exceptions. Already-reduced scalar
stack with transfer-only AMP isolation matched serial all supported cases.
Actual native 3 fixtures on T4: reductions exact and complete owner restore;
serial/packed median ms .452/.461, .427/.436, .437/.439. No speed gain in
this specific primitive; no claim about full candidate CUDA path.
Raw JSONL SHA ccb81adc42e35f0a2b5fd692439b689e18edc18daa763a53c5d261442f1686bd.
