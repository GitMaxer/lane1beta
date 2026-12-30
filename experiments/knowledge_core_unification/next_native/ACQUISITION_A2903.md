# Native acquired-position prerequisite: exact seed 2903

Exact published source `c6e3abbd86e6c25e02516b6f3d1fc92c2b45c5b7`, runtime `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Full GPT2 BPE vocabulary 50,257; official vocab and merges file SHA-256 verified against expected project pins. No existing master, no runtime source/default change, no GPU.

## Actual free generation after A72

| Split | Prompt | Expected | Native output | EOS | Exact |
|---|---|---|---|---|---|
| train | The card is tan. Report its color. | tan | tan | learned_eos | True |
| heldout | A tan scarf lies here. Tell its color. | tan | tan | learned_eos | True |
| train | The card is red. Report its color. | red | tan | learned_eos | False |
| heldout | A red scarf lies here. Tell its color. | red | tan | learned_eos | False |
| train | The card is blue. Report its color. | blue | blue | learned_eos | True |
| heldout | A blue scarf lies here. Tell its color. | blue | blue | learned_eos | True |
| train | The card is pink. Report its color. | pink | pink | learned_eos | True |
| heldout | A pink scarf lies here. Tell its color. | pink | pink | learned_eos | True |

Fresh A0/8, actual acquired A6/8 including 3/4 heldout. Three fixed waves, 72 lessons, 144 native positions (133 scored/11 eventless), 72 joined pair-credit receipts, 720 physical training ticks; 56 fresh and 72 post-A physical free ticks. Independent audit decoded 56 exact full-vocabulary FP32 score vectors and rechecked ranks, winners, margins and actual EOS. Every free decision eventful. Owner and clocks restored after every paired evaluation.

Persistent cross-target alias: both tan/red templates have distinct raw BPE token identities (25706 vs 2266) but, after A, all four evaluated tan/red prompts share the same first decoder features and full score SHA (123f8733a434… / 1a8a21c7b829…) and the second decoder features and score SHA (1c8142f17263… / ddc7ad6ea320…). Actual output tan→EOS for both. Red rank2, margin −.255103 behind tan; red beats EOS by +.575714. Identical read vectors cannot be separated by one linear readout without upstream input change. The raw capture does not establish the earliest physical boundary at which distinct inputs collapse.

Strict predeclared A8 gate failed; B never started, no matched acquired onset/EOS policy claim, no post-hoc retry. The separate mechanical component confirms matched realized local writer budgets and exact W credit but not acquisition efficacy.

Raw evidence: 15,304,066 bytes, SHA-256 `c4cc641f1928f486806990c5c94175d00064c5987d996b8eca356fd8c90687c8`. Terminal NOT_ACCEPTED, B_started=False. Full raw and exact audit code retained in separate evidence bundle. All prompts are synthetic authored fixtures, and this narrow result does not imply general language transfer or continual retention.
