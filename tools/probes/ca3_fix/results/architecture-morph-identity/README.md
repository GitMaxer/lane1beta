# Stage11 — vocabulary: separate morphology from identity and role
Actual existing MorphoSemanticCorticalEncoder source module (no live Flat call found beyond its own methods/tests); fixed detached 16 morphologically related pairs, 16 spelling-near distractor pairs. 48 distinct words; real GPT2 BPE vocabulary. Whole-word address supplied using deterministic SHA-derived integer, not a learned semantic label. Existing full 2048 SDR = role+affix (modules 0–1), root/phonology (2–4), hashed identity (5–7).
| Mean cosine | related | spelling-near distractor |
|---|---:|---:|
| Stock BPE CA3 source SDR | .000 | .044 |
| Full existing morph SDR | .248 | .328 |
| Morph type subspace only (2–4) | .546 | .271 |
| Hashed identity only (5–7), distinct address | .017 | .021 |
| Hashed identity if default ID=1 | 1.000 | 1.000 |

Full module score has **wrong direction** on this audit: shared role/affix and other channels can dominate morphological relationship. Type-only subspace separates this small fixed pair set better; identity subspace stays effectively independent. Across 48 same words supplied different roles, type and identity hashes unchanged 48/48, full SDR differs 48/48. This is measured structural independence, not automatic role inference. The default token_id argument gives identical hashed identity across words if caller fails to supply address. Therefore no naive full-vector similarity or omission of stable word ID. Keep lexical identity, type and contextual role distinct; combine only via independently qualified gain/channel. Need real native experiment; this fixture does not establish semantic or language-model performance.
Related literature [BPE-knockout](https://aclanthology.org/2024.naacl-long.324/) and [semantic information of subword tokens](https://aclanthology.org/2025.tacl-1.20/) make morphology and stable subwords worth evaluating, not a basis to discard BPE.
