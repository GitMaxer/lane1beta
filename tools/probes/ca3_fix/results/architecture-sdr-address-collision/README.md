# Stage04 — vocabulary address capacity: exact collision failure
**Actual native source CA3 SDR law has only 2,048 unique single-token addresses for the 50,257 GPT-2 BPE IDs.** ReadoutMath.compute_cortical_sdr2048 computes three linear modular positions all modulo 2048. Therefore IDs t and t+2048 are identical regardless of their lexical identity. This is the sparse CA3 address half, **not** the dense VSA or decoder; it does not prove a collapse of all language representations.

Exhaustive exact actual source-function audit; compare independent hash mixing per 3 positions (prototype only), same 2048 dimensions, same 3 active columns per address, no changes to BPE IDs or output vocabulary.

| All 50,257 BPE IDs | stock | mixed prototype |
|---|---:|---:|
| distinct patterns | 2,048 | 50,256 |
| IDs with any exact alias | 50,257 | 2 |
| exact collision pairs | 591,768 | 1 |
| active bits per ID | 3 | 3 |
| exact aliases in fixed 100,000 random ID pairs | 37 | 0 |

Stock alias groups 1,105 ×25 IDs and 943 ×24 IDs. Example actual tokens Ġred (2266), Ġfloor (4314), Ġsalad (20698), Ġrabbit (22746) share sparse pattern; Ġpork (18128) and Ġsteak (26320) share another. Mixed prototype slightly increases one-bit overlaps on fixed random pair sample (432 vs 266) but removes observed exact aliases (0 vs37); compare false partial overlap and memory dynamics as well as equality. Existing word_addresses also enter the same modulo address mapper (53 sampled word IDs happen to have no aliases in this small sample); the capacity limit applies in principle. Timing not directly comparable because stock materializes tensors and mixed returns Python bit positions.
No physical run, no downstream accuracy claim, no change to production source. Next: matched fresh same-seed actual native stock/mixed training and generation using deliberately aliased real lexical content, equal training schedule, same full vocabulary, independent sparse reindex from initialization, matched nonalias control where feasible; verify real CA3 address and source, dense cue, native words and Mesh/EOS. Do not mix existing learned bank address versions. Relevant literature: [BPE-knockout](https://aclanthology.org/2024.naacl-long.324/) motivates compatible representations, but the observed alias is specifically the current CA3 address law, not BPE segmentation itself.
