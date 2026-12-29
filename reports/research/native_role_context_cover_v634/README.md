# V634 — input-only disjunctive context cover: helpful recall, adversarial failures

**Completed input audit, not integrated into generation.** V633 learned a single lexical marker and declined abbreviation-only form. V634 explores a bounded learned OR of 1–2 sensory marker terms, minimum support two independently varied positive forms per term, no supplied negative contrast contains all markers; deterministic greedy coverage of input-only A form families, then same direct contextual role locator. No facts, B labels or answer IDs in fitting; no output route. Predeclared 16 A contrast templates (including abbreviation variants), adverse negative training contexts, unrelated reserve negatives and six new numeric fillers. Two actual public BPE/VSA seeds 6303 and 6305.

| Per seed | Prior single marker | New unguarded anchor | Learned cover |
|---|---:|---:|---:|
| Fresh correct role location /30 | 12 | 30 | 24 |
| Adversarial unrelated correctly declined /30 | 24 | 0 | 18 |
| Two-role declined /6 | 6 | 6 | 6 |

Cover fits 14/16 independent training forms, new synonym input recall improved but adversarial false positives worsened 6→12/30 (two distinct negative templates), fails a safety/precision gate. It is not approved to replace the narrower guard or to route native answers. This proves neither semantic negation nor syntax understanding; lexical term sets cannot faithfully resolve competing relations in a clause. Raw per-input rows and fit receipts in seed JSON. Three synthetic tests and selected 383 +11 subtests pass, no native speech result. Next priority is independent V633 fixed-W causal role replication, retaining stricter known positive/negative scope. Relation binding/contrastive phrase-local context may be a subsequent candidate, but only with genuinely fresh negative/positive reserve and no target leakage. Reference sources from V632 [research notes](../native_form_replay_v632/RESEARCH_NOTES.md) and [input audit](../native_role_context_v632/README.md).
